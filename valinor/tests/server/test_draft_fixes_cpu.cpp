#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "server/mock_runner.hpp"

#include "valinor/core/autopilot.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/spec/tree_builder.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/monitor_store.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::runtime;
using namespace valinor::engine::spec;
using namespace valinor::server;
using namespace valinor::test_server;

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto base = std::filesystem::temp_directory_path() / ("valinor_draft_fixes_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    return base;
}

void write_text_file(const std::filesystem::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    REQUIRE(ofs.good());
}

std::vector<nlohmann::json> parse_sse_json_frames(const std::string& body) {
    std::vector<nlohmann::json> frames;
    size_t pos = 0u;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) {
            nl = body.size();
        }
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        pos = (nl < body.size()) ? (nl + 1u) : body.size();
        if (line.rfind("data: ", 0u) == 0u) {
            const std::string payload = line.substr(6u);
            if (payload == "[DONE]") {
                continue;
            }
            auto j = nlohmann::json::parse(payload, nullptr, false);
            if (!j.is_discarded()) {
                frames.push_back(std::move(j));
            }
        }
    }
    return frames;
}

class StubNeuralChainDrafter final : public IDrafter {
public:
    std::vector<uint32_t> tap_layers = {0u, 2u};
    std::vector<int32_t>  chain;
    uint32_t              propose_delay_ms = 0u;
    std::atomic<uint64_t> propose_calls{0u};
    std::atomic<uint64_t> commit_calls{0u};
    std::atomic<uint64_t> reset_calls{0u};

    void reset_state() noexcept override {
        reset_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    Status observe_prompt(std::span<const int32_t>) override {
        return Status::Ok();
    }

    Status ingest_taps(const HipStream&, const void* const*, uint32_t, uint32_t, const int32_t*) override {
        return Status::Ok();
    }

    std::span<const uint32_t> target_tap_layers() const noexcept override {
        return tap_layers;
    }

    Status propose_tree(
        const HipStream&,
        int32_t anchor,
        const void*,
        const TreeConfig& cfg,
        DraftTree& out) override {
        propose_calls.fetch_add(1u, std::memory_order_relaxed);
        if (propose_delay_ms > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(propose_delay_ms));
        }
        std::vector<int32_t> nodes;
        nodes.push_back(anchor);
        const uint32_t max_add = (cfg.max_nodes > 1u) ? (cfg.max_nodes - 1u) : 0u;
        if (!chain.empty()) {
            const size_t n = std::min<size_t>(chain.size(), max_add);
            for (size_t i = 0u; i < n; ++i) {
                nodes.push_back(chain[i]);
            }
        } else {
            const uint32_t n = std::min<uint32_t>(4u, max_add);
            for (uint32_t i = 0u; i < n; ++i) {
                nodes.push_back(anchor + static_cast<int32_t>(i + 1u));
            }
        }
        std::vector<float> probs(nodes.size(), 0.9f);
        probs[0] = 1.0f;
        out = DraftTree::make_chain(nodes, probs, cfg.pad_to);
        return out.finalize_and_validate();
    }

    Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
        commit_calls.fetch_add(1u, std::memory_order_relaxed);
        return Status::Ok();
    }

    Status evict_for_prefill() override { return Status::Ok(); }
    Status restore_after_prefill(const HipStream&, VramArena&) override { return Status::Ok(); }
    bool is_evicted() const noexcept override { return false; }
    uint64_t resident_vram_bytes() const noexcept override { return 4096u; }
};

struct DraftTestServer {
    std::filesystem::path              temp_dir;
    std::filesystem::path              key_file;
    RuntimeConfigStore                 runtime_store;
    std::unique_ptr<ApiKeyStore>       api_keys;
    std::unique_ptr<MonitorStore>      monitor_store;
    MockModelRunner*                   runner_raw = nullptr;
    std::unique_ptr<ServerScheduler>   scheduler;
    std::unique_ptr<ValinorHttpServer> http;
    int                                port = -1;

    ~DraftTestServer() {
        if (http) http->stop();
        if (scheduler) scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }
};

std::unique_ptr<DraftTestServer> start_draft_test_server(
    const std::string& tag,
    std::unique_ptr<IDrafter> drafter,
    uint32_t num_slots = 1u,
    uint32_t draft_n_max = 15u) {
    auto srv      = std::make_unique<DraftTestServer>();
    srv->temp_dir = make_temp_dir(tag);
    srv->key_file = srv->temp_dir / "api-keys.active.txt";
    write_text_file(srv->key_file, "# open access\n");
    srv->api_keys = std::make_unique<ApiKeyStore>();
    REQUIRE(srv->api_keys->configure_key_file(srv->key_file, 0).ok());

    MonitorStoreConfig mcfg{};
    srv->monitor_store = std::make_unique<MonitorStore>(std::move(mcfg));

    auto tok = make_cpu_server_tokenizer();
    const uint32_t vocab_sz = static_cast<uint32_t>(tok.vocab_size());
    const int32_t  eos_id   = tok.eos_token_id();

    auto runner     = std::make_unique<MockModelRunner>(vocab_sz, 2048u, eos_id);
    srv->runner_raw = runner.get();

    auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl_res.ok());

    RuntimeConfigSnapshot rc{};
    rc.dev_reconfigure_enabled = true;
    rc.default_temp            = 0.0f;
    rc.draft_n_max             = draft_n_max;
    rc.enable_prompt_cache     = false;
    srv->runtime_store.reset(rc);

    SchedulerConfig scfg{};
    scfg.model_id                 = "Draft-Test-CPU";
    scfg.num_slots                = num_slots;
    scfg.enable_grammar_cache     = false;
    scfg.enable_prompt_cache      = false;
    scfg.interleave_prefill_chunk = 256u;
    scfg.idle_park_delay_ms       = 0u;

    srv->scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        std::move(drafter),
        std::move(tok),
        std::move(tmpl_res.value()),
        &srv->runtime_store,
        nullptr,
        nullptr,
        srv->api_keys.get(),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        srv->monitor_store.get());
    srv->scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.http_threads = 16u;
    hcfg.enable_webui = false;
    srv->http = std::make_unique<ValinorHttpServer>(
        hcfg, srv->scheduler.get(), &srv->runtime_store, srv->api_keys.get(), nullptr, srv->monitor_store.get());

    auto p_res = srv->http->start_async();
    REQUIRE(p_res.ok());
    srv->port = p_res.value();
    return srv;
}

} // namespace

// ===========================================================================
// S0.2 — Step kind & timing/histogram telemetry in SSE, completions, and /v1/monitor/metrics
// ===========================================================================
TEST_CASE("S0.2 Telemetry: step kind, rows, guesses, 1..16 histogram, and ms breakdown across plain, drafted, and copied steps") {
    // 1. Plain steps (no drafter)
    {
        auto srv = start_draft_test_server("s02_plain", nullptr, 1u, 15u);
        std::vector<int32_t> scripted(10u, static_cast<int32_t>('a'));
        srv->runner_raw->set_scripted_tokens(scripted);

        httplib::Client cli("127.0.0.1", srv->port);
        auto r = cli.Post(
            "/v1/completions",
            R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":6,"temperature":0.0,"cache_prompt":false})",
            "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
        const auto j = nlohmann::json::parse(r->body);
        REQUIRE(j.contains("timings"));
        const auto& tm = j["timings"];

        CHECK(tm.contains("decode_steps"));
        CHECK(tm.contains("step_kind_counts"));
        CHECK(tm.contains("last_step_kind"));
        CHECK(tm.contains("rows_used"));
        CHECK(tm.contains("guesses_offered"));
        CHECK(tm.contains("guesses_accepted"));
        CHECK(tm.contains("step_len_hist"));
        CHECK(tm.contains("draft_ms"));
        CHECK(tm.contains("verify_ms"));
        CHECK(tm.contains("host_ms"));
        if (tm.contains("decode_steps") && tm.contains("step_kind_counts") && tm.contains("step_len_hist")) {
            CHECK(tm["decode_steps"].get<uint64_t>() == 5u);
            CHECK(tm["step_kind_counts"]["plain"].get<uint64_t>() == 5u);
            CHECK(tm["step_kind_counts"]["drafted"].get<uint64_t>() == 0u);
            CHECK(tm["step_kind_counts"]["copied"].get<uint64_t>() == 0u);
            CHECK(tm["last_step_kind"].get<std::string>() == "plain");
            CHECK(tm["rows_used"].get<uint64_t>() == 5u);
            CHECK(tm["guesses_offered"].get<uint64_t>() == 0u);
            CHECK(tm["guesses_accepted"].get<uint64_t>() == 0u);
            REQUIRE(tm["step_len_hist"].is_array());
            REQUIRE(tm["step_len_hist"].size() == 16u);
            CHECK(tm["step_len_hist"][0].get<uint64_t>() == 5u);
        }

        // /v1/monitor/metrics endpoint must expose server-wide step breakdown
        auto rm = cli.Get("/v1/monitor/metrics");
        REQUIRE(rm != nullptr);
        CHECK(rm->status == 200);
        if (rm->status == 200) {
            const auto jm = nlohmann::json::parse(rm->body);
            CHECK(jm.contains("step_kind_counts"));
            CHECK(jm.contains("step_len_hist"));
            CHECK(jm.contains("rows_used"));
            CHECK(jm.contains("guesses_offered"));
            CHECK(jm.contains("guesses_accepted"));
            CHECK(jm.contains("draft_ms"));
            CHECK(jm.contains("verify_ms"));
            CHECK(jm.contains("host_ms"));
            if (jm.contains("step_kind_counts")) {
                CHECK(jm["step_kind_counts"]["plain"].get<uint64_t>() == 5u);
            }
        }
    }

    // 2. Drafted steps (neural-style MockDrafter + SSE final timings)
    {
        auto dr = std::make_unique<MockDrafter>(std::vector<int32_t>{65, 66, 67, 68});
        auto srv = start_draft_test_server("s02_drafted", std::move(dr), 1u, 15u);
        // Prefill emits 64; step 1 offers anchor 64 + guesses [65,66,67,68], accepts 5 tokens [65,66,67,68,69]!
        srv->runner_raw->set_scripted_tokens({64, 65, 66, 67, 68, 69, 70});

        httplib::Client cli("127.0.0.1", srv->port);
        auto r = cli.Post(
            "/v1/completions",
            R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":6,"temperature":0.0,"stream":true,"cache_prompt":false})",
            "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
        const auto frames = parse_sse_json_frames(r->body);
        REQUIRE_FALSE(frames.empty());
        const auto& last = frames.back();
        REQUIRE(last.contains("timings"));
        const auto& tm = last["timings"];

        CHECK(tm.contains("step_kind_counts"));
        if (tm.contains("step_kind_counts") && tm.contains("step_len_hist")) {
            CHECK(tm["step_kind_counts"]["drafted"].get<uint64_t>() == 1u);
            CHECK(tm["step_kind_counts"]["copied"].get<uint64_t>() == 0u);
            CHECK(tm["step_kind_counts"]["plain"].get<uint64_t>() == 0u);
            CHECK(tm["last_step_kind"].get<std::string>() == "drafted");
            CHECK(tm["rows_used"].get<uint64_t>() == 5u);
            CHECK(tm["guesses_offered"].get<uint64_t>() == 4u);
            CHECK(tm["guesses_accepted"].get<uint64_t>() == 4u);
            REQUIRE(tm["step_len_hist"].is_array());
            REQUIRE(tm["step_len_hist"].size() == 16u);
            CHECK(tm["step_len_hist"][4].get<uint64_t>() == 1u); // length 5 tokens -> bucket index 4
        }
    }

    // 3. Copied steps (SuffixDrafter)
    {
        SuffixDrafterConfig scfg{};
        scfg.min_match_len = 3u;
        scfg.max_draft_len = 8u;
        auto sdr_res = SuffixDrafter::create(scfg);
        REQUIRE(sdr_res.ok());
        auto sdr = std::make_unique<SuffixDrafter>(std::move(sdr_res.value()));
        auto srv = start_draft_test_server("s02_copied", std::move(sdr), 1u, 15u);
        // Prompt repeats [20, 21, 22] -> [70, 71, 72, 73]; prefill emits 22 as anchor!
        srv->runner_raw->set_scripted_tokens({22, 70, 71, 72, 73, 74});

        httplib::Client cli("127.0.0.1", srv->port);
        auto r = cli.Post(
            "/v1/completions",
            R"({"model":"Draft-Test-CPU","prompt":[1,20,21,22,70,71,72,73,99,20,21],"max_tokens":6,"temperature":0.0,"cache_prompt":false})",
            "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
        const auto j = nlohmann::json::parse(r->body);
        REQUIRE(j.contains("timings"));
        const auto& tm = j["timings"];

        CHECK(tm.contains("step_kind_counts"));
        if (tm.contains("step_kind_counts")) {
            CHECK(tm["step_kind_counts"]["copied"].get<uint64_t>() >= 1u);
            CHECK(tm["last_step_kind"].get<std::string>() == "copied");
            CHECK(tm["guesses_offered"].get<uint64_t>() >= 4u);
            CHECK(tm["guesses_accepted"].get<uint64_t>() >= 4u);
        }
    }
}

// ===========================================================================
// S1.1 + S1.2 — Adaptive Copy Drafter (copy ONLY when gain(copy) > gain(draft), up to 15 tokens)
// ===========================================================================
TEST_CASE("S1.1+S1.2 Adaptive Copy Drafter: yields on cold/low-hit short match, copies up to 15 on high-hit file edit, updates via shadow") {
    // 1. Default copy depth cap must allow 15 tokens (not 14 or 8)
    SuffixDrafterConfig default_scfg{};
    CHECK(default_scfg.max_draft_len == 15u);

    // Autopilot default suffix_lookup_depth for Muse-Glimmer + DFlash2 must be 15 (not 8)
    {
        AutopilotInput in{};
        in.hw.probed        = true;
        in.hw.is_windows    = true;
        in.hw.cpu_cores     = 16;
        in.hw.ram_total_mib = 65536;
        in.hw.ram_avail_mib = 48000;
        GpuDeviceInfo g{};
        g.device_index       = 0;
        g.rocm_ordinal       = 0;
        g.name               = "AMD Radeon RX 9070 XT";
        g.gfx_target_version = 120001;
        g.arch               = classify_gfx_version(120001);
        g.vram_total_mib     = 16384;
        g.vram_used_mib      = 512;
        g.vram_free_mib      = 15872;
        g.render_accessible  = true;
        g.is_discrete        = true;
        g.is_free            = true;
        in.hw.gpus.push_back(g);

        in.model.architecture          = "muse-glimmer";
        in.model.block_count           = 52;
        in.model.head_count            = 32;
        in.model.head_count_kv         = 2;
        in.model.vocab_size            = 131072;
        in.model.context_length        = 262144;
        in.model.dense_bytes           = 12ULL * 1024ULL * 1024ULL * 1024ULL;
        in.model.total_tensor_bytes    = in.model.dense_bytes;
        in.model.dominant_weight_quant = GgufQuantType::IQ3_S;
        in.model.header_hash           = 0x1111222233334444ULL;

        GgufModelSummary dr{};
        dr.architecture       = "draft-dflash";
        dr.block_count        = 5;
        dr.dense_bytes        = 600ULL * 1024ULL * 1024ULL;
        dr.total_tensor_bytes = dr.dense_bytes;
        dr.header_hash        = 0x5555666677778888ULL;
        in.drafter            = dr;

        const auto plan = plan_autopilot(in);
        REQUIRE(plan.active);
        CHECK(plan.suffix_lookup_depth == 15);
    }

    auto sdr_res = SuffixDrafter::create(default_scfg);
    REQUIRE(sdr_res.ok());
    auto& sdr = sdr_res.value();
    StubNeuralChainDrafter neural;

    CompositeDrafter comp(&sdr, &neural);
    HipStream dummy_stream{};
    TreeConfig tcfg{0.7f, 0.02f, 16u, 16u};
    DraftTree tree{};

    // 2. S1.1/S1.2: Cold 4-token match MUST yield to neural draft instead of forcing a bad copy!
    const std::vector<int32_t> short_match_prompt = {10, 11, 12, 13, 99, 98, 97, 96, 50, 10, 11, 12, 13};
    REQUIRE(comp.observe_prompt(short_match_prompt).ok());
    REQUIRE(comp.propose_tree(dummy_stream, 13, nullptr, tcfg, tree).ok());
    CHECK(comp.stats().neural_proposals == 1u);
    CHECK(comp.stats().suffix_proposals == 0u);

    // 3. S1.2: High-hit file-edit prompt (24-token exact match + 15-token continuation)
    //    Through shadow updates (even while neural runs initially), adaptive copy learns high rate
    //    and switches to copy, emitting all 15 copied guesses (tree.n_nodes == 16)!
    std::vector<int32_t> edit_prompt;
    for (int32_t i = 100; i < 124; ++i) edit_prompt.push_back(i); // 24-token match prefix
    std::vector<int32_t> cont15;
    for (int32_t i = 200; i < 215; ++i) {
        edit_prompt.push_back(i);
        cont15.push_back(i);
    }
    edit_prompt.push_back(999);
    for (int32_t i = 100; i < 124; ++i) edit_prompt.push_back(i); // trigger match at anchor=123

    bool saw_copy_15 = false;
    for (int step = 0; step < 12; ++step) {
        REQUIRE(comp.observe_prompt(edit_prompt).ok());
        const uint64_t prev_suf = comp.stats().suffix_proposals;
        REQUIRE(comp.propose_tree(dummy_stream, 123, nullptr, tcfg, tree).ok());
        if (comp.stats().suffix_proposals > prev_suf && tree.n_nodes == 16u) {
            saw_copy_15 = true;
            // Verify all 15 copied guesses match cont15[0..14]
            for (uint32_t i = 0u; i < 15u; ++i) {
                CHECK(tree.tokens[i + 1u] == cont15[i]);
            }
        }
        // Simulate target accepting the exact file-edit continuation (5 tokens per step during neural,
        // or 15 tokens when copied) so shadow updates observe 100% hit rate!
        const size_t acc_n = (comp.stats().suffix_proposals > prev_suf) ? 15u : 5u;
        std::vector<int32_t> acc(cont15.begin(), cont15.begin() + static_cast<ptrdiff_t>(acc_n));
        REQUIRE(comp.commit_accepted(acc, {}).ok());
    }
    CHECK(saw_copy_15);

    // 4. Degradation: repeated misses on the same match class MUST drop copy back to neural!
    bool demoted_to_neural = false;
    for (int step = 0; step < 16; ++step) {
        REQUIRE(comp.observe_prompt(edit_prompt).ok());
        const uint64_t prev_neu = comp.stats().neural_proposals;
        REQUIRE(comp.propose_tree(dummy_stream, 123, nullptr, tcfg, tree).ok());
        if (comp.stats().neural_proposals > prev_neu) {
            demoted_to_neural = true;
        }
        const std::array<int32_t, 5> miss_acc = {880, 881, 882, 883, 884};
        REQUIRE(comp.commit_accepted(miss_acc, {}).ok());
    }
    CHECK(demoted_to_neural);

    // 5. Shadow recovery: while neural draft is active, matching shadow observations MUST restore copy!
    bool recovered_to_copy = false;
    for (int step = 0; step < 20; ++step) {
        REQUIRE(comp.observe_prompt(edit_prompt).ok());
        const uint64_t prev_suf = comp.stats().suffix_proposals;
        REQUIRE(comp.propose_tree(dummy_stream, 123, nullptr, tcfg, tree).ok());
        if (comp.stats().suffix_proposals > prev_suf) {
            recovered_to_copy = true;
            break;
        }
        std::vector<int32_t> match5(cont15.begin(), cont15.begin() + 5);
        REQUIRE(comp.commit_accepted(match5, {}).ok());
    }
    CHECK(recovered_to_copy);
}

// ===========================================================================
// S1.3 — Fill all 16 rows (1 anchor + 15 guesses) end-to-end
// ===========================================================================
TEST_CASE("S1.3 Full 16 Rows: TreeConfig default and ServerScheduler allow 1 anchor + 15 guesses") {
    // 1. TreeConfig default max_nodes must be 16 (1 anchor + 15 guesses)
    TreeConfig def_cfg{};
    CHECK(def_cfg.max_nodes == 16u);

    // 2. End-to-end ServerScheduler with draft_n_max=15 and max_tokens=17 (1 prefill + 16 remaining):
    //    Step 1 must offer 15 guesses (16 total rows) and accept all 16 tokens in ONE single step!
    std::vector<int32_t> chain15;
    std::vector<int32_t> scripted17;
    scripted17.push_back(59); // emitted by prefill -> anchor for step 1
    for (int32_t t = 60; t < 75; ++t) {
        chain15.push_back(t);    // 15 draft guesses
        scripted17.push_back(t); // matched by verify_tree
    }
    scripted17.push_back(75); // 16th token (bonus token from node 15!)

    auto dr  = std::make_unique<MockDrafter>(chain15);
    auto srv = start_draft_test_server("s13_16rows", std::move(dr), 1u, 15u);
    srv->runner_raw->set_scripted_tokens(scripted17);

    httplib::Client cli("127.0.0.1", srv->port);
    auto r = cli.Post(
        "/v1/completions",
        R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":17,"temperature":0.0,"cache_prompt":false})",
        "application/json");
    REQUIRE(r != nullptr);
    REQUIRE(r->status == 200);

    const auto tel = srv->runner_raw->telemetry();
    CHECK(tel.spec_steps == 1u);
    CHECK(tel.spec_drafted_tokens == 15u);
    CHECK(tel.spec_accepted_tokens == 16u);
}

// ===========================================================================
// S1.4 — Draft Tree Scoring: logit softening, no depth penalty, whole-path min_p, 16 rows
// ===========================================================================
TEST_CASE("S1.4 Draft Tree Scoring: softened softmax(scale*score), no depth penalty, whole-path threshold") {
    // 1. No depth penalty: a 100%-certain 10-token spine under p0=0.802 MUST beat a depth-1 runner-up (p1=0.198)!
    {
        std::vector<CandidateSlot> slots(10u);
        slots[0].k            = 2u;
        slots[0].token_ids    = {100, 101};
        slots[0].unary_logits = {2.0f, 0.0f}; // softmax(0.7*[2,0]) = [0.8022, 0.1978]
        for (uint32_t s = 1u; s < 10u; ++s) {
            slots[s].k            = 1u;
            slots[s].token_ids    = {static_cast<int32_t>(200 + s)};
            slots[s].unary_logits = {5.0f}; // p = 1.0 certain continuation
        }
        // max_nodes = 11 -> root + 10 guesses -> MUST fill all 10 certain spine slots before taking token 101!
        TreeConfig cfg{0.7f, 0.02f, 11u, 16u};
        auto res = build_dfs_draft_tree(42, slots, {}, 0u, cfg);
        REQUIRE(res.ok());
        CHECK(res.value().n_nodes == 11u);
        CHECK(primary_spine_length(res.value()) == 11u);
    }

    // 2. Logit softening: score_scale=0.5 softens [4.0, 0.0] -> [2.0, 0.0] so runner-up has p=0.1192 >= 0.05!
    //    Without softening, softmax([4.0, 0.0]) gives runner-up p=0.01798 < 0.05 -> pruned!
    {
        std::vector<CandidateSlot> slots(1u);
        slots[0].k            = 2u;
        slots[0].token_ids    = {100, 101};
        slots[0].unary_logits = {4.0f, 0.0f};

        TreeConfig cfg{0.5f, 0.05f, 16u, 16u};
        auto res = build_dfs_draft_tree(42, slots, {}, 0u, cfg);
        REQUIRE(res.ok());
        CHECK(res.value().n_nodes == 3u); // root + cand0 + softened cand1!
    }

    // 3. Whole-path threshold (NOT relative to best sibling):
    //    Slot 0: [2.0, 0.0] -> softmax(0.7*[2,0]) = [0.8022, 0.1978]
    //    Slot 1: [0.0, -0.5] -> softmax(0.7*[0,-0.5]) = [0.5866, 0.4134]
    //    With min_p = 0.13 (whole path):
    //      - cand 0: path 0.8022 >= 0.13 -> KEPT; its children: 0.4706, 0.3316 >= 0.13 -> BOTH KEPT
    //      - cand 1: path 0.1978 >= 0.13 -> KEPT; its best child: 0.1978*0.5866 = 0.1160 < 0.13 -> PRUNED!
    //    Total MUST be 5 nodes (root + cand0 + 2 children of cand0 + cand1), NOT 7!
    {
        std::vector<CandidateSlot> slots(2u);
        slots[0].k            = 2u;
        slots[0].token_ids    = {100, 101};
        slots[0].unary_logits = {2.0f, 0.0f};
        slots[1].k            = 2u;
        slots[1].token_ids    = {200, 201};
        slots[1].unary_logits = {0.0f, -0.5f};

        TreeConfig cfg{0.7f, 0.13f, 16u, 16u};
        auto res = build_dfs_draft_tree(42, slots, {}, 0u, cfg);
        REQUIRE(res.ok());
        CHECK(res.value().n_nodes == 5u);
    }

    // 4. Full 16 rows (1 root + 15 guesses)
    {
        std::vector<CandidateSlot> slots(15u);
        for (uint32_t s = 0u; s < 15u; ++s) {
            slots[s].k            = 1u;
            slots[s].token_ids    = {static_cast<int32_t>(300 + s)};
            slots[s].unary_logits = {5.0f};
        }
        TreeConfig cfg{0.7f, 0.02f, 16u, 16u};
        auto res = build_dfs_draft_tree(42, slots, {}, 0u, cfg);
        REQUIRE(res.ok());
        CHECK(res.value().n_nodes == 16u);
        CHECK(primary_spine_length(res.value()) == 16u);
    }
}

// ===========================================================================
// S1.5 — Resume drafting after concurrent overlap (and for chats started during overlap)
// ===========================================================================
TEST_CASE("S1.5 Overlap Recovery: long request resumes drafting after side request AND chat started during overlap drafts once sole active") {
    // Subtest A: Long request A -> overlapping short side request B -> B finishes -> A resumes drafting!
    {
        auto dr = std::make_unique<StubNeuralChainDrafter>();
        dr->propose_delay_ms = 6u;
        dr->chain            = {65, 65, 65, 65}; // matches scripted tokens -> 5 tok/step
        auto srv = start_draft_test_server("s15_resume", std::move(dr), 2u, 8u);
        srv->runner_raw->set_step_delay_ms(6u);
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>(100u, 65));

        std::atomic<bool> req_a_ok{false};
        std::thread th_a([&]() {
            httplib::Client cli("127.0.0.1", srv->port);
            cli.set_read_timeout(15, 0);
            auto r = cli.Post(
                "/v1/completions",
                R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":60,"temperature":0.0,"cache_prompt":false})",
                "application/json");
            req_a_ok.store(r != nullptr && r->status == 200, std::memory_order_release);
        });

        // Wait until request A has run at least 1 speculative step
        for (int i = 0; i < 400 && srv->runner_raw->telemetry().spec_steps < 1u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE(srv->runner_raw->telemetry().spec_steps >= 1u);

        // Submit short side request B while A is still actively decoding
        {
            httplib::Client cli_b("127.0.0.1", srv->port);
            cli_b.set_read_timeout(15, 0);
            auto rb = cli_b.Post(
                "/v1/completions",
                R"({"model":"Draft-Test-CPU","prompt":[20,21,22,23],"max_tokens":4,"temperature":0.0,"cache_prompt":false})",
                "application/json");
            REQUIRE(rb != nullptr);
            REQUIRE(rb->status == 200);
        }
        REQUIRE(srv->runner_raw->decode_batch_calls.load(std::memory_order_acquire) >= 1u);

        // Snapshot spec_steps right when side request B completes
        const uint64_t spec_after_b = srv->runner_raw->telemetry().spec_steps;

        th_a.join();
        REQUIRE(req_a_ok.load(std::memory_order_acquire));

        const uint64_t spec_final = srv->runner_raw->telemetry().spec_steps;
        CHECK(spec_final > spec_after_b);
    }

    // Subtest B: Chat B STARTS during overlap with chat A -> A finishes -> B acquires drafter & drafts!
    {
        struct ScopedJoin {
            std::thread& t;
            ~ScopedJoin() { if (t.joinable()) t.join(); }
        };

        auto dr = std::make_unique<StubNeuralChainDrafter>();
        dr->propose_delay_ms = 20u;
        dr->chain            = {66, 66, 66, 66};
        auto srv = start_draft_test_server("s15_started_overlap", std::move(dr), 2u, 8u);
        srv->runner_raw->set_step_delay_ms(12u);
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>(120u, 66));

        std::mutex              mu;
        std::condition_variable cv;
        bool                    prefill_a_started = false;
        srv->runner_raw->set_prefill_hook([&]() {
            std::lock_guard<std::mutex> lk(mu);
            if (!prefill_a_started) {
                prefill_a_started = true;
                cv.notify_all();
            }
        });

        std::atomic<bool> req_a_ok{false};
        std::thread th_a([&]() {
            httplib::Client cli("127.0.0.1", srv->port);
            cli.set_read_timeout(15, 0);
            auto r = cli.Post(
                "/v1/completions",
                R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":20,"temperature":0.0,"cache_prompt":false})",
                "application/json");
            req_a_ok.store(r != nullptr && r->status == 200, std::memory_order_release);
        });
        ScopedJoin join_a{th_a};

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(5), [&]() { return prefill_a_started; }));
        }

        // Launch long chat B while chat A is actively running (so B starts DURING overlap!)
        std::atomic<bool> req_b_ok{false};
        std::thread th_b([&]() {
            httplib::Client cli("127.0.0.1", srv->port);
            cli.set_read_timeout(15, 0);
            auto r = cli.Post(
                "/v1/completions",
                R"({"model":"Draft-Test-CPU","prompt":[30,31,32,33],"max_tokens":60,"temperature":0.0,"cache_prompt":false})",
                "application/json");
            req_b_ok.store(r != nullptr && r->status == 200, std::memory_order_release);
        });
        ScopedJoin join_b{th_b};

        th_a.join();
        REQUIRE(req_a_ok.load(std::memory_order_acquire));
        REQUIRE(srv->runner_raw->decode_batch_calls.load(std::memory_order_acquire) >= 1u);

        const uint64_t spec_after_a = srv->runner_raw->telemetry().spec_steps;

        th_b.join();
        REQUIRE(req_b_ok.load(std::memory_order_acquire));

        const uint64_t spec_final = srv->runner_raw->telemetry().spec_steps;
        CHECK(spec_final > spec_after_a);
    }
}

// ===========================================================================
// Zone-1 Branch Coverage: draft_score_scale aliases, timing EMA, reset_metrics
// ===========================================================================
TEST_CASE("S0.2+S1.x Zone-1 Branch Coverage: draft_score_scale config aliases, adaptive buckets/timings, and metrics reset") {
    // 1. Enum name helpers
    CHECK(draft_proposal_kind_name(DraftProposalKind::None) == "none");
    CHECK(draft_proposal_kind_name(DraftProposalKind::Neural) == "neural");
    CHECK(draft_proposal_kind_name(DraftProposalKind::Copy) == "copy");
    CHECK(decode_step_kind_name(DecodeStepKind::None) == "none");
    CHECK(decode_step_kind_name(DecodeStepKind::Plain) == "plain");
    CHECK(decode_step_kind_name(DecodeStepKind::Drafted) == "drafted");
    CHECK(decode_step_kind_name(DecodeStepKind::Copied) == "copied");

    // 2. Match-length bucket boundaries across all 5 classes
    CHECK(CompositeDrafter::match_length_bucket(3u) == 0u);
    CHECK(CompositeDrafter::match_length_bucket(4u) == 0u);
    CHECK(CompositeDrafter::match_length_bucket(5u) == 1u);
    CHECK(CompositeDrafter::match_length_bucket(7u) == 1u);
    CHECK(CompositeDrafter::match_length_bucket(8u) == 2u);
    CHECK(CompositeDrafter::match_length_bucket(11u) == 2u);
    CHECK(CompositeDrafter::match_length_bucket(12u) == 3u);
    CHECK(CompositeDrafter::match_length_bucket(19u) == 3u);
    CHECK(CompositeDrafter::match_length_bucket(20u) == 4u);
    CHECK(CompositeDrafter::match_length_bucket(64u) == 4u);

    // 3. CompositeDrafter live timing EMA & adaptive toggle
    {
        auto sdr = SuffixDrafter::create();
        REQUIRE(sdr.ok());
        StubNeuralChainDrafter neural;
        CompositeDrafter comp(&sdr.value(), &neural);
        CHECK(comp.adaptive());
        comp.observe_step_timing(DraftProposalKind::Neural, 5u, 30.0);
        comp.observe_step_timing(DraftProposalKind::Neural, 5u, 25.0);
        comp.observe_step_timing(DraftProposalKind::Copy, 10u, 20.0);
        comp.observe_step_timing(DraftProposalKind::None, 1u, 18.0);
        comp.observe_step_timing(DraftProposalKind::Neural, 1u, -1.0); // ignored
        const auto st = comp.stats();
        CHECK(st.t_draft_step_ms == doctest::Approx(29.0));
        CHECK(st.t_plain_step_ms == doctest::Approx(19.6));
        comp.set_adaptive(false);
        CHECK_FALSE(comp.adaptive());
        comp.reset_adaptive_stats();
        CHECK(comp.stats().t_draft_step_ms == doctest::Approx(10.0));
    }

    // 4. RuntimeConfigStore draft_score_scale + tree_alpha backward-compatible alias
    {
        RuntimeConfigSnapshot init{};
        init.dev_reconfigure_enabled = true;
        RuntimeConfigStore store(init);
        auto r_ok = store.apply_json({{"draft_score_scale", 0.65}});
        REQUIRE(r_ok.ok());
        CHECK(r_ok.value().tree_config_changed);
        const auto j = store.to_json();
        CHECK(j["draft_score_scale"].get<float>() == doctest::Approx(0.65f));
        CHECK(j["tree_alpha"].get<float>() == doctest::Approx(0.65f));
        CHECK_FALSE(store.apply_json({{"draft_score_scale", 0.0}}).ok());
        CHECK_FALSE(store.apply_json({{"draft_score_scale", 1.2}}).ok());
        CHECK_FALSE(store.apply_json({{"draft_score_scale", "bad"}}).ok());
    }

    // 5. Autopilot CLI/env/JSON support for --draft-score-scale & VALINOR_DRAFT_SCORE_SCALE
    {
        struct MemEnv final : IEnvProvider {
            std::unordered_map<std::string, std::string> vars;
            std::optional<std::string> get(std::string_view name) const override {
                auto it = vars.find(std::string(name));
                return (it == vars.end()) ? std::nullopt : std::optional<std::string>(it->second);
            }
        } env;
        env.vars["VALINOR_DRAFT_SCORE_SCALE"] = "0.6";
        const auto ov_env = parse_user_overrides({}, env);
        REQUIRE(ov_env.tree_alpha.has_value());
        CHECK(*ov_env.tree_alpha == doctest::Approx(0.6));
        CHECK(ov_env.src_tree_alpha == SettingSource::Env);

        const std::vector<std::string> cli_args = {"--draft-score-scale", "0.55", "--draft-min-path-prob", "0.03"};
        const auto ov_cli = parse_user_overrides(cli_args, env);
        REQUIRE(ov_cli.tree_alpha.has_value());
        CHECK(*ov_cli.tree_alpha == doctest::Approx(0.55));
        CHECK(ov_cli.src_tree_alpha == SettingSource::Cli);
        REQUIRE(ov_cli.tree_min_p.has_value());
        CHECK(*ov_cli.tree_min_p == doctest::Approx(0.03));

        AutopilotPlan plan{};
        plan.active     = true;
        plan.supported  = true;
        plan.tree_alpha = 0.55;
        const auto pj = nlohmann::json::parse(format_autopilot_plan_json(plan));
        CHECK(pj["draft_score_scale"].get<double>() == doctest::Approx(0.55));
        CHECK(pj["tree_alpha"].get<double>() == doctest::Approx(0.55));
        CHECK(format_autopilot_plan_text(plan).find("score_scale=0.55") != std::string::npos);
    }

    // 6. POST /dev/reconfigure reset_metrics resets /v1/monitor/metrics step counters to 0
    {
        auto srv = start_draft_test_server("s02_reset_metrics", nullptr, 1u, 15u);
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>(8u, static_cast<int32_t>('z')));
        httplib::Client cli("127.0.0.1", srv->port);
        auto r1 = cli.Post(
            "/v1/completions",
            R"({"model":"Draft-Test-CPU","prompt":[10,11,12,13],"max_tokens":5,"temperature":0.0,"cache_prompt":false})",
            "application/json");
        REQUIRE(r1 != nullptr);
        REQUIRE(r1->status == 200);
        auto m1 = cli.Get("/v1/monitor/metrics");
        REQUIRE(m1 != nullptr);
        REQUIRE(m1->status == 200);
        CHECK(nlohmann::json::parse(m1->body)["decode_steps"].get<uint64_t>() == 4u);

        auto rr = cli.Post("/dev/reconfigure", R"({"reset_metrics":true})", "application/json");
        REQUIRE(rr != nullptr);
        REQUIRE(rr->status == 200);

        auto m2 = cli.Get("/v1/monitor/metrics");
        REQUIRE(m2 != nullptr);
        REQUIRE(m2->status == 200);
        const auto jm2 = nlohmann::json::parse(m2->body);
        CHECK(jm2["decode_steps"].get<uint64_t>() == 0u);
        CHECK(jm2["rows_used"].get<uint64_t>() == 0u);
        CHECK(jm2["last_step_kind"].get<std::string>() == "none");
    }
}

// ===========================================================================
// S1.2 + S1.4 Regression Guards: Cold None Timing Poisoning & Budget-Aware Tree Defaults
// ===========================================================================
TEST_CASE("S1.2 Regression Guard: Cold initial None step & warm-up spikes cannot poison t_plain_step_ms or lock Copy out") {
    auto sdr = SuffixDrafter::create();
    REQUIRE(sdr.ok());
    StubNeuralChainDrafter neural;
    CompositeDrafter comp(&sdr.value(), &neural);

    // 1. Cold initial None step (e.g. one-time HIP Graph capture = 200 ms) BEFORE any Neural step
    //    must be ignored so it cannot permanently set t_plain_step_ms = 200 ms >> t_draft_step_ms!
    comp.observe_step_timing(DraftProposalKind::None, 1u, 200.0);
    comp.observe_step_timing(DraftProposalKind::Neural, 4u, 16.0);
    comp.observe_step_timing(DraftProposalKind::Neural, 4u, 16.0);
    const auto st_after_cold = comp.stats();
    CHECK(st_after_cold.t_draft_step_ms == doctest::Approx(16.0));
    CHECK(st_after_cold.t_plain_step_ms <= st_after_cold.t_draft_step_ms);
    CHECK(st_after_cold.t_plain_step_ms == doctest::Approx(16.0 * 0.85));

    // 2. Even a subsequent transient warm-up spike on Copy/None is physically bounded by t_draft_step_ms
    comp.observe_step_timing(DraftProposalKind::None, 1u, 180.0);
    const auto st_after_spike = comp.stats();
    CHECK(st_after_spike.t_plain_step_ms <= st_after_spike.t_draft_step_ms);

    // 3. With a strong 12-token file-edit suffix match, Copy MUST be selected (never permanently locked out!)
    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 12; ++i) {
        prompt.push_back(100 + i);
    }
    for (int32_t i = 0; i < 15; ++i) {
        prompt.push_back(200 + i);
    }
    prompt.push_back(999);
    for (int32_t i = 0; i < 12; ++i) {
        prompt.push_back(100 + i);
    }
    REQUIRE(comp.observe_prompt(prompt).ok());

    const HipStream dummy_stream{};
    const TreeConfig tcfg{1.0f, 0.0f, 8u, 8u};
    bool chose_copy = false;
    for (int step = 0; step < 6; ++step) {
        DraftTree tree{};
        REQUIRE(comp.propose_tree(dummy_stream, 111, nullptr, tcfg, tree).ok());
        if (comp.last_proposal_kind() == DraftProposalKind::Copy) {
            chose_copy = true;
            break;
        }
        // Target matches the suffix continuation so shadow class rate climbs quickly
        const std::array<int32_t, 4> acc = {200, 201, 202, 203};
        REQUIRE(comp.commit_accepted(acc, {}).ok());
        comp.observe_step_timing(DraftProposalKind::Neural, 4u, 16.0);
        REQUIRE(comp.observe_prompt(prompt).ok());
    }
    CHECK(chose_copy);
    CHECK(comp.stats().suffix_proposals >= 1u);
}

TEST_CASE("S1.4 Regression Guard: Autopilot selects softened tree defaults for 16-row models and unsoftened defaults for 8-row models") {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    GpuDeviceInfo gpu{};
    gpu.device_index       = 0;
    gpu.rocm_ordinal       = 0;
    gpu.gfx_target_version = 110000u;
    gpu.arch               = classify_gfx_version(110000u);
    gpu.vram_total_mib     = 20480u;
    gpu.vram_used_mib      = 384u;
    gpu.vram_free_mib      = 20096u;
    gpu.render_accessible  = true;
    gpu.is_unified         = false;
    gpu.is_discrete        = true;
    gpu.is_free            = is_gpu_free_for_plan(gpu);

    HardwareSnapshot hw{};
    hw.probed        = true;
    hw.is_windows    = false;
    hw.cpu_cores     = 16u;
    hw.ram_total_mib = 131072u;
    hw.ram_avail_mib = 98304u;
    hw.gpus.push_back(gpu);

    GgufModelSummary dflash{};
    dflash.architecture            = "dflash";
    dflash.draft_kind              = DraftKind::DFlash2;
    dflash.block_count             = 5u;
    dflash.total_tensor_bytes      = 1984ULL * kMiB;
    dflash.selector_codebook_bytes = 395ULL * kMiB;
    dflash.dflash_fc_bytes         = 121ULL * kMiB;
    dflash.header_hash             = 0xDD02ULL;

    // 1. Wide 16-row tree (muse-glimmer -> draft_n_max = 15): keeps 0.7 / 0.02
    GgufModelSummary muse{};
    muse.architecture          = "muse-glimmer";
    muse.block_count           = 52u;
    muse.embedding_length      = 6656u;
    muse.feed_forward_length   = 19968u;
    muse.head_count            = 32u;
    muse.head_count_kv         = 2u;
    muse.key_length            = 128u;
    muse.sliding_window        = 2048u;
    muse.vocab_size            = 202048u;
    muse.context_length        = 262144u;
    muse.dense_bytes           = 14947ULL * kMiB;
    muse.embed_bytes           = 722ULL * kMiB;
    muse.ffn_dense_bytes       = 11122ULL * kMiB;
    muse.q4k_dense_bytes       = 13452ULL * kMiB;
    muse.total_tensor_bytes    = muse.dense_bytes;
    muse.dominant_weight_quant = GgufQuantType::Q4_K;
    muse.header_hash           = 0xBB03ULL;

    AutopilotInput in_muse{};
    in_muse.hw      = hw;
    in_muse.model   = muse;
    in_muse.drafter = dflash;
    const auto plan_muse = plan_autopilot(in_muse);
    CHECK(plan_muse.draft_n_max == 15);
    CHECK(plan_muse.tree_alpha == doctest::Approx(0.7));
    CHECK(plan_muse.tree_min_p == doctest::Approx(0.02));

    // 2. Compact 8-row tree (nemotron_h_moe -> draft_n_max = 7): uses 1.0 / 0.0 so depth 4..7 prose paths survive
    GgufModelSummary casc{};
    casc.architecture          = "nemotron_h_moe";
    casc.block_count           = 52u;
    casc.embedding_length      = 2688u;
    casc.feed_forward_length   = 1856u;
    casc.head_count            = 32u;
    casc.head_count_kv         = 2u;
    casc.key_length            = 128u;
    casc.vocab_size            = 131072u;
    casc.expert_count          = 128u;
    casc.expert_used_count     = 6u;
    casc.context_length        = 262144u;
    casc.dense_bytes           = 2400ULL * kMiB;
    casc.moe_expert_bytes      = 12800ULL * kMiB;
    casc.total_tensor_bytes    = casc.dense_bytes + casc.moe_expert_bytes;
    casc.dominant_weight_quant = GgufQuantType::IQ4_NL;
    casc.header_hash           = 0xAA03ULL;

    AutopilotInput in_casc{};
    in_casc.hw      = hw;
    in_casc.model   = casc;
    in_casc.drafter = dflash;
    const auto plan_casc = plan_autopilot(in_casc);
    CHECK(plan_casc.draft_n_max == 7);
    CHECK(plan_casc.tree_alpha == doctest::Approx(1.0));
    CHECK(plan_casc.tree_min_p == doctest::Approx(0.0));

    // 3. Explicit CLI overrides still win on both
    AutopilotInput in_casc_ov = in_casc;
    in_casc_ov.overrides.tree_alpha     = 0.85;
    in_casc_ov.overrides.src_tree_alpha = SettingSource::Cli;
    in_casc_ov.overrides.tree_min_p     = 0.01;
    in_casc_ov.overrides.src_tree_min_p = SettingSource::Cli;
    const auto plan_casc_ov = plan_autopilot(in_casc_ov);
    CHECK(plan_casc_ov.tree_alpha == doctest::Approx(0.85));
    CHECK(plan_casc_ov.tree_min_p == doctest::Approx(0.01));
    CHECK(plan_casc_ov.src_tree_alpha == SettingSource::Cli);
    CHECK(plan_casc_ov.src_tree_min_p == SettingSource::Cli);
}

TEST_CASE("S1.2 Repeatability Guard: CompositeDrafter choices use fixed per-model/card ratio and are 100% invariant to live step timings") {
    // 1. Fixed plain/draft ratio lookup is deterministic per model architecture and GPU topology
    CHECK(resolve_fixed_plain_to_draft_step_ratio("muse-glimmer", GpuArch::Gfx12, 1u, false) == doctest::Approx(0.87f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("muse-glimmer", GpuArch::Gfx12, 1u, true)  == doctest::Approx(0.81f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("muse-glimmer", GpuArch::Gfx11, 1u, false) == doctest::Approx(0.88f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("muse-glimmer", GpuArch::Gfx11, 2u, false) == doctest::Approx(0.85f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("nemotron_h_moe", GpuArch::Gfx12, 1u, false) == doctest::Approx(0.83f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("nemotron_h_moe", GpuArch::Gfx11, 1u, false) == doctest::Approx(0.84f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("nemotron_h_moe", GpuArch::Gfx11, 2u, false) == doctest::Approx(0.82f));
    CHECK(resolve_fixed_plain_to_draft_step_ratio("unknown", GpuArch::Unknown, 1u, false) == doctest::Approx(0.85f));

    // 2. Feed two wildly different live timing series into two identical CompositeDrafter instances:
    //    - Series A reports fast Copy/plain steps (4 ms) vs slow Neural steps (30 ms)
    //    - Series B reports slow Copy/plain steps (29.8 ms) vs Neural steps (30 ms)
    //    Live timings MUST still be logged in stats(), yet EVERY propose_tree() choice MUST be 100% identical!
    auto sdr_a = SuffixDrafter::create();
    auto sdr_b = SuffixDrafter::create();
    REQUIRE(sdr_a.ok());
    REQUIRE(sdr_b.ok());
    StubNeuralChainDrafter neural_a;
    StubNeuralChainDrafter neural_b;

    CompositeDrafterConfig ccfg{};
    ccfg.adaptive                 = true;
    ccfg.default_plain_step_ratio = resolve_fixed_plain_to_draft_step_ratio("nemotron_h_moe", GpuArch::Gfx12, 1u, false);
    CompositeDrafter comp_a(&sdr_a.value(), &neural_a, ccfg);
    CompositeDrafter comp_b(&sdr_b.value(), &neural_b, ccfg);

    // Seed both drafters with opposite live step-time series (borderline copy-vs-draft regime!)
    for (int i = 0; i < 6; ++i) {
        comp_a.observe_step_timing(DraftProposalKind::Neural, 4u, 30.0);
        comp_a.observe_step_timing(DraftProposalKind::Copy,   4u,  4.0);
        comp_b.observe_step_timing(DraftProposalKind::Neural, 4u, 30.0);
        comp_b.observe_step_timing(DraftProposalKind::Copy,   4u, 29.8);
    }
    CHECK(comp_a.stats().t_plain_step_ms < 10.0);
    CHECK(comp_b.stats().t_plain_step_ms > 25.0);

    // Construct a borderline 6-token suffix match (class 1, cold prior 0.45 -> rises smoothly with partial hits)
    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 6; ++i) prompt.push_back(300 + i);
    for (int32_t i = 0; i < 12; ++i) prompt.push_back(400 + i);
    prompt.push_back(999);
    for (int32_t i = 0; i < 6; ++i) prompt.push_back(300 + i);

    const HipStream dummy_stream{};
    const TreeConfig tcfg{1.0f, 0.0f, 8u, 8u};
    const std::array<std::vector<int32_t>, 12> accepted_seq = {{
        {400, 401, 402, 403},
        {400, 401, 402, 403},
        {400, 401, 402, 888},
        {400, 401, 402, 403, 404},
        {400, 401, 888, 889},
        {400, 401, 402, 403},
        {400, 401, 402, 403, 404},
        {400, 888, 889, 890},
        {400, 401, 402, 403},
        {400, 401, 402, 403},
        {400, 401, 402, 403, 404},
        {400, 401, 402, 403},
    }};

    std::vector<DraftProposalKind> run1_kinds;
    for (size_t step = 0u; step < accepted_seq.size(); ++step) {
        REQUIRE(comp_a.observe_prompt(prompt).ok());
        REQUIRE(comp_b.observe_prompt(prompt).ok());
        DraftTree ta{};
        DraftTree tb{};
        REQUIRE(comp_a.propose_tree(dummy_stream, 305, nullptr, tcfg, ta).ok());
        REQUIRE(comp_b.propose_tree(dummy_stream, 305, nullptr, tcfg, tb).ok());

        CHECK(comp_a.last_proposal_kind() == comp_b.last_proposal_kind());
        CHECK(ta.n_nodes == tb.n_nodes);
        for (uint32_t ni = 0u; ni < ta.n_nodes; ++ni) {
            CHECK(ta.tokens[ni] == tb.tokens[ni]);
        }
        run1_kinds.push_back(comp_a.last_proposal_kind());

        REQUIRE(comp_a.commit_accepted(accepted_seq[step], {}).ok());
        REQUIRE(comp_b.commit_accepted(accepted_seq[step], {}).ok());
        comp_a.observe_step_timing(comp_a.last_proposal_kind(), static_cast<uint32_t>(accepted_seq[step].size()), 4.0 + static_cast<double>(step));
        comp_b.observe_step_timing(comp_b.last_proposal_kind(), static_cast<uint32_t>(accepted_seq[step].size()), 29.8 - 0.1 * static_cast<double>(step));
    }
    CHECK(comp_a.stats().suffix_proposals == comp_b.stats().suffix_proposals);
    CHECK(comp_a.stats().neural_proposals == comp_b.stats().neural_proposals);
    CHECK(comp_a.stats().suffix_proposals >= 1u);

    // 3. reset_state() restores deterministic priors so re-running the exact same sequence on a long-lived server
    //    produces 100% identical copy-vs-draft decisions on Run 2 (even with live timings still recorded)!
    comp_a.reset_state();
    for (size_t step = 0u; step < accepted_seq.size(); ++step) {
        REQUIRE(comp_a.observe_prompt(prompt).ok());
        DraftTree ta{};
        REQUIRE(comp_a.propose_tree(dummy_stream, 305, nullptr, tcfg, ta).ok());
        CHECK(comp_a.last_proposal_kind() == run1_kinds[step]);
        REQUIRE(comp_a.commit_accepted(accepted_seq[step], {}).ok());
    }
}
