#include "../src/llama-shard-resolve.h"
#include "../src/llama-model-loader.h"
#include "arg.h"
#include "common.h"
#include "log.h"
#include "preset.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#endif

namespace fs = std::filesystem;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return false; \
    } \
} while (0)

// Windows DLLs do not export llama_model_loader. Only direct registration checks
// are guarded; resolver, public API and CLI checks still run on shared builds.

// Unique directory per invocation so concurrent runs cannot delete each other's fixtures.
struct fixture_dir {
    fs::path dir;
    fixture_dir() {
        static std::atomic<uint64_t> counter{0};
        const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const auto pid = (uint64_t) _getpid();
#else
        const auto pid = (uint64_t) getpid();
#endif
        dir = fs::temp_directory_path() / ("llama-external-shard-" + std::to_string(pid) + "-" +
                                           std::to_string(now) + "-" + std::to_string(++counter));
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec) {
            throw std::runtime_error("failed to create fixture directory: " + dir.string());
        }
    }
    ~fixture_dir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    // GGML expects UTF-8 even when the Windows system code page differs.
    std::string path(const std::string & name) const { return (dir / fs::u8path(name)).u8string(); }
};

struct kv_fixture {
    std::vector<std::pair<std::string, uint32_t>> u32;
    std::vector<std::pair<std::string, std::string>> str;
    std::vector<std::pair<std::string, int64_t>> i64;
    std::vector<std::pair<std::string, std::vector<uint64_t>>> arr_u64;
    std::vector<std::pair<std::string, std::vector<uint32_t>>> arr_u32;
    std::vector<std::pair<std::string, std::vector<int64_t>>> arr_i64;
};

// Writes real tensor data so both the resolver and the production loader registration
// path can consume the fixture. Failures throw instead of disappearing under NDEBUG.
static void write_gguf(
        const std::string & path,
        const std::vector<std::pair<std::string, int64_t>> & tensors,
        uint16_t split_count = 0,
        uint16_t split_no = 0,
        int32_t declared_tensors = -1,
        const kv_fixture & kv = {}) {
    gguf_context * ctx = gguf_init_empty();
    if (!ctx) throw std::runtime_error("gguf_init_empty failed");
    gguf_set_val_str(ctx, "general.architecture", "hy_v4_flash");
    if (split_count > 0) {
        gguf_set_val_u16(ctx, "split.count", split_count);
        gguf_set_val_u16(ctx, "split.no", split_no);
    }
    if (declared_tensors >= 0) {
        gguf_set_val_i32(ctx, "split.tensors.count", declared_tensors);
    }
    for (const auto & [k, v] : kv.u32) {
        gguf_set_val_u32(ctx, k.c_str(), v);
    }
    for (const auto & [k, v] : kv.str) {
        gguf_set_val_str(ctx, k.c_str(), v.c_str());
    }
    for (const auto & [k, v] : kv.i64) {
        gguf_set_val_i64(ctx, k.c_str(), v);
    }
    for (const auto & [k, values] : kv.arr_u64) {
        if (values.size() == 1) gguf_set_val_u64(ctx, k.c_str(), values[0]);
        else if (!values.empty()) gguf_set_arr_data(ctx, k.c_str(), GGUF_TYPE_UINT64, values.data(), values.size());
    }
    for (const auto & [k, values] : kv.arr_u32) {
        if (!values.empty()) gguf_set_arr_data(ctx, k.c_str(), GGUF_TYPE_UINT32, values.data(), values.size());
    }
    for (const auto & [k, values] : kv.arr_i64) {
        if (values.size() == 1) gguf_set_val_i64(ctx, k.c_str(), values[0]);
        else if (!values.empty()) gguf_set_arr_data(ctx, k.c_str(), GGUF_TYPE_INT64, values.data(), values.size());
    }
    ggml_init_params gp = { 16 * 1024 * 1024, nullptr, /*no_alloc=*/false };
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) { gguf_free(ctx); throw std::runtime_error("ggml_init failed"); }
    for (const auto & [name, ne] : tensors) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(ctx, t);
    }
    const bool wrote = gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/false);
    ggml_free(gctx);
    gguf_free(ctx);
    if (!wrote) throw std::runtime_error("failed to write GGUF fixture: " + path);
}

struct log_capture {
    std::string text;
    ggml_log_callback prev_cb = nullptr;
    void * prev_ud = nullptr;

    log_capture() { llama_log_get(&prev_cb, &prev_ud); llama_log_set(cb, this); }
    ~log_capture() { llama_log_set(prev_cb, prev_ud); }

    void clear() { text.clear(); }
    bool contains(const char * needle) const { return text.find(needle) != std::string::npos; }

private:
    static void cb(ggml_log_level level, const char * msg, void * ud) {
        if (level == GGML_LOG_LEVEL_ERROR && msg && ud) {
            ((log_capture *) ud)->text += msg;
        }
    }
};

static bool check_loader_registration(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    std::vector<std::string> no_backbone;

    // Single-file backbone with an embedded PLE replaced by a stripped external PLE.
    // Exercises the real loader's primary ownership transfer and tensor registration.
#if !defined(_WIN32) || !defined(LLAMA_SHARED)
    {
        const std::string base = fx.path("single.gguf");
        const std::string ext  = fx.path("external-ple.gguf");
        write_gguf(base, {{"tok_embd.weight", 8}, {ple, 16}});
        write_gguf(ext,  {{ple, 16}});
        std::vector<std::string> extras = {ext};
        llama_model_loader ml(nullptr, nullptr, nullptr, base, no_backbone, extras,
                              llama_shard_resolve::backbone_mode::auto_discover,
                              nullptr, LLAMA_LOAD_MODE_NONE, true, true, false, nullptr, nullptr);
        CHECK(ml.metadata != nullptr);
        CHECK(ml.file_paths == std::vector<std::string>({base, ext}));
        CHECK(ml.get_weight("tok_embd.weight") != nullptr);
        CHECK(ml.get_weight("tok_embd.weight")->idx == 0);
        CHECK(ml.get_weight(ple.c_str()) != nullptr);
        CHECK(ml.get_weight(ple.c_str())->idx == 1);
        CHECK(ml.discarded.count(0) == 1);
        CHECK(ml.resolved_backbone_paths == std::vector<std::string>({base}));
        CHECK(ml.resolved_extra_paths == std::vector<std::string>({ext}));
    }
#endif

    // Three logical backbone splits with the middle PLE-only slot superseded.
    {
        const std::string s1  = fx.path("HY4.1-00001-of-00003.gguf");
        const std::string s2  = fx.path("HY4.1-00002-of-00003.gguf");
        const std::string s3  = fx.path("HY4.1-00003-of-00003.gguf");
        const std::string ext = fx.path("HY4.1-per_layer_token_embd-Q8_0.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 3, 0, 3);
        write_gguf(s2, {{ple, 16}}, 3, 1, 0);
        write_gguf(s3, {{"blk.0.ffn_up_exps.weight", 16}}, 3, 2, 0);
        write_gguf(ext, {{ple, 16}});

        const auto inv0 = llama_shard_resolve::resolve(s1, no_backbone, {ext},
                                                       llama_shard_resolve::backbone_mode::auto_discover);
        CHECK(inv0.ok);
        CHECK(inv0.n_skipped == 1 && inv0.n_backbone_files == 2 && inv0.n_overridden == 0);
        CHECK(inv0.effective_tensors == 3);
        CHECK(inv0.logical_backbone_paths() == std::vector<std::string>({s1, s2, s3}));
        CHECK(inv0.backbone_paths() == std::vector<std::string>({s1, s3}));

#if !defined(_WIN32) || !defined(LLAMA_SHARED)
        std::vector<std::string> extras = {ext};
        llama_model_loader ml(nullptr, nullptr, nullptr, s1, no_backbone, extras,
                              llama_shard_resolve::backbone_mode::auto_discover,
                              nullptr, LLAMA_LOAD_MODE_NONE, true, true, false, nullptr, nullptr);
        CHECK(ml.get_weight("tok_embd.weight")->idx == 0);
        CHECK(ml.get_weight("blk.0.ffn_up_exps.weight")->idx == 1);
        CHECK(ml.get_weight(ple.c_str())->idx == 2);
        CHECK(ml.resolved_backbone_paths == inv0.logical_backbone_paths());
#endif

        // Rank 1 passes the complete logical inventory; the resolver must make the same decisions.
        const auto logical = inv0.logical_backbone_paths();
        const auto inv1 = llama_shard_resolve::resolve(logical[0], logical, {ext},
                                                       llama_shard_resolve::backbone_mode::explicit_ordered);
        CHECK(inv1.ok);
        CHECK(inv1.n_skipped == 1 && inv1.n_backbone_files == 2 && inv1.n_overridden == 0);
        CHECK(inv1.backbone_paths() == inv0.backbone_paths());
        CHECK(inv1.extra_paths() == inv0.extra_paths());
    }

    // Three logical splits where the numbered PLE shard is entirely absent and
    // supplied by an external replacement.
    {
        const std::string s1  = fx.path("omitted-00001-of-00003.gguf");
        const std::string s2  = fx.path("omitted-00002-of-00003.gguf");
        const std::string s3  = fx.path("omitted-00003-of-00003.gguf");
        const std::string ext = fx.path("omitted-per_layer_token_embd.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 3, 0, 3);
        // s2 is intentionally never created (the omitted numbered PLE shard).
        write_gguf(s3, {{"blk.0.ffn_up_exps.weight", 16}}, 3, 2, 0);
        write_gguf(ext, {{ple, 16}});

        const auto inv0 = llama_shard_resolve::resolve(s1, no_backbone, {ext},
                                                       llama_shard_resolve::backbone_mode::auto_discover);
        CHECK(inv0.ok);
        CHECK(inv0.n_skipped == 1 && inv0.n_backbone_files == 2 && inv0.n_overridden == 0);
        CHECK(inv0.effective_tensors == 3);
        CHECK(inv0.logical_backbone_paths() == std::vector<std::string>({s1, s2, s3}));
        CHECK(inv0.backbone_paths() == std::vector<std::string>({s1, s3}));
        CHECK(inv0.extra_paths() == std::vector<std::string>({ext}));

#if !defined(_WIN32) || !defined(LLAMA_SHARED)
        std::vector<std::string> extras = {ext};
        llama_model_loader ml(nullptr, nullptr, nullptr, s1, no_backbone, extras,
                              llama_shard_resolve::backbone_mode::auto_discover,
                              nullptr, LLAMA_LOAD_MODE_NONE, true, true, false, nullptr, nullptr);
        CHECK(ml.file_paths == std::vector<std::string>({s1, s3, ext}));
        CHECK(ml.get_weight("tok_embd.weight")->idx == 0);
        CHECK(ml.get_weight("blk.0.ffn_up_exps.weight")->idx == 1);
        CHECK(ml.get_weight(ple.c_str()) != nullptr);
        CHECK(ml.get_weight(ple.c_str())->idx == 2);
        CHECK(ml.discarded.empty());
        CHECK(ml.resolved_backbone_paths == inv0.logical_backbone_paths());
        CHECK(ml.resolved_extra_paths == inv0.extra_paths());
#endif

        // Rank 1 passes the complete logical inventory including the absent slot.
        const auto logical = inv0.logical_backbone_paths();
        const auto inv1 = llama_shard_resolve::resolve(logical[0], logical, {ext},
                                                       llama_shard_resolve::backbone_mode::explicit_ordered);
        CHECK(inv1.ok);
        CHECK(inv1.n_skipped == 1 && inv1.n_backbone_files == 2 && inv1.n_overridden == 0);
        CHECK(inv1.logical_backbone_paths() == logical);
        CHECK(inv1.backbone_paths() == inv0.backbone_paths());
        CHECK(inv1.extra_paths() == inv0.extra_paths());
    }
    return true;
}

static bool check_public_and_common_entry_points(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    log_capture logs;
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;

    // Two-file backbone with an intentionally incomplete declared tensor count:
    // the same fixture must produce resolution-stage errors in all production entry points,
    // with automatic discovery (common_load_model / file_ex) vs strict explicit list differing.
    {
        const std::string s1  = fx.path("entry-00001-of-00002.gguf");
        const std::string s2  = fx.path("entry-00002-of-00002.gguf");
        const std::string ext = fx.path("entry-ple.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 2, 0, 3);
        write_gguf(s2, {{"blk.0.ffn_up_exps.weight", 16}}, 2, 1, 0);
        write_gguf(ext, {{ple, 16}});

        const std::vector<std::string> extras = {ext};
        const char * c_ext = ext.c_str();
        const char * c_s1  = s1.c_str();

        logs.clear();
        CHECK(common_load_model(s1, extras, params) == nullptr);
        CHECK(logs.contains("incomplete model"));
        CHECK(!logs.contains("invalid split count"));

        logs.clear();
        CHECK(llama_model_load_from_file_ex(c_s1, &c_ext, 1, params) == nullptr);
        CHECK(logs.contains("incomplete model"));

        logs.clear();
        CHECK(llama_model_load_from_splits_ex(&c_s1, 1, &c_ext, 1, params) == nullptr);
        CHECK(logs.contains("invalid split count"));

        // Explicit complete custom-named backbone + external PLE resolves cleanly.
        fs::create_directories(fx.dir / "a");
        fs::create_directories(fx.dir / "b");
        const std::string c1 = fx.path("a/HY-00001-of-00002.gguf");
        const std::string c2 = fx.path("b/HY-weights.gguf");
        write_gguf(c1, {{"tok_embd.weight", 8}}, 2, 0, 2);
        write_gguf(c2, {{"blk.0.ffn_up_exps.weight", 16}}, 2, 1, 0);
        const auto inv = llama_shard_resolve::resolve(c1, {c1, c2}, {ext},
                                                      llama_shard_resolve::backbone_mode::explicit_ordered);
        CHECK(inv.ok);
        CHECK(inv.backbone_paths() == std::vector<std::string>({c1, c2}));
        CHECK(!llama_shard_resolve::resolve(c1, {c1}, {ext},
                                            llama_shard_resolve::backbone_mode::explicit_ordered).ok);

        // Invalid pointer/count combinations fail cleanly.
        CHECK(llama_model_load_from_file_ex(nullptr, &c_ext, 1, params) == nullptr);
        CHECK(llama_model_load_from_file_ex(c_s1, nullptr, 1, params) == nullptr);
        CHECK(llama_model_load_from_splits_ex(nullptr, 1, &c_ext, 1, params) == nullptr);
        CHECK(llama_model_load_from_splits_ex(&c_s1, 1, nullptr, 1, params) == nullptr);

        // Individual null entries inside otherwise valid arrays fail cleanly.
        const char * null_ext[2] = { c_ext, nullptr };
        const char * null_paths[2] = { c_s1, nullptr };
        logs.clear();
        CHECK(llama_model_load_from_file_ex(c_s1, null_ext, 2, params) == nullptr);
        CHECK(logs.contains("extras[1] is NULL"));
        logs.clear();
        CHECK(llama_model_load_from_splits(null_paths, 2, params) == nullptr);
        CHECK(logs.contains("paths[1] is NULL"));
        logs.clear();
        CHECK(llama_model_load_from_splits_ex(null_paths, 2, &c_ext, 1, params) == nullptr);
        CHECK(logs.contains("paths[1] is NULL"));
        logs.clear();
        CHECK(llama_model_load_from_splits_ex(&c_s1, 1, null_ext, 2, params) == nullptr);
        CHECK(logs.contains("extras[1] is NULL"));
    }
    return true;
}

static bool check_validation(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    const std::vector<std::string> no_backbone;
    const auto auto_mode = llama_shard_resolve::backbone_mode::auto_discover;

    // Embedded PLE + one missing unrelated numbered tensor + external PLE must fail.
    {
        const std::string s1  = fx.path("guard-00001-of-00002.gguf");
        const std::string s2  = fx.path("guard-00002-of-00002.gguf");
        const std::string ext = fx.path("guard-ple.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}, {ple, 16}}, 2, 0, 3);
        write_gguf(ext, {{ple, 16}});
        // The second split must be missing, not merely unreadable.
        CHECK(!fs::exists(fs::u8path(s2)));
        CHECK(!llama_shard_resolve::resolve(s1, no_backbone, {ext}, auto_mode).ok);
    }

    // Missing declared tensor count on a multi-split model must fail.
    {
        const std::string s1  = fx.path("count-00001-of-00002.gguf");
        const std::string s2  = fx.path("count-00002-of-00002.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 2, 0, -1);
        write_gguf(s2, {{"blk.0.ffn_up_exps.weight", 16}}, 2, 1, 0);
        auto inv = llama_shard_resolve::resolve(s1, no_backbone, {}, auto_mode);
        CHECK(!inv.ok);
        CHECK(inv.error.find("split.tensors.count") != std::string::npos);
    }

    // Split identity of an existing PLE-only shard is validated before skipping.
    {
        const std::string s1  = fx.path("ident-00001-of-00002.gguf");
        const std::string s2  = fx.path("ident-00002-of-00002.gguf");
        const std::string ext = fx.path("ident-ple.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 2, 0, 2);
        write_gguf(s2, {{ple, 16}}, 2, 0, 0); // wrong split.no
        write_gguf(ext, {{ple, 16}});
        auto inv = llama_shard_resolve::resolve(s1, no_backbone, {ext}, auto_mode);
        CHECK(!inv.ok);
        CHECK(inv.error.find("invalid split file idx") != std::string::npos);
    }

    // Malformed split filename returns a structured failure instead of throwing.
    {
        const std::string bad = fx.path("not-a-split.gguf");
        write_gguf(bad, {{"tok_embd.weight", 8}}, 2, 0, 2);
        auto inv = llama_shard_resolve::resolve(bad, no_backbone, {}, auto_mode);
        CHECK(!inv.ok);
        CHECK(inv.error.find("invalid split file name") != std::string::npos);
    }

    // split.count==1 accepts absent or zero split.no (single-file
    // GGUFs omit split.no); a present nonzero split.no stays illegal.
    {
        const std::string absent = fx.path("count1-absent.gguf");
        kv_fixture absent_kv;
        absent_kv.u32.push_back({"split.count", 1}); // split_count arg 0 -> no split.no written
        write_gguf(absent, {{ple, 16}}, 0, 0, -1, absent_kv);
        CHECK(llama_shard_resolve::resolve(absent, no_backbone, {}, auto_mode).ok);

        const std::string zero = fx.path("count1-zero.gguf");
        write_gguf(zero, {{ple, 16}}, 1, 0, -1);
        CHECK(llama_shard_resolve::resolve(zero, no_backbone, {}, auto_mode).ok);

        const std::string nonzero = fx.path("count1-nonzero.gguf");
        write_gguf(nonzero, {{ple, 16}}, 1, 1, -1);
        auto inv = llama_shard_resolve::resolve(nonzero, no_backbone, {}, auto_mode);
        CHECK(!inv.ok);
        CHECK(inv.error.find("illegal split file idx") != std::string::npos);

        // Present but malformed split.no must stay rejected for split.count==1.
        const std::string bad_no = fx.path("count1-bad-no.gguf");
        kv_fixture bad_kv;
        bad_kv.u32.push_back({"split.count", 1});
        bad_kv.str.push_back({"split.no", "1"});
        write_gguf(bad_no, {{ple, 16}}, 0, 0, -1, bad_kv);
        auto bad_inv = llama_shard_resolve::resolve(bad_no, no_backbone, {}, auto_mode);
        CHECK(!bad_inv.ok);
        CHECK(bad_inv.error.find("invalid split.no type") != std::string::npos);
    }
    return true;
}

static bool check_metadata_compat(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    const std::vector<std::string> no_backbone;
    const auto auto_mode = llama_shard_resolve::backbone_mode::auto_discover;
    const std::string pad_key = "hy_v4_flash.engram.pad_token_id";
    const std::string offsets_key = "hy_v4_flash.ple.head_offsets";

    const std::string base = fx.path("meta-base.gguf");
    const std::string ext  = fx.path("meta-stripped.gguf");
    const std::string same = fx.path("meta-same.gguf");
    const std::string bad_pad = fx.path("meta-bad-pad.gguf");
    const std::string bad_offsets = fx.path("meta-bad-offsets.gguf");
    const std::string bad_width = fx.path("meta-bad-width.gguf");

    kv_fixture base_kv;
    base_kv.u32.push_back({pad_key, 2});
    base_kv.arr_u64.push_back({offsets_key, {3, 7, 11}});
    write_gguf(base, {{"tok_embd.weight", 8}, {ple, 16}}, 0, 0, -1, base_kv);
    write_gguf(ext, {{ple, 16}});
    write_gguf(same, {{ple, 16}}, 0, 0, -1, base_kv);

    // Stripped table: insufficient (not contradictory), usable with loader warning.
    auto inv = llama_shard_resolve::resolve(base, no_backbone, {ext}, auto_mode);
    CHECK(inv.ok);
    CHECK(inv.files.back().compat == llama_shard_resolve::ple_compat::insufficient);
    CHECK(llama_shard_resolve::ple_metadata_compat(inv.files[0].gguf.get(), inv.files.back().gguf.get()) ==
          llama_shard_resolve::ple_compat::insufficient);

    // Matching architecture-prefixed metadata: verified.
    inv = llama_shard_resolve::resolve(base, no_backbone, {same}, auto_mode);
    CHECK(inv.ok);
    CHECK(inv.files.back().compat == llama_shard_resolve::ple_compat::verified);

    // Contradictory real numeric pad token id.
    kv_fixture pad_kv;
    pad_kv.u32.push_back({pad_key, 9});
    write_gguf(bad_pad, {{ple, 16}}, 0, 0, -1, pad_kv);
    CHECK(!llama_shard_resolve::resolve(base, no_backbone, {bad_pad}, auto_mode).ok);

    // Contradictory real head offsets.
    kv_fixture offsets_kv;
    offsets_kv.u32.push_back({pad_key, 2});
    offsets_kv.arr_u64.push_back({offsets_key, {3, 8, 11}});
    write_gguf(bad_offsets, {{ple, 16}}, 0, 0, -1, offsets_kv);
    CHECK(!llama_shard_resolve::resolve(base, no_backbone, {bad_offsets}, auto_mode).ok);

    // Cross-width array elements compare by meaningful value
    // (u32 {3,7,11} == u64 {3,7,11}) with per-side strides, no out-of-bounds reads.
    kv_fixture width_kv;
    width_kv.u32.push_back({pad_key, 2});
    width_kv.arr_u32.push_back({offsets_key, {3, 7, 11}});
    write_gguf(bad_width, {{ple, 16}}, 0, 0, -1, width_kv);
    auto width_inv = llama_shard_resolve::resolve(base, no_backbone, {bad_width}, auto_mode);
    CHECK(width_inv.ok);
    CHECK(width_inv.files.back().compat == llama_shard_resolve::ple_compat::verified);

    // Same widths, differing value across the width boundary still contradicts.
    const std::string bad_width_val = fx.path("meta-bad-width-val.gguf");
    kv_fixture width_val_kv;
    width_val_kv.u32.push_back({pad_key, 2});
    width_val_kv.arr_u32.push_back({offsets_key, {3, 8, 11}});
    write_gguf(bad_width_val, {{ple, 16}}, 0, 0, -1, width_val_kv);
    CHECK(!llama_shard_resolve::resolve(base, no_backbone, {bad_width_val}, auto_mode).ok);

    // Non-string general.architecture in the external table is rejected before the
    // string accessor is called.
    {
        const std::string bad_arch = fx.path("meta-bad-arch.gguf");
        gguf_context * ctx = gguf_init_empty();
        gguf_set_val_u32(ctx, "general.architecture", 7);
        ggml_init_params gp = { 16 * 1024 * 1024, nullptr, /*no_alloc=*/false };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 16);
        ggml_set_name(t, ple.c_str());
        gguf_add_tensor(ctx, t);
        CHECK(gguf_write_to_file(ctx, bad_arch.c_str(), /*only_meta=*/false));
        ggml_free(gctx);
        gguf_free(ctx);
        auto bad_inv = llama_shard_resolve::resolve(base, no_backbone, {bad_arch}, auto_mode);
        CHECK(!bad_inv.ok);
        CHECK(bad_inv.error.find("contradictory Engram metadata") != std::string::npos);
    }

    return true;
}

// Minimal scalar assertions: cross-width integer equality by value,
// mixed string/numeric rejected, length mismatch rejected. Classification semantics
// (verified/contradictory/insufficient) are unchanged outside the chosen equality.
static bool check_cross_width_scalar_equality(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    const std::vector<std::string> no_backbone;
    const auto auto_mode = llama_shard_resolve::backbone_mode::auto_discover;
    const std::string pad_key = "hy_v4_flash.engram.pad_token_id";

    // i64 7 vs u32 7: equal across widths -> verified.
    {
        const std::string a = fx.path("cw-u32-7.gguf");
        const std::string b = fx.path("cw-i64-7.gguf");
        kv_fixture ka; ka.u32.push_back({pad_key, 7});
        kv_fixture kb; kb.i64.push_back({pad_key, 7});
        write_gguf(a, {{ple, 16}}, 0, 0, -1, ka);
        write_gguf(b, {{ple, 16}}, 0, 0, -1, kb);
        auto inv = llama_shard_resolve::resolve(a, no_backbone, {b}, auto_mode);
        CHECK(inv.ok);
        CHECK(inv.files.back().compat == llama_shard_resolve::ple_compat::verified);
    }

    // i64 -1 vs u64 max: distinct signed values, compared without wrap -> contradictory.
    {
        const std::string a = fx.path("cw-i64-neg1.gguf");
        const std::string b = fx.path("cw-u64-max.gguf");
        kv_fixture ka; ka.i64.push_back({pad_key, -1});
        kv_fixture kb; kb.arr_u64.push_back({pad_key, {std::numeric_limits<uint64_t>::max()}});
        write_gguf(a, {{ple, 16}}, 0, 0, -1, ka);
        write_gguf(b, {{ple, 16}}, 0, 0, -1, kb);
        CHECK(!llama_shard_resolve::resolve(a, no_backbone, {b}, auto_mode).ok);
    }

    // String "2" vs u32 2: mixed representation -> contradictory.
    {
        const std::string a = fx.path("cw-str-2.gguf");
        const std::string b = fx.path("cw-u32-2.gguf");
        kv_fixture ka; ka.str.push_back({pad_key, "2"});
        kv_fixture kb; kb.u32.push_back({pad_key, 2});
        write_gguf(a, {{ple, 16}}, 0, 0, -1, ka);
        write_gguf(b, {{ple, 16}}, 0, 0, -1, kb);
        CHECK(!llama_shard_resolve::resolve(a, no_backbone, {b}, auto_mode).ok);
    }

    // u64 {3,7} vs u64 {3,7,11}: unequal lengths -> contradictory.
    {
        const std::string a = fx.path("cw-len-2.gguf");
        const std::string b = fx.path("cw-len-3.gguf");
        kv_fixture ka; ka.arr_u64.push_back({pad_key, {3, 7}});
        kv_fixture kb; kb.arr_u64.push_back({pad_key, {3, 7, 11}});
        write_gguf(a, {{ple, 16}}, 0, 0, -1, ka);
        write_gguf(b, {{ple, 16}}, 0, 0, -1, kb);
        CHECK(!llama_shard_resolve::resolve(a, no_backbone, {b}, auto_mode).ok);
    }

    // Empty arrays with incompatible element types must not compare equal.
    {
        gguf_context * a = gguf_init_empty();
        gguf_context * b = gguf_init_empty();
        CHECK(a && b);
        gguf_set_arr_str(a, pad_key.c_str(), nullptr, 0);
        gguf_set_arr_data(b, pad_key.c_str(), GGUF_TYPE_UINT64, nullptr, 0);
        const int ka = gguf_find_key(a, pad_key.c_str());
        const int kb = gguf_find_key(b, pad_key.c_str());
        CHECK(ka >= 0 && kb >= 0);
        CHECK(!llama_shard_resolve::same_array_value(a, ka, b, kb));
        CHECK(llama_shard_resolve::same_array_value(b, kb, b, kb));
        gguf_free(a);
        gguf_free(b);
    }
    return true;
}

// Env mutation is portable — common_set_env routes through _putenv_s
// on Windows and setenv/unsetenv elsewhere (common/common.cpp:1036-1046, declared
// in common/common.h) — and the RAII guard restores the previous value on EVERY
// exit path, including CHECK failures, so repeated invocations on Windows and Linux
// stay isolated. common_get_env reads an unset variable as empty, and common_set_env
// with an empty value unsets on both platforms.
struct env_guard {
    std::string key;
    std::string prev;
    explicit env_guard(const std::string & k) : key(k), prev(common_get_env(k)) {}
    ~env_guard() { common_set_env(key, prev); }
    env_guard(const env_guard &) = delete;
    env_guard & operator=(const env_guard &) = delete;
};

// CLI precedence coverage on every platform (was POSIX-only under
// #ifndef _WIN32 with setenv/unsetenv). Env-only, override and repeat cases; the
// fixture directory is unique per invocation (pid + timestamp + counter) so concurrent
// runs cannot interfere.
static bool check_cli_precedence() {
    env_guard g("LLAMA_ARG_SHARD");

    // Env-only: no CLI shard argument -> shards come from LLAMA_ARG_SHARD alone.
    common_set_env("LLAMA_ARG_SHARD", "/env/A.gguf,/env/B.gguf");
    {
        common_params p;
        std::vector<std::string> argv = {"server"};
        std::vector<char *> c_argv;
        for (auto & a : argv) c_argv.push_back(a.data());
        CHECK(common_params_parse((int) argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
        CHECK(p.model.shards == std::vector<std::string>({"/env/A.gguf", "/env/B.gguf"}));
    }

    // Override: an explicit CLI --ple supersedes LLAMA_ARG_SHARD (arg.cpp:853-857).
    {
        common_params p;
        std::vector<std::string> argv = {"server", "--ple", "\"/drive,one/table.gguf\",/drive/two/extra.gguf"};
        std::vector<char *> c_argv;
        for (auto & a : argv) c_argv.push_back(a.data());
        CHECK(common_params_parse((int) argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
        CHECK(p.model.shards == std::vector<std::string>({"/drive,one/table.gguf", "/drive/two/extra.gguf"}));
    }

    // Repeat: a second invocation sees the same env-only result — no state leaks from
    // the override case into the next parse, and the env is untouched after this scope.
    {
        common_params p;
        std::vector<std::string> argv = {"server"};
        std::vector<char *> c_argv;
        for (auto & a : argv) c_argv.push_back(a.data());
        CHECK(common_params_parse((int) argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
        CHECK(p.model.shards == std::vector<std::string>({"/env/A.gguf", "/env/B.gguf"}));
    }
    return true;
}

// Non-ASCII paths work end-to-end. Existing non-ASCII splits resolve
// (fs::u8path-wrapped exists() + ggml_fopen UTF-8 open); a missing non-ASCII numbered
// PLE slot takes the superseded skip path; a missing non-ASCII primary fails
// structurally instead of throwing. On Linux u8path is an identity transform, so the
// same assertions hold unchanged.
static bool check_non_ascii_paths(const fixture_dir & fx) {
    const std::string ple = llama_shard_resolve::PLE_TENSOR;
    const std::vector<std::string> no_backbone;
    const auto auto_mode = llama_shard_resolve::backbone_mode::auto_discover;

    // Existing non-ASCII backbone (UTF-8 a-umlaut/o-umlaut in the file names).
    {
        const std::string s1 = fx.path("uni-\xc3\xa4\xc3\xb6-00001-of-00002.gguf");
        const std::string s2 = fx.path("uni-\xc3\xa4\xc3\xb6-00002-of-00002.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 2, 0, 2);
        write_gguf(s2, {{"blk.0.ffn_up_exps.weight", 16}}, 2, 1, 0);
        auto inv = llama_shard_resolve::resolve(s1, no_backbone, {}, auto_mode);
        CHECK(inv.ok);
        CHECK(inv.n_backbone_files == 2 && inv.n_skipped == 0);
        CHECK(inv.backbone_paths() == std::vector<std::string>({s1, s2}));
    }

    // Missing non-ASCII numbered PLE slot superseded by an external replacement.
    {
        const std::string s1  = fx.path("omitted-\xc3\xa4-00001-of-00003.gguf");
        const std::string s2  = fx.path("omitted-\xc3\xa4-00002-of-00003.gguf");
        const std::string s3  = fx.path("omitted-\xc3\xa4-00003-of-00003.gguf");
        const std::string ext = fx.path("omitted-\xc3\xa4-ple.gguf");
        write_gguf(s1, {{"tok_embd.weight", 8}}, 3, 0, 3);
        // s2 is intentionally never created (the absent numbered PLE slot).
        write_gguf(s3, {{"blk.0.ffn_up_exps.weight", 16}}, 3, 2, 0);
        write_gguf(ext, {{ple, 16}});
        auto inv = llama_shard_resolve::resolve(s1, no_backbone, {ext}, auto_mode);
        CHECK(inv.ok);
        CHECK(inv.n_skipped == 1 && inv.n_backbone_files == 2);
        CHECK(inv.logical_backbone_paths() == std::vector<std::string>({s1, s2, s3}));
        CHECK(inv.backbone_paths() == std::vector<std::string>({s1, s3}));
    }

    // Missing non-ASCII primary fails structurally, never throws.
    {
        const std::string missing = fx.path("missing-\xc3\xa4.gguf");
        auto inv = llama_shard_resolve::resolve(missing, no_backbone, {}, auto_mode);
        CHECK(!inv.ok);
    }
    return true;
}

// Inline --ple=VALUE / --shard=VALUE consistency between the main CLI parser, the
// server's preset conversion path, and warning suppression on repeated flags.
static bool check_inline_shard_cli(const fixture_dir & fx) {
    env_guard g("LLAMA_ARG_SHARD");
    common_set_env("LLAMA_ARG_SHARD", "");

    // The owning string vector must stay alive for the whole parse: c_argv only
    // holds pointers into its elements (same pattern as check_cli_precedence()).
    const auto to_c_argv = [](std::vector<std::string> & args) {
        std::vector<char *> c_argv;
        for (auto & a : args) c_argv.push_back(a.data());
        return c_argv;
    };

    // Inline values keep underscores and embedded '='; separate and inline forms mix.
    {
        common_params p;
        std::vector<std::string> args = {"server", "--ple=/models/my_table=bf16.gguf",
                                         "--shard=/drive/a.gguf,/drive/b.gguf"};
        auto c_argv = to_c_argv(args);
        CHECK(common_params_parse((int) c_argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
        CHECK(p.model.shards == std::vector<std::string>({"/models/my_table=bf16.gguf",
                                                         "/drive/a.gguf", "/drive/b.gguf"}));
    }
    // Empty and flag-like inline values must be rejected like separate-form values.
    {
        common_params p;
        std::vector<std::string> args = {"server", "--ple=--foo"};
        auto c_argv = to_c_argv(args);
        CHECK(!common_params_parse((int) c_argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
    }
    {
        common_params p;
        std::vector<std::string> args = {"server", "--ple="};
        auto c_argv = to_c_argv(args);
        CHECK(!common_params_parse((int) c_argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
    }

    // LOG_WRN goes through common_log_main() (common/log.h), NOT llama_log_set().
    // Redirect common_log to a fixture file, flush before reading, restore on exit.
    struct common_log_file_guard {
        explicit common_log_file_guard(const std::string & path) {
            common_log_set_file(common_log_main(), path.c_str());
        }
        ~common_log_file_guard() {
            common_log_flush(common_log_main());
            common_log_set_file(common_log_main(), nullptr);
        }
    };
    const auto read_log = [](const std::string & path) {
        std::ifstream in(fs::u8path(path));
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    // Repeated --ple/--shard accumulate (deduped) without the misleading DEPRECATED warning.
    {
        const std::string log_path = fx.path("cli-warn.log");
        common_log_file_guard guard(log_path);
        // Positive control proves the capture actually observes common_log warnings.
        common_log_add(common_log_main(), GGML_LOG_LEVEL_WARN, "capture-probe\n");
        common_log_flush(common_log_main());
        CHECK(read_log(log_path).find("capture-probe") != std::string::npos);

        common_params p;
        std::vector<std::string> args = {"server", "--ple", "/drive/a.gguf", "--shard=/drive/b.gguf",
                                         "--ple", "/drive/a.gguf"};
        auto c_argv = to_c_argv(args);
        CHECK(common_params_parse((int) c_argv.size(), c_argv.data(), p, LLAMA_EXAMPLE_SERVER));
        CHECK(p.model.shards == std::vector<std::string>({"/drive/a.gguf", "/drive/b.gguf"}));
        common_log_flush(common_log_main());
        CHECK(read_log(log_path).find("DEPRECATED") == std::string::npos);
    }

    // Router/preset conversion (common_params_to_map via load_from_args) accepts inline
    // shards and accumulates repeated/mixed aliases into one CSV option.
    {
        common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
        std::vector<std::string> args = {"server", "--ple=/models/my_table=bf16.gguf",
                                         "--ple", "/drive/other.gguf",
                                         "--shard=\"/drive/a,b.gguf\""};
        auto c_argv = to_c_argv(args);
        common_preset preset = ctx.load_from_args((int) c_argv.size(), c_argv.data());
        std::string shards;
        CHECK(preset.get_option("LLAMA_ARG_SHARD", shards));
        CHECK(shards == "/models/my_table=bf16.gguf,/drive/other.gguf,\"/drive/a,b.gguf\"");
    }
    return true;
}

int main(void) {
    try {
        const fixture_dir fx;
        if (!check_loader_registration(fx) ||
            !check_public_and_common_entry_points(fx) ||
            !check_validation(fx) ||
            !check_metadata_compat(fx) ||
            !check_cross_width_scalar_equality(fx) ||
            !check_non_ascii_paths(fx) ||
            !check_cli_precedence() ||
            !check_inline_shard_cli(fx)) {
            return 1;
        }
        printf("test-external-shard-resolve: all tests OK\n");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "test-external-shard-resolve: exception: %s\n", e.what());
        return 1;
    }
}
