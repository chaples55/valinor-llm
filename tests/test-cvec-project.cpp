// Unit & end-to-end tests for --cvec-mode add|project (Issue #24 / Avalon PR #181).
//
// Covers:
//  1. CLI parsing for --cvec-mode (default add, add, project, invalid rejection) and speculative param hygiene.
//  2. llama_adapter_cvec::normalize_direction (unit, scaled, zero, NaN/Inf rejection, double-precision L2 norm).
//  3. llama_adapter_cvec::build_project executed on CPU ggml backend across 1D, 2D, and 3D (hyper-connection)
//     tensors, scales 0.0 (zero-node bypass) / 0.5 / 1.0 (exact orthogonality) / 2.0 (Householder reflection).
//  4. common_control_vector_load with synthetic scaled & sparse GGUF control vector files.
//  5. Analytical end-to-end llama_decode on synthetic Llama and Muse-Glimmer models verifying exact
//     rmsnorm(h - s * (h . v) * v) logits, additive vs project divergence, zero-scale identity, re-apply
//     without stale-layer leakage, clear-to-baseline, invalid-mode/NaN rejection, and multi-token batches.
//  6. End-to-end llama_decode on synthetic Qwen4Exp (3D hyper-connection residual) for 1-token and multi-token
//     batches verifying the qwen4exp build_cvec hook.

#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "speculative.h"

#include "../src/llama-adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " #cond " -- ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_failed; \
    } \
} while (0)

static double dot_f64(const float * a, const float * b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
    }
    return s;
}

static std::vector<float> rms_norm_ref(const std::vector<float> & x, float eps) {
    double sq = 0.0;
    for (float v : x) {
        sq += (double) v * (double) v;
    }
    const double scale = 1.0 / std::sqrt(sq / (double) x.size() + (double) eps);
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = (float) ((double) x[i] * scale);
    }
    return out;
}

static std::vector<float> project_ref(const std::vector<float> & h, const std::vector<float> & d) {
    const size_t n = h.size();
    double sq = 0.0;
    for (float x : d) {
        sq += (double) x * (double) x;
    }
    const double nrm = std::sqrt(sq);
    if (nrm == 0.0) {
        return h;
    }
    double dp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dp += (double) h[i] * ((double) d[i] / nrm);
    }
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const double v = (double) d[i] / nrm;
        out[i] = (float) ((double) h[i] - nrm * dp * v);
    }
    return out;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// 1. CLI parsing & speculative param hygiene
// -----------------------------------------------------------------------------
static void test_cli_parsing() {
    std::printf("[1/6] Testing --cvec-mode CLI parsing...\n");

    // Default is ADD
    {
        common_params params;
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_ADD, "default mode must be ADD");
    }

    // Explicit add
    {
        common_params params;
        char arg0[] = "test";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--cvec-mode";
        char arg4[] = "add";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4 };
        const bool ok = common_params_parse(5, argv, params, LLAMA_EXAMPLE_COMMON);
        CHECK(ok, "--cvec-mode add failed to parse");
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_ADD, "expected ADD, got %d", params.control_vector_mode);
    }

    // Explicit project + speculative conversion clears control_vectors
    {
        common_params params;
        char arg0[] = "test";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--cvec-mode";
        char arg4[] = "project";
        char arg5[] = "--control-vector";
        char arg6[] = "dummy_cvec.gguf";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5, arg6 };
        const bool ok = common_params_parse(7, argv, params, LLAMA_EXAMPLE_COMMON);
        CHECK(ok, "--cvec-mode project failed to parse");
        CHECK(params.control_vector_mode == LLAMA_CVEC_MODE_PROJECT, "expected PROJECT, got %d", params.control_vector_mode);
        CHECK(params.control_vectors.size() == 1, "expected 1 control vector");

        common_params spec_params = common_base_params_to_speculative(params);
        CHECK(spec_params.control_vectors.empty(), "speculative draft params must not inherit target control_vectors");
    }

    // Invalid value rejected
    {
        common_params params;
        char arg0[] = "test";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--cvec-mode";
        char arg4[] = "orthogonal";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4 };
        const bool ok = common_params_parse(5, argv, params, LLAMA_EXAMPLE_COMMON);
        CHECK(!ok, "invalid --cvec-mode value should fail parsing");
    }
}

// -----------------------------------------------------------------------------
// 2. normalize_direction unit tests
// -----------------------------------------------------------------------------
static void test_normalize_direction() {
    std::printf("[2/6] Testing llama_adapter_cvec::normalize_direction...\n");

    // Arbitrary vector -> unit norm and exact |d|
    {
        const std::vector<float> src = { 3.0f, -4.0f, 0.0f, 12.0f }; // |d| = 13
        std::vector<float> dst(src.size(), -1.0f);
        float nrm = -1.0f;
        CHECK(llama_adapter_cvec::normalize_direction(src.data(), dst.data(), (int32_t) src.size(), &nrm),
              "normalize_direction failed on valid vector");
        CHECK(std::fabs(nrm - 13.0f) < 1e-6f, "expected norm 13, got %.7g", nrm);
        const double u_norm = std::sqrt(dot_f64(dst.data(), dst.data(), dst.size()));
        CHECK(std::fabs(u_norm - 1.0) < 1e-6, "expected unit norm 1, got %.9g", u_norm);
        CHECK(std::fabs(dst[0] - 3.0f / 13.0f) < 1e-6f && std::fabs(dst[1] + 4.0f / 13.0f) < 1e-6f,
              "normalized components mismatch");
    }

    // Zero vector -> norm 0, zeroed output
    {
        const std::vector<float> src(16, 0.0f);
        std::vector<float> dst(16, 99.0f);
        float nrm = -1.0f;
        CHECK(llama_adapter_cvec::normalize_direction(src.data(), dst.data(), (int32_t) src.size(), &nrm),
              "normalize_direction failed on zero vector");
        CHECK(nrm == 0.0f, "expected 0 norm, got %.7g", nrm);
        for (float v : dst) {
            CHECK(v == 0.0f, "expected zeroed dst on zero vector");
        }
    }

    // Non-finite inputs rejected
    {
        std::vector<float> src_nan = { 1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f };
        std::vector<float> src_inf = { 1.0f, std::numeric_limits<float>::infinity(), 2.0f };
        std::vector<float> dst(3, 0.0f);
        float nrm = 0.0f;
        CHECK(!llama_adapter_cvec::normalize_direction(src_nan.data(), dst.data(), 3, &nrm), "NaN should be rejected");
        CHECK(!llama_adapter_cvec::normalize_direction(src_inf.data(), dst.data(), 3, &nrm), "Inf should be rejected");
    }
}

// -----------------------------------------------------------------------------
// 3. Direct ggml graph execution of build_project (1D, 2D, 3D, scales 0/0.5/1/2)
// -----------------------------------------------------------------------------
static void run_build_project_case(int64_t n_embd, int64_t ne1, int64_t ne2, int ndims, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    const size_t n_rows = (size_t) (ne1 * ne2);
    std::vector<float> h_data((size_t) n_embd * n_rows);
    for (float & x : h_data) {
        x = dist(rng);
    }

    std::vector<float> d_raw((size_t) n_embd);
    for (float & x : d_raw) {
        x = dist(rng);
    }
    std::vector<float> v_unit((size_t) n_embd);
    float raw_nrm = 0.0f;
    CHECK(llama_adapter_cvec::normalize_direction(d_raw.data(), v_unit.data(), (int32_t) n_embd, &raw_nrm),
          "normalize_direction failed");

    // Effective scaled direction d = scale * v_unit
    std::vector<float> d_scaled((size_t) n_embd);
    for (size_t i = 0; i < (size_t) n_embd; ++i) {
        d_scaled[i] = v_unit[i] * scale;
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu != nullptr);

    ggml_init_params ip = {
        /*.mem_size   =*/ 2u * 1024u * 1024u,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(ip));
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * cur = nullptr;
    if (ndims == 1) {
        cur = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
    } else if (ndims == 2) {
        cur = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, ne1);
    } else {
        cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, ne1, ne2);
    }
    ggml_tensor * dir = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);

    ggml_tensor * out = llama_adapter_cvec::build_project(ctx.get(), cur, dir, scale);

    if (scale == 0.0f) {
        CHECK(out == cur, "scale==0 must short-circuit and return cur directly without adding graph nodes");
        ggml_backend_free(cpu);
        return;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx.get(), cpu);
    GGML_ASSERT(buf != nullptr);

    ggml_backend_tensor_set(cur, h_data.data(), 0, h_data.size() * sizeof(float));
    ggml_backend_tensor_set(dir, v_unit.data(), 0, v_unit.size() * sizeof(float));

    const ggml_status st = ggml_backend_graph_compute(cpu, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed for shape [%lld,%lld,%lld] s=%.2f",
          (long long) n_embd, (long long) ne1, (long long) ne2, scale);

    std::vector<float> got(h_data.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    CHECK(out->ne[0] == cur->ne[0] && out->ne[1] == cur->ne[1] && out->ne[2] == cur->ne[2] && out->ne[3] == cur->ne[3],
          "output shape mismatch");

    float worst_err = 0.0f;
    double worst_ortho = 0.0;
    for (size_t r = 0; r < n_rows; ++r) {
        std::vector<float> row_in(h_data.begin() + r * n_embd, h_data.begin() + (r + 1) * n_embd);
        std::vector<float> row_got(got.begin() + r * n_embd, got.begin() + (r + 1) * n_embd);
        std::vector<float> row_exp = project_ref(row_in, d_scaled);

        worst_err = std::max(worst_err, max_abs_diff(row_got, row_exp));

        if (std::fabs(scale - 1.0f) < 1e-6f) {
            worst_ortho = std::max(worst_ortho, std::fabs(dot_f64(row_got.data(), v_unit.data(), (size_t) n_embd)));
        } else if (std::fabs(scale - 2.0f) < 1e-6f) {
            // Householder reflection: dot(out, v) == -dot(in, v) and |out| == |in|
            const double d_in  = dot_f64(row_in.data(), v_unit.data(), (size_t) n_embd);
            const double d_out = dot_f64(row_got.data(), v_unit.data(), (size_t) n_embd);
            CHECK(std::fabs(d_out + d_in) < 1e-4, "Householder dot flip failed: in=%.6f out=%.6f", d_in, d_out);
            const double n_in  = std::sqrt(dot_f64(row_in.data(), row_in.data(), (size_t) n_embd));
            const double n_out = std::sqrt(dot_f64(row_got.data(), row_got.data(), (size_t) n_embd));
            CHECK(std::fabs(n_out - n_in) < 1e-4, "Householder norm preservation failed: in=%.6f out=%.6f", n_in, n_out);
        }
    }

    CHECK(worst_err < 1e-4f, "shape [%lld,%lld,%lld] nd=%d s=%.2f max_abs_err=%.3e",
          (long long) n_embd, (long long) ne1, (long long) ne2, ndims, scale, worst_err);
    if (std::fabs(scale - 1.0f) < 1e-6f) {
        CHECK(worst_ortho < 1e-4, "shape [%lld,%lld,%lld] orthogonality |out.v|=%.3e",
              (long long) n_embd, (long long) ne1, (long long) ne2, worst_ortho);
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
}

static void test_build_project_shapes() {
    std::printf("[3/6] Testing build_project graph execution across 1D/2D/3D shapes and scales...\n");

    // 1D [n_embd]
    run_build_project_case(64, 1, 1, 1, 0.0f, 101);
    run_build_project_case(64, 1, 1, 1, 1.0f, 102);
    run_build_project_case(64, 1, 1, 1, 0.5f, 103);

    // 2D [n_embd, n_tokens] (Muse-Glimmer / Nemotron-H / standard transformers)
    run_build_project_case(128, 1,  1, 2, 1.0f, 201); // single-token decode
    run_build_project_case(128, 7,  1, 2, 0.7f, 202); // DFlash verify batch
    run_build_project_case(256, 32, 1, 2, 1.0f, 203); // prefill batch
    run_build_project_case(128, 8,  1, 2, 2.0f, 204); // Householder reflection

    // 3D [n_embd, hc, n_tokens] (Qwen4Exp / Hy4.1-flash hyper-connection streams)
    run_build_project_case(128, 4, 1,  3, 1.0f, 301); // 1-token decode (ggml_n_dims == 2 collapsed)
    run_build_project_case(128, 4, 1,  3, 0.5f, 302); // 1-token decode scaled
    run_build_project_case(128, 4, 5,  3, 1.0f, 303); // multi-token true rank-3
    run_build_project_case(128, 4, 16, 3, 0.35f, 304); // prefill true rank-3 scaled
    run_build_project_case(128, 4, 4,  3, 2.0f, 305); // rank-3 Householder reflection
    run_build_project_case(128, 4, 4,  3, 0.0f, 306); // rank-3 zero-scale short-circuit
}

// -----------------------------------------------------------------------------
// 4. common_control_vector_load with synthetic GGUF file
// -----------------------------------------------------------------------------
static void write_cvec_gguf(const std::string & path, int32_t n_embd, const std::vector<std::pair<int, std::vector<float>>> & dirs) {
    gguf_context * g = gguf_init_empty();
    GGML_ASSERT(g != nullptr);

    ggml_init_params ip = {
        /*.mem_size   =*/ (dirs.size() + 2) * (ggml_tensor_overhead() + (size_t) n_embd * sizeof(float) + 256),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx(ggml_init(ip));
    GGML_ASSERT(ctx != nullptr);

    for (const auto & kv : dirs) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        std::string name = "direction." + std::to_string(kv.first);
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, kv.second.data(), (size_t) n_embd * sizeof(float));
        gguf_add_tensor(g, t);
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    GGML_ASSERT(ok);
    gguf_free(g);
}

static void test_cvec_gguf_load() {
    std::printf("[4/6] Testing common_control_vector_load with sparse/scaled GGUF...\n");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string path = (tmp_dir / "valinor_test_cvec_project.gguf").string();

    const int32_t n_embd = 32;
    std::vector<float> v2(n_embd, 0.0f);
    v2[0] = 0.6f;
    v2[1] = 0.8f; // unit norm

    // Only layer 2 present (layer 1 and layer 3 omitted -> sparse)
    write_cvec_gguf(path, n_embd, { { 2, v2 } });

    const auto loaded = common_control_vector_load({ { 0.75f, path } }, /*n_layer=*/ 4);
    std::filesystem::remove(path);

    CHECK(loaded.n_embd == n_embd, "expected n_embd=%d, got %d", n_embd, loaded.n_embd);
    CHECK(loaded.data.size() == (size_t) (2 * n_embd), "expected data size %d, got %zu", 2 * n_embd, loaded.data.size());

    // Layer 1 slot (offset 0) should be all zeros
    float nrm1 = -1.0f;
    std::vector<float> u1(n_embd);
    CHECK(llama_adapter_cvec::normalize_direction(loaded.data.data(), u1.data(), n_embd, &nrm1), "norm layer 1");
    CHECK(nrm1 == 0.0f, "sparse layer 1 must have norm 0, got %.6g", nrm1);

    // Layer 2 slot (offset n_embd) should have norm 0.75 and unit direction (0.6, 0.8, 0...)
    float nrm2 = -1.0f;
    std::vector<float> u2(n_embd);
    CHECK(llama_adapter_cvec::normalize_direction(loaded.data.data() + n_embd, u2.data(), n_embd, &nrm2), "norm layer 2");
    CHECK(std::fabs(nrm2 - 0.75f) < 1e-6f, "expected layer 2 norm 0.75, got %.6g", nrm2);
    CHECK(std::fabs(u2[0] - 0.6f) < 1e-6f && std::fabs(u2[1] - 0.8f) < 1e-6f, "unit direction mismatch");
}

// -----------------------------------------------------------------------------
// 5. Analytical end-to-end llama_decode on synthetic Llama & Muse-Glimmer models
// -----------------------------------------------------------------------------
struct synth_analytic_cfg {
    int32_t n_embd;
    int32_t n_vocab;
    std::vector<float> tok_embd; // [n_vocab * n_embd] row-major
};

static void fill_analytic_tensor(ggml_tensor * t, void * userdata) {
    const auto * cfg = static_cast<const synth_analytic_cfg *>(userdata);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> buf(n, 0.0f);

    const std::string name(t->name);
    if (name == "token_embd.weight") {
        GGML_ASSERT(n == cfg->tok_embd.size());
        buf = cfg->tok_embd;
    } else if (name == "output.weight") {
        // Identity [n_embd, n_vocab] (n_embd == n_vocab) so logits == rms_norm(final_residual)
        GGML_ASSERT(t->ne[0] == cfg->n_embd && t->ne[1] == cfg->n_vocab && cfg->n_embd == cfg->n_vocab);
        for (int32_t i = 0; i < cfg->n_embd; ++i) {
            buf[(size_t) i * (size_t) cfg->n_embd + (size_t) i] = 1.0f;
        }
    } else if (name == "output_norm.weight" ||
               name.find("attn_norm.weight") != std::string::npos ||
               name.find("ffn_norm.weight") != std::string::npos ||
               name.find("attn_post_norm.weight") != std::string::npos ||
               name.find("ffn_post_norm.weight") != std::string::npos ||
               name.find("attn_q_norm.weight") != std::string::npos ||
               name.find("attn_k_norm.weight") != std::string::npos ||
               name.find("rope_freqs") != std::string::npos ||
               name.find("rope_factors") != std::string::npos) {
        std::fill(buf.begin(), buf.end(), 1.0f);
    }
    // All projection weights stay 0.0f so residual passes cleanly through layers 0..n_layer-1!

    ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
}

static gguf_context_ptr make_analytic_gguf(const char * arch, int32_t n_embd, int32_t n_layer) {
    gguf_context_ptr g(gguf_init_empty());
    auto key = [&](const char * suffix) { return std::string(arch) + "." + suffix; };

    gguf_set_val_str(g.get(), "general.architecture", arch);
    gguf_set_val_u32(g.get(), key("vocab_size").c_str(), (uint32_t) n_embd);
    gguf_set_val_u32(g.get(), key("context_length").c_str(), 64u);
    gguf_set_val_u32(g.get(), key("embedding_length").c_str(), (uint32_t) n_embd);
    gguf_set_val_u32(g.get(), key("block_count").c_str(), (uint32_t) n_layer);
    gguf_set_val_u32(g.get(), key("feed_forward_length").c_str(), (uint32_t) (n_embd * 2));
    gguf_set_val_u32(g.get(), key("attention.head_count").c_str(), 2u);
    gguf_set_val_u32(g.get(), key("attention.head_count_kv").c_str(), 2u);
    gguf_set_val_f32(g.get(), key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);

    if (std::strcmp(arch, "muse-glimmer") == 0) {
        gguf_set_val_u32(g.get(), key("attention.sliding_window").c_str(), 32u);
        gguf_set_val_f32(g.get(), key("logit_scale").c_str(), 1.0f);
        gguf_set_val_f32(g.get(), key("final_logit_softcapping").c_str(), 0.0f);
    }

    std::vector<std::string> toks((size_t) n_embd);
    std::vector<const char *> tok_ptrs((size_t) n_embd);
    std::vector<float> scores((size_t) n_embd, 0.0f);
    for (int32_t i = 0; i < n_embd; ++i) {
        toks[i] = "tok_" + std::to_string(i);
        tok_ptrs[i] = toks[i].c_str();
    }
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "test");
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), (size_t) n_embd);
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), (size_t) n_embd);

    return g;
}

static std::vector<std::vector<float>> decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int32_t n_vocab) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, batch);
    CHECK(rc == 0, "llama_decode failed with rc=%d", rc);
    llama_batch_free(batch);

    std::vector<std::vector<float>> out(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        const float * logits = llama_get_logits_ith(ctx, (int32_t) i);
        GGML_ASSERT(logits != nullptr);
        out[i].assign(logits, logits + n_vocab);
    }
    return out;
}

static void test_analytic_model(const char * arch, bool has_embd_norm) {
    const int32_t n_embd  = 32;
    const int32_t n_layer = 4;

    synth_analytic_cfg cfg;
    cfg.n_embd  = n_embd;
    cfg.n_vocab = n_embd;
    cfg.tok_embd.resize((size_t) n_embd * (size_t) n_embd);
    std::mt19937 rng(arch[0] == 'm' ? 777u : 555u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (float & x : cfg.tok_embd) {
        x = dist(rng);
    }

    gguf_context_ptr gguf = make_analytic_gguf(arch, n_embd, n_layer);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev != nullptr);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.devices      = devs;

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), fill_analytic_tensor, &cfg, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 64;
    cp.n_batch         = 16;
    cp.n_ubatch        = 16;
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);

    auto init_h = [&](llama_token tok) -> std::vector<float> {
        std::vector<float> h(cfg.tok_embd.begin() + (size_t) tok * n_embd,
                             cfg.tok_embd.begin() + (size_t) (tok + 1) * n_embd);
        if (has_embd_norm) {
            h = rms_norm_ref(h, 1e-5f);
        }
        return h;
    };

    const std::vector<llama_token> single_tok = { 3 };
    const std::vector<llama_token> multi_toks = { 1, 5, 9, 14 };

    // Baseline (no cvec)
    const auto base_1 = decode_tokens(ctx.get(), single_tok, n_embd);
    const auto base_4 = decode_tokens(ctx.get(), multi_toks, n_embd);
    CHECK(max_abs_diff(base_1[0], rms_norm_ref(init_h(3), 1e-5f)) < 1e-4f, "%s baseline mismatch", arch);

    // Build two distinct unit directions for layers 1 and 2
    std::vector<float> v1(n_embd), v2(n_embd);
    for (int i = 0; i < n_embd; ++i) {
        v1[i] = dist(rng);
        v2[i] = dist(rng);
    }
    float dummy_nrm = 0.0f;
    llama_adapter_cvec::normalize_direction(v1.data(), v1.data(), n_embd, &dummy_nrm);
    llama_adapter_cvec::normalize_direction(v2.data(), v2.data(), n_embd, &dummy_nrm);

    // Prepare 3-layer cvec buffer (layers 1, 2, 3): layer 1 = 1.0 * v1, layer 2 = 0.5 * v2, layer 3 = 0
    std::vector<float> cvec_buf((size_t) (n_layer - 1) * n_embd, 0.0f);
    for (int i = 0; i < n_embd; ++i) {
        cvec_buf[0 * n_embd + i] = 1.0f * v1[i];
        cvec_buf[1 * n_embd + i] = 0.5f * v2[i];
    }

    // (a) PROJECT mode: exact analytical verification on 1-token and 4-token batches
    CHECK(llama_set_adapter_cvec(ctx.get(), cvec_buf.data(), cvec_buf.size(), n_embd, 1, 3, LLAMA_CVEC_MODE_PROJECT) == 0,
          "%s set_adapter_cvec PROJECT failed", arch);

    auto expect_proj = [&](llama_token tok) {
        std::vector<float> h = init_h(tok);
        std::vector<float> d1(v1.begin(), v1.end());
        std::vector<float> d2(n_embd);
        for (int i = 0; i < n_embd; ++i) d2[i] = 0.5f * v2[i];
        h = project_ref(h, d1);
        h = project_ref(h, d2);
        return rms_norm_ref(h, 1e-5f);
    };

    const auto proj_1 = decode_tokens(ctx.get(), single_tok, n_embd);
    CHECK(max_abs_diff(proj_1[0], expect_proj(3)) < 1e-4f, "%s PROJECT 1-token analytical mismatch: %.3e",
          arch, max_abs_diff(proj_1[0], expect_proj(3)));

    const auto proj_4 = decode_tokens(ctx.get(), multi_toks, n_embd);
    for (size_t t = 0; t < multi_toks.size(); ++t) {
        const float err = max_abs_diff(proj_4[t], expect_proj(multi_toks[t]));
        CHECK(err < 1e-4f, "%s PROJECT multi-token[%zu] mismatch: %.3e", arch, t, err);
    }

    // (b) ADD mode: exact analytical verification, must differ from PROJECT
    CHECK(llama_set_adapter_cvec(ctx.get(), cvec_buf.data(), cvec_buf.size(), n_embd, 1, 3, LLAMA_CVEC_MODE_ADD) == 0,
          "%s set_adapter_cvec ADD failed", arch);
    auto expect_add = [&](llama_token tok) {
        std::vector<float> h = init_h(tok);
        for (int i = 0; i < n_embd; ++i) {
            h[i] += 1.0f * v1[i] + 0.5f * v2[i];
        }
        return rms_norm_ref(h, 1e-5f);
    };
    const auto add_1 = decode_tokens(ctx.get(), single_tok, n_embd);
    CHECK(max_abs_diff(add_1[0], expect_add(3)) < 1e-4f, "%s ADD 1-token mismatch", arch);
    CHECK(max_abs_diff(add_1[0], proj_1[0]) > 1e-2f, "%s ADD and PROJECT must produce distinct outputs", arch);

    // (c) Re-apply with shorter vector covering ONLY layer 1 (layer 2 omitted): layer 2 must NOT retain stale data!
    std::vector<float> short_buf(v1.begin(), v1.end()); // length == 1 * n_embd (only layer 1)
    CHECK(llama_set_adapter_cvec(ctx.get(), short_buf.data(), short_buf.size(), n_embd, 1, 3, LLAMA_CVEC_MODE_PROJECT) == 0,
          "%s re-apply shorter PROJECT failed", arch);
    const auto proj_l1_only = decode_tokens(ctx.get(), single_tok, n_embd);
    const auto exp_l1 = rms_norm_ref(project_ref(init_h(3), v1), 1e-5f);
    CHECK(max_abs_diff(proj_l1_only[0], exp_l1) < 1e-4f, "%s re-apply shorter PROJECT retained stale layer 2 data", arch);
    // Orthogonality check: after single unit projection on layer 1, rmsnorm(h1) . v1 == 0!
    const double ortho_l1 = std::fabs(dot_f64(proj_l1_only[0].data(), v1.data(), n_embd));
    CHECK(ortho_l1 < 1e-4, "%s layer-1 unit projection orthogonality failed: |logits.v1|=%.3e", arch, ortho_l1);

    // (d) Zero-norm vector in PROJECT mode matches baseline identically
    std::vector<float> zero_buf((size_t) (n_layer - 1) * n_embd, 0.0f);
    CHECK(llama_set_adapter_cvec(ctx.get(), zero_buf.data(), zero_buf.size(), n_embd, 1, 3, LLAMA_CVEC_MODE_PROJECT) == 0,
          "%s zero PROJECT failed", arch);
    const auto proj_zero = decode_tokens(ctx.get(), single_tok, n_embd);
    CHECK(max_abs_diff(proj_zero[0], base_1[0]) < 1e-6f, "%s zero-scale PROJECT must match baseline", arch);

    // (e) Clear control vector (data == nullptr) restores exact baseline
    CHECK(llama_set_adapter_cvec(ctx.get(), nullptr, 0, 0, -1, -1, LLAMA_CVEC_MODE_ADD) == 0,
          "%s clear cvec failed", arch);
    const auto cleared_4 = decode_tokens(ctx.get(), multi_toks, n_embd);
    for (size_t t = 0; t < multi_toks.size(); ++t) {
        CHECK(max_abs_diff(cleared_4[t], base_4[t]) < 1e-6f, "%s cleared logits must match baseline", arch);
    }

    // (f) Invalid mode and NaN vector rejected
    CHECK(llama_set_adapter_cvec(ctx.get(), cvec_buf.data(), cvec_buf.size(), n_embd, 1, 3, 99) != 0,
          "%s invalid cvec mode must fail", arch);
    std::vector<float> nan_buf = cvec_buf;
    nan_buf[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(llama_set_adapter_cvec(ctx.get(), nan_buf.data(), nan_buf.size(), n_embd, 1, 3, LLAMA_CVEC_MODE_PROJECT) != 0,
          "%s NaN cvec vector must fail", arch);
}

static void test_analytic_models() {
    std::printf("[5/6] Testing analytical end-to-end llama_decode on Llama and Muse-Glimmer...\n");
    test_analytic_model("llama",        /*has_embd_norm=*/ false);
    test_analytic_model("muse-glimmer", /*has_embd_norm=*/ true);
}

// -----------------------------------------------------------------------------
// 6. End-to-end Qwen4Exp (3D hyper-connection [n_embd, hc, n_tokens]) test
// -----------------------------------------------------------------------------
static void fill_qwen4_tensor(ggml_tensor * t, void * userdata) {
    uint32_t seed = *static_cast<uint32_t *>(userdata);
    for (const char * p = t->name; *p; ++p) {
        seed = seed * 131u + (uint8_t) *p;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);

    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> f32(n);
    const std::string name(t->name);
    if (name.find("norm") != std::string::npos || name.find("ssm_a") != std::string::npos) {
        for (float & x : f32) x = 1.0f + dist(rng) * 0.1f;
    } else if (name.find("scale") != std::string::npos) {
        for (float & x : f32) x = 0.25f;
    } else {
        for (float & x : f32) x = dist(rng);
    }

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f32.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(n);
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), (int64_t) n);
        ggml_backend_tensor_set(t, f16.data(), 0, n * sizeof(ggml_fp16_t));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> bf16(n);
        ggml_fp32_to_bf16_row_ref(f32.data(), bf16.data(), (int64_t) n);
        ggml_backend_tensor_set(t, bf16.data(), 0, n * sizeof(ggml_bf16_t));
    } else {
        GGML_ABORT("unexpected tensor type in synthetic qwen4exp test");
    }
}

static void test_qwen4exp_hc_cvec() {
    std::printf("[6/6] Testing end-to-end Qwen4Exp (3D hyper-connection) cvec hook...\n");

    const uint32_t n_ctx     = 128;
    const uint32_t n_vocab   = 64;
    const uint32_t n_embd    = 128;
    const uint32_t n_head    = 2;
    const uint32_t n_head_kv = 2;
    const uint32_t n_ff      = 192;
    const uint32_t n_layer   = 2;
    const uint32_t n_embd_head = n_embd / n_head;

    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
    gguf_set_val_u32(g.get(), "qwen4exp.vocab_size", n_vocab);
    gguf_set_val_u32(g.get(), "qwen4exp.context_length", n_ctx);
    gguf_set_val_u32(g.get(), "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(g.get(), "qwen4exp.block_count", n_layer);
    gguf_set_val_u32(g.get(), "qwen4exp.leading_dense_block_count", 1u);
    gguf_set_val_u32(g.get(), "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(g.get(), "qwen4exp.full_attention_interval", 2u);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(g.get(), "qwen4exp.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g.get(), "qwen4exp.hyper_connection.count", 4u);
    gguf_set_val_u32(g.get(), "qwen4exp.hyper_connection.sinkhorn_iterations", 2u);
    gguf_set_val_f32(g.get(), "qwen4exp.hyper_connection.epsilon", 1e-6f);
    gguf_set_val_u32(g.get(), "qwen4exp.hyper_connection.low_rank", 8u);

    std::vector<uint32_t> compress(n_layer, 4u);
    gguf_set_arr_data(g.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, compress.data(), compress.size());

    const uint32_t ple_ngram_size = 3, ple_heads_per_ngram = 2;
    const uint32_t ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
    const uint32_t ple_head_dim = n_embd / ple_n_heads;
    std::vector<uint32_t> ple_layers = { 0u };
    std::vector<uint64_t> ple_mult   = { 1u, 3u, 5u };
    std::vector<uint64_t> ple_off(ple_n_heads), ple_vs(ple_n_heads, n_vocab);
    for (uint32_t h = 0; h < ple_n_heads; ++h) ple_off[h] = (uint64_t) h * n_vocab;

    gguf_set_arr_data(g.get(), "qwen4exp.ple.layers", GGUF_TYPE_UINT32, ple_layers.data(), ple_layers.size());
    gguf_set_val_u32(g.get(), "qwen4exp.ple.ngram_size", ple_ngram_size);
    gguf_set_val_u32(g.get(), "qwen4exp.ple.heads_per_ngram", ple_heads_per_ngram);
    gguf_set_val_u32(g.get(), "qwen4exp.ple.conv_kernel", 4u);
    gguf_set_val_u32(g.get(), "qwen4exp.ple.eos_token_id", 0u);
    gguf_set_val_u32(g.get(), "qwen4exp.embedding_length_per_layer_input", ple_head_dim);
    gguf_set_arr_data(g.get(), "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_mult.data(), ple_mult.size());
    gguf_set_arr_data(g.get(), "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, ple_off.data(), ple_off.size());
    gguf_set_arr_data(g.get(), "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, ple_vs.data(), ple_vs.size());

    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.head_count", 8u);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.key_length", n_embd_head);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.top_k", 4u);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.block_size", 4u);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.kpool", 4u);
    gguf_set_val_bool(g.get(), "qwen4exp.attention.indexer.kpool_select_tail", true);
    gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.local_blocks", 1u);
    std::vector<uint32_t> rope_sec = { n_embd_head / 4, n_embd_head / 4, n_embd_head / 4, n_embd_head / 4 };
    gguf_set_arr_data(g.get(), "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rope_sec.data(), rope_sec.size());

    gguf_set_val_u32(g.get(), "qwen4exp.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(g.get(), "qwen4exp.expert_shared_feed_forward_length", n_ff / 2);
    gguf_set_val_u32(g.get(), "qwen4exp.expert_count", 2u);
    gguf_set_val_u32(g.get(), "qwen4exp.expert_used_count", 2u);
    gguf_set_val_u32(g.get(), "qwen4exp.expert_shared_count", 1u);
    gguf_set_val_u32(g.get(), "qwen4exp.expert_gating_func", 2u);
    gguf_set_val_u32(g.get(), "qwen4exp.ssm.inner_size", n_head * 64u);
    gguf_set_val_u32(g.get(), "qwen4exp.ssm.conv_kernel", 4u);
    gguf_set_val_u32(g.get(), "qwen4exp.ssm.state_size", 64u);
    gguf_set_val_u32(g.get(), "qwen4exp.ssm.time_step_rank", n_head);
    gguf_set_val_u32(g.get(), "qwen4exp.ssm.group_count", 2u);

    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "tok_" + std::to_string(i);
        tok_ptrs[i] = toks[i].c_str();
    }
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "test");
    gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.devices      = devs;

    uint32_t seed = 9001u;
    llama_model_ptr model(llama_model_init_from_user(g.get(), fill_qwen4_tensor, &seed, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 32;
    cp.n_ubatch        = 32;
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);

    const std::vector<llama_token> tok1 = { 7 };
    const std::vector<llama_token> tok4 = { 2, 5, 11, 19 };

    const auto base1 = decode_tokens(ctx.get(), tok1, (int32_t) n_vocab);
    const auto base4 = decode_tokens(ctx.get(), tok4, (int32_t) n_vocab);
    CHECK(all_finite(base1[0]) && all_finite(base4[3]), "qwen4exp baseline logits non-finite");

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> dir(n_embd);
    for (float & x : dir) x = dist(rng);
    float nrm = 0.0f;
    llama_adapter_cvec::normalize_direction(dir.data(), dir.data(), (int32_t) n_embd, &nrm);

    // Zero vector in PROJECT mode matches baseline identically
    std::vector<float> zdir(n_embd, 0.0f);
    CHECK(llama_set_adapter_cvec(ctx.get(), zdir.data(), zdir.size(), (int32_t) n_embd, 1, 1, LLAMA_CVEC_MODE_PROJECT) == 0,
          "qwen4exp zero PROJECT failed");
    const auto z1 = decode_tokens(ctx.get(), tok1, (int32_t) n_vocab);
    const auto z4 = decode_tokens(ctx.get(), tok4, (int32_t) n_vocab);
    CHECK(max_abs_diff(z1[0], base1[0]) < 1e-5f, "qwen4exp zero PROJECT 1-tok drifted from baseline");
    CHECK(max_abs_diff(z4[3], base4[3]) < 1e-5f, "qwen4exp zero PROJECT 4-tok drifted from baseline");

    // PROJECT mode on layer 1 (both 1-token collapsed 2D and 4-token true 3D [n_embd, 4, 4])
    CHECK(llama_set_adapter_cvec(ctx.get(), dir.data(), dir.size(), (int32_t) n_embd, 1, 1, LLAMA_CVEC_MODE_PROJECT) == 0,
          "qwen4exp PROJECT failed");
    const auto p1 = decode_tokens(ctx.get(), tok1, (int32_t) n_vocab);
    const auto p4 = decode_tokens(ctx.get(), tok4, (int32_t) n_vocab);
    CHECK(all_finite(p1[0]) && all_finite(p4[3]), "qwen4exp PROJECT logits non-finite");
    CHECK(max_abs_diff(p1[0], base1[0]) > 1e-4f, "qwen4exp PROJECT 1-tok had no effect on logits");
    CHECK(max_abs_diff(p4[3], base4[3]) > 1e-4f, "qwen4exp PROJECT 4-tok had no effect on logits");

    // ADD mode produces distinct logits from PROJECT
    CHECK(llama_set_adapter_cvec(ctx.get(), dir.data(), dir.size(), (int32_t) n_embd, 1, 1, LLAMA_CVEC_MODE_ADD) == 0,
          "qwen4exp ADD failed");
    const auto a1 = decode_tokens(ctx.get(), tok1, (int32_t) n_vocab);
    CHECK(all_finite(a1[0]), "qwen4exp ADD logits non-finite");
    CHECK(max_abs_diff(a1[0], p1[0]) > 1e-4f, "qwen4exp ADD and PROJECT should differ");

    // Clear restores baseline
    CHECK(llama_set_adapter_cvec(ctx.get(), nullptr, 0, 0, -1, -1, LLAMA_CVEC_MODE_ADD) == 0,
          "qwen4exp clear cvec failed");
    const auto c4 = decode_tokens(ctx.get(), tok4, (int32_t) n_vocab);
    CHECK(max_abs_diff(c4[3], base4[3]) < 1e-5f, "qwen4exp clear did not restore baseline");
}

} // namespace

int main() {
    llama_backend_init();

    test_cli_parsing();
    test_normalize_direction();
    test_build_project_shapes();
    test_cvec_gguf_load();
    test_analytic_models();
    test_qwen4exp_hc_cvec();

    llama_backend_free();

    if (g_failed > 0) {
        std::fprintf(stderr, "test-cvec-project: %d FAILED\n", g_failed);
        return 1;
    }

    std::printf("test-cvec-project: ALL PASSED\n");
    return 0;
}
