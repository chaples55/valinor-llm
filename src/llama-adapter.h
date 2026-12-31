#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    // Normalize a single layer direction d into unit vector v = d/|d| and return |d| in *out_norm.
    // Returns false if any element is non-finite. If |d| == 0, writes zeros to dst and sets *out_norm = 0.
    LLAMA_API static bool normalize_direction(const float * src, float * dst, int32_t n_embd, float * out_norm);

    // Build projection graph nodes: cur - scale * (cur . unit_dir) * unit_dir.
    // Returns cur unchanged when scale == 0.0f.
    LLAMA_API static ggml_tensor * build_project(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * unit_dir, float scale);

    int mode() const {
        return mode_;
    }

    // |d| of the loaded direction at layer il (project mode); the tensors hold d/|d|
    float layer_scale(int il) const {
        return (il >= 0 && (size_t) il < norms.size()) ? norms[il] : 1.0f;
    }

    uint32_t get_n_nodes() const {
        if (layer_start < 0 || layer_end < layer_start || tensors.empty()) {
            return 0;
        }
        const int32_t lo = std::max<int32_t>(layer_start, 1);
        const int32_t hi = std::min<int32_t>(layer_end, (int32_t) tensors.size() - 1);
        if (hi < lo) {
            return 0;
        }
        const uint32_t n_layers = (uint32_t) (hi - lo + 1);
        return mode_ == LLAMA_CVEC_MODE_PROJECT ? n_layers * 9u : n_layers;
    }

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end,
            int32_t mode);

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;
    int32_t mode_       = LLAMA_CVEC_MODE_ADD;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
    std::vector<float> norms;           // per layer, |d| after the load-time scale (project mode)
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
