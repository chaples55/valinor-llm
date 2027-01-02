#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace valinor::engine::models {

// ---------------------------------------------------------------------------
// Lightweight Generic Standard Dense Runner (ADR-0008, WP 1B.6)
//   Registers standard decoder-only transformer architectures:
//     - "llama"   (Llama-3.x: Interleaved RoPE, optional tied embed, optional rope_freqs.weight)
//     - "qwen2"   (Qwen2 / Qwen2.5: NeoX RoPE, optional attn_{q,k,v}.bias, non-pow2 n_head_q)
//     - "qwen3"   (Qwen3: NeoX RoPE, optional attn_{q,k}_norm.weight)
//     - "mistral" (Mistral: Interleaved RoPE, optional sliding_window)
//   Reuses the full Valinor Native GPU execution fabric (all 29 QuantTrait<Q> plugins,
//   NormBlock, AttentionBlock, DenseFfnBlock, LmHeadBlock, PagedKvManager, RadixPrefixTree,
//   StepParams static HIP Graphs, decode_batch, LoopConfig/LoopAdapter, KvSnapshot, 1x & Nx TP).
// ---------------------------------------------------------------------------

enum class StandardDenseArch : uint8_t {
    Unknown = 0,
    Llama   = 1,
    Qwen2   = 2,
    Qwen3   = 3,
    Mistral = 4,
};

[[nodiscard]] StandardDenseArch parse_standard_dense_arch(std::string_view architecture) noexcept;
[[nodiscard]] bool is_standard_dense_architecture(std::string_view architecture) noexcept;
[[nodiscard]] std::string_view standard_dense_arch_name(StandardDenseArch arch) noexcept;

// Resolves canonical rotary embedding layout per GGUF architecture:
//   - muse-glimmer: Interleaved on SWA layers, None (NoPE) on global layers
//   - qwen2 / qwen3: NeoX (split-half) on all layers
//   - llama / mistral: Interleaved (adjacent-pair) on all layers
[[nodiscard]] kernels::RopeMode default_rope_mode_for_architecture(
    std::string_view architecture,
    bool is_swa = false) noexcept;

struct StandardDenseMeta {
    StandardDenseArch arch                = StandardDenseArch::Unknown;
    std::string       architecture;
    std::string       model_name;
    uint32_t          n_layers            = 0u;
    uint32_t          hidden_size         = 0u;
    uint32_t          ffn_size            = 0u;
    uint32_t          n_head_q            = 0u;
    uint32_t          n_head_kv           = 0u;
    uint32_t          head_dim            = 0u;
    uint32_t          rope_dim            = 0u;
    uint32_t          vocab_size          = 0u;
    uint32_t          context_length      = 0u;
    uint32_t          sliding_window      = 0u;
    float             rms_eps             = 1e-5f;
    float             rope_freq_base      = 10000.0f;
    kernels::RopeMode rope_mode           = kernels::RopeMode::Interleaved;
    bool              tied_embeddings     = false;
    bool              has_qkv_bias        = false;
    bool              has_qk_norm         = false;
    bool              has_rope_freqs      = false;
};

// Pure Zone 1 metadata/tensor-schema validator for generic standard dense GGUFs.
[[nodiscard]] core::Result<StandardDenseMeta> parse_standard_dense_meta(
    const core::GgufShardedModel& gguf);

class StandardDenseRunner final : public MuseGlimmerRunner {
public:
    StandardDenseRunner() noexcept : MuseGlimmerRunner(DenseArchFlavor::StandardDense) {}
    ~StandardDenseRunner() override = default;

    StandardDenseRunner(const StandardDenseRunner&) = delete;
    StandardDenseRunner& operator=(const StandardDenseRunner&) = delete;

    [[nodiscard]] uint32_t effective_max_prefill_chunk() const noexcept override {
        return MuseGlimmerRunner::effective_max_prefill_chunk();
    }
};

} // namespace valinor::engine::models
