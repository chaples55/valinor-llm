#pragma once

#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace valinor::engine::spec {

// ---------------------------------------------------------------------------
// Always-On Zero-VRAM Suffix / N-Gram Drafter (ADR-0009, Zone 1 Pure C++20)
//
// Maintains a pre-allocated rolling LZ77-style hash-chain index over recent
// prompt + generated tokens with ZERO GPU VRAM and ZERO hot-loop heap churn.
// Delivers free 1.3-2.5x speedups on code, edits, JSON, and repetitive text
// even without a neural -md draft GGUF, and composes seamlessly with DFlash2.
// ---------------------------------------------------------------------------
struct SuffixDrafterConfig {
    uint32_t min_match_len     = 3u;     // Minimum suffix match length to emit drafts (1..16)
    uint32_t max_match_len     = 32u;    // Maximum backward match length compared per candidate
    uint32_t max_draft_len     = 15u;    // Max continuation tokens drafted (<= 15)
    uint32_t max_window_tokens = 65536u; // Bounded token history window
    uint32_t max_chain_steps   = 32u;    // Bounded hash-chain walk per lookup -> O(1) amortized
    uint32_t hash_table_bits   = 16u;    // 2^16 = 65536 buckets (pre-allocated once)
    float    draft_prob_base   = 1.0f;   // Point-mass 1.0f for deterministic exact suffix matches (lossless temp > 0)

    [[nodiscard]] core::Status validate() const;
};

struct SuffixDrafterStats {
    uint64_t queries_total       = 0u;
    uint64_t hits_total          = 0u;
    uint64_t drafted_tokens_sum  = 0u;
    uint32_t last_match_len      = 0u;
    uint32_t last_draft_len      = 0u;
    uint32_t history_len         = 0u;
};

class SuffixDrafter final : public IDrafter {
public:
    explicit SuffixDrafter(const SuffixDrafterConfig& cfg = {});

    [[nodiscard]] static core::Result<SuffixDrafter> create(const SuffixDrafterConfig& cfg = {});

    // Pure-C++ history & rollback controls (zero heap allocations once initialized!)
    void reset_state() noexcept override;
    [[nodiscard]] core::Status observe_prompt(std::span<const int32_t> prompt_tokens) override;
    void observe_token(int32_t token_id) noexcept;
    void rollback(uint32_t n_tokens) noexcept;

    // IDrafter contract (0 VRAM, never evicts)
    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }
    [[nodiscard]] DraftProposalKind last_proposal_kind() const noexcept override {
        return (stats_.last_draft_len > 0u) ? DraftProposalKind::Copy : DraftProposalKind::None;
    }

    [[nodiscard]] core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) override;

    // Pure-C++ direct proposal helper (callable without HipStream in Zone 1 tests).
    [[nodiscard]] core::Status propose_tree_cpu(
        int32_t anchor_token,
        const TreeConfig& cfg,
        DraftTree& out_tree);

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) override;

    [[nodiscard]] core::Status evict_for_prefill() override { return core::Status::Ok(); }
    [[nodiscard]] core::Status restore_after_prefill(
        const runtime::HipStream& /*stream*/,
        runtime::VramArena& /*arena*/) override { return core::Status::Ok(); }
    [[nodiscard]] bool     is_evicted() const noexcept override { return false; }
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override { return 0u; }

    void set_max_draft_len(uint32_t max_len) noexcept {
        cfg_.max_draft_len = (max_len < DraftTree::kMaxNodes) ? max_len : (DraftTree::kMaxNodes - 1u);
    }

    [[nodiscard]] const SuffixDrafterConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] SuffixDrafterStats         stats() const noexcept { return stats_; }
    [[nodiscard]] uint32_t                   history_size() const noexcept { return history_len_; }
    [[nodiscard]] std::span<const int32_t>   history() const noexcept {
        return std::span<const int32_t>(history_.data(), history_len_);
    }

private:
    void compact_window_if_full() noexcept;
    void index_position(uint32_t end_pos) noexcept;
    [[nodiscard]] uint32_t hash_ngram_ending_at(
        const int32_t* data,
        uint32_t end_pos) const noexcept;
    [[nodiscard]] uint32_t hash_virtual_suffix(int32_t trailing_token) const noexcept;

    SuffixDrafterConfig  cfg_{};
    std::vector<int32_t> history_;       // Fixed capacity = max_window_tokens
    std::vector<int32_t> prev_pos_;      // Fixed capacity = max_window_tokens (-1 = end of chain)
    std::vector<int32_t> bucket_head_;   // Fixed size = (1 << hash_table_bits) (-1 = empty)
    uint32_t             history_len_ = 0u;
    uint32_t             hash_mask_   = 0u;
    SuffixDrafterStats   stats_{};
};

// ---------------------------------------------------------------------------
// CompositeDrafter — Composes Always-On SuffixDrafter + Neural IDrafter (DFlash2)
//   Adaptive expected-gain gating (default):
//     - Buckets suffix matches by match length into 5 classes
//     - Tracks running acceptance share rate[class] updated after EVERY step
//       (including shadow evaluation when neural draft ran)
//     - Picks copy length n <= 15 while token survival probability stays worthwhile
//     - Overrides neural draft ONLY when gain(copy) > gain(draft)
//   When adaptive == false, falls back to fixed match/draft length thresholds.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Deterministic fixed plain/draft step-time ratio per model & GPU topology
//   Used by CompositeDrafter::propose_tree so copy-vs-draft decisions are 100%
//   repeatable across runs and completely invariant to live wall-clock jitter.
// ---------------------------------------------------------------------------
[[nodiscard]] float resolve_fixed_plain_to_draft_step_ratio(
    std::string_view model_arch,
    core::GpuArch gpu_arch,
    uint32_t world_size,
    bool host_drafter_fc = false) noexcept;

struct CompositeDrafterConfig {
    uint32_t min_override_match_len        = 4u;    // Fixed-threshold mode: min match length
    uint32_t min_override_draft_len        = 2u;    // Fixed-threshold mode: min continuation tokens
    bool     adaptive                      = true;  // Expected-gain adaptive copy gating (default ON)
    uint32_t adaptive_min_match_len        = 3u;    // Minimum suffix match length considered by adaptive copy
    float    min_copy_token_prob           = 0.15f; // Include copy token k <= 15 while rate^(k-1) >= threshold
    float    rate_decay                    = 0.85f; // Per-step exponential decay for per-class hit rate
    float    default_plain_step_ratio      = 0.85f; // Fixed t_plain / t_draft ratio used for copy-vs-draft decisions
    float    initial_draft_tokens_per_step = 4.5f;  // Initial neural tok/step baseline
};

struct CompositeDrafterStats {
    static constexpr size_t kNumMatchClasses = 5u;

    uint64_t                            suffix_proposals = 0u;
    uint64_t                            neural_proposals = 0u;
    uint64_t                            shadow_updates   = 0u;
    std::array<double, kNumMatchClasses> class_rates{};
    double                              recent_draft_tokens_per_step = 0.0;
    double                              t_plain_step_ms              = 0.0;
    double                              t_draft_step_ms              = 0.0;
};

class CompositeDrafter final : public IDrafter {
public:
    static constexpr size_t kNumMatchClasses = CompositeDrafterStats::kNumMatchClasses;

    CompositeDrafter(
        SuffixDrafter* suffix,
        IDrafter* neural,
        const CompositeDrafterConfig& cfg = {}) noexcept;

    [[nodiscard]] static uint32_t match_length_bucket(uint32_t match_len) noexcept;

    void reset_state() noexcept override;
    void reset_adaptive_stats() noexcept;
    [[nodiscard]] core::Status observe_prompt(std::span<const int32_t> prompt_tokens) override;
    [[nodiscard]] core::Status ingest_taps(
        const runtime::HipStream& stream,
        const void* const* tap_ptrs_dev,
        uint32_t n_taps,
        uint32_t n_tokens,
        const int32_t* accepted_slots_opt = nullptr) override;

    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override;
    [[nodiscard]] DraftProposalKind last_proposal_kind() const noexcept override {
        return last_proposal_kind_;
    }
    void observe_step_timing(
        DraftProposalKind kind,
        uint32_t accepted_tokens,
        double step_ms) noexcept override;
    [[nodiscard]] uint32_t tap_tail_window() const noexcept override;

    [[nodiscard]] core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) override;

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) override;

    [[nodiscard]] core::Status evict_for_prefill() override;
    [[nodiscard]] core::Status restore_after_prefill(
        const runtime::HipStream& stream,
        runtime::VramArena& arena) override;
    [[nodiscard]] bool     is_evicted() const noexcept override;
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override;

    [[nodiscard]] const void* host_fc_src_ptr() const noexcept override;
    [[nodiscard]] void*       host_fc_stage_dst_ptr() const noexcept override;
    [[nodiscard]] uint64_t    host_fc_bytes() const noexcept override;
    void                      set_fc_staged_ready(bool ready) noexcept override;
    void                      set_fc_staged_ptr(void* dev_ptr) noexcept override;

    void set_graphs_enabled(bool enabled) noexcept override;
    void reset_graphs() noexcept override;

    void set_suffix_enabled(bool enabled) noexcept { suffix_enabled_ = enabled; }
    [[nodiscard]] bool suffix_enabled() const noexcept { return suffix_enabled_; }
    void set_adaptive(bool adaptive) noexcept { cfg_.adaptive = adaptive; }
    [[nodiscard]] bool adaptive() const noexcept { return cfg_.adaptive; }
    [[nodiscard]] SuffixDrafter* suffix_drafter() const noexcept { return suffix_; }
    [[nodiscard]] IDrafter*      neural_drafter() const noexcept { return neural_; }

    [[nodiscard]] CompositeDrafterStats stats() const noexcept;

private:
    struct BucketRate {
        double hits   = 0.0;
        double trials = 0.0;

        [[nodiscard]] double rate() const noexcept {
            return (trials > 1e-9) ? std::clamp(hits / trials, 0.0, 0.995) : 0.0;
        }
    };

    struct PendingShadow {
        bool                                         valid    = false;
        uint32_t                                     cls      = 0u;
        uint32_t                                     len      = 0u;
        std::array<int32_t, DraftTree::kMaxNodes>    tokens{};
    };

    void reset_adaptive_priors() noexcept;
    [[nodiscard]] uint32_t select_copy_length(double p, uint32_t max_avail) const noexcept;
    [[nodiscard]] static double expected_copy_tokens(double p, uint32_t n_copy) noexcept;

    SuffixDrafter*                        suffix_             = nullptr;
    IDrafter*                             neural_             = nullptr;
    CompositeDrafterConfig                cfg_{};
    CompositeDrafterStats                 stats_{};
    bool                                  suffix_enabled_     = true;
    DraftProposalKind                     last_proposal_kind_ = DraftProposalKind::None;
    std::array<BucketRate, kNumMatchClasses> bucket_rates_{};
    double                                recent_draft_tps_   = 4.5;
    double                                t_plain_step_ms_    = 8.5;
    double                                t_draft_step_ms_    = 10.0;
    bool                                  has_plain_timing_   = false;
    bool                                  has_draft_timing_   = false;
    PendingShadow                         pending_shadow_{};
};

} // namespace valinor::engine::spec
