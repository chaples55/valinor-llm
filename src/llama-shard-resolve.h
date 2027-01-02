#pragma once

// Metadata-only resolution of ordered backbone splits + additional GGUF weight
// shards (--ple/--shard). Shared by the loader, fit probes, Autopilot and TP rank 1
// so every consumer sees the same deterministic file inventory.

#include "ggml-cpp.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace llama_shard_resolve {

static constexpr const char * PLE_TENSOR = "per_layer_token_embd.weight";

// Self-contained formatting helper: the launcher must not acquire llama-impl's
// internal libllama format() symbol.
inline std::string format_shard(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list args_copy;
    va_copy(args_copy, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, args_copy);
    va_end(args_copy);
    if (n < 0) {
        va_end(args);
        return std::string();
    }
    std::vector<char> buf(static_cast<size_t>(n) + 1);
    std::vsnprintf(buf.data(), buf.size(), fmt, args);
    va_end(args);
    return std::string(buf.data(), static_cast<size_t>(n));
}


// Automatic discovery from the primary file's split.count/split.no vs. an explicitly
// complete ordered backbone split list (custom naming).
enum class backbone_mode {
    auto_discover,
    explicit_ordered,
};

// Verified matching identifying Engram metadata, contradictory metadata, or a
// stripped table whose semantic compatibility cannot be established.
enum class ple_compat {
    verified,
    contradictory,
    insufficient,
};

inline bool is_ple_only(const gguf_context * ctx) {
    return ctx != nullptr && gguf_get_n_tensors(ctx) == 1 &&
           std::strcmp(gguf_get_tensor_name(ctx, 0), PLE_TENSOR) == 0;
}

inline std::string split_file_name(const std::string & prefix, int split_no, int split_count) {
    return format_shard("%s-%05d-of-%05d.gguf", prefix.c_str(), split_no + 1, split_count);
}

// Returns false (with a diagnostic) instead of throwing for malformed split names.
inline bool get_list_splits(const std::string & path, int idx, int n_split,
                            std::vector<std::string> & paths, std::string & error) {
    if (idx < 0 || n_split <= 0) {
        error = format_shard("invalid split file name: %s", path.c_str());
        return false;
    }

    const std::string suffix = split_file_name(std::string(), idx, n_split);
    if (path.size() <= suffix.size() ||
        path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0) {
        error = format_shard("invalid split file name: %s", path.c_str());
        return false;
    }

    const std::string prefix = path.substr(0, path.size() - suffix.size());
    if (prefix.empty()) {
        error = format_shard("invalid split file name: %s", path.c_str());
        return false;
    }

    paths.clear();
    paths.reserve(static_cast<size_t>(n_split));
    for (int i = 0; i < n_split; ++i) {
        paths.push_back(split_file_name(prefix, i, n_split));
    }
    return true;
}

inline bool read_int_value(const gguf_context * ctx, const char * key, int64_t & val) {
    if (ctx == nullptr) return false;
    const int kid = gguf_find_key(ctx, key);
    if (kid < 0) return false;
    switch (gguf_get_kv_type(ctx, kid)) {
        case GGUF_TYPE_UINT8:  val = gguf_get_val_u8(ctx, kid);  return true;
        case GGUF_TYPE_INT8:   val = gguf_get_val_i8(ctx, kid);  return true;
        case GGUF_TYPE_UINT16: val = gguf_get_val_u16(ctx, kid); return true;
        case GGUF_TYPE_INT16:  val = gguf_get_val_i16(ctx, kid); return true;
        case GGUF_TYPE_UINT32: val = gguf_get_val_u32(ctx, kid); return true;
        case GGUF_TYPE_INT32:  val = gguf_get_val_i32(ctx, kid); return true;
        case GGUF_TYPE_UINT64: {
            const uint64_t u = gguf_get_val_u64(ctx, kid);
            // Saturate so callers' range checks reject unrepresentable values.
            val = u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(u);
            return true;
        }
        case GGUF_TYPE_INT64:  val = gguf_get_val_i64(ctx, kid); return true;
        default: return false;
    }
}

// One file of the resolved inventory. gguf/ctx are owned here so metadata is read once.
struct file_info {
    std::string path;
    bool backbone = false;
    bool extra    = false;
    bool skipped  = false; // superseded numbered PLE slot, not loaded
    bool ple_only = false;
    ple_compat compat = ple_compat::insufficient;
    uint16_t split_no    = 0;
    uint16_t split_count = 0;
    int n_tensors = 0;
    std::string arch;
    gguf_context_ptr gguf;
    ggml_context_ptr ctx;
};

struct inventory {
    std::vector<file_info> files; // backbone slots in logical order (skipped ones flagged), then extras
    size_t n_backbone        = 1; // declared split count (1 for a single-file model)
    size_t n_backbone_files  = 0; // retained backbone files
    size_t n_skipped         = 0;
    size_t n_external_ple    = 0;
    size_t n_overridden      = 0; // active tensors replaced by an external PLE
    int declared_tensors     = 0; // backbone declared tensor count
    int backbone_tensors     = 0; // retained backbone tensors
    int effective_tensors    = 0; // final registered tensor count
    bool ok = true;
    std::string error;

    void fail(const std::string & msg) { ok = false; error = msg; }

    // Retained backbone files, in logical order (excludes skipped slots).
    std::vector<std::string> backbone_paths() const {
        std::vector<std::string> out;
        for (const auto & f : files) {
            if (f.backbone && !f.skipped) out.push_back(f.path);
        }
        return out;
    }

    // Complete logical backbone inventory including skipped slots: TP rank 1
    // receives these paths so it applies the same replacement decisions as rank 0.
    std::vector<std::string> logical_backbone_paths() const {
        std::vector<std::string> out;
        for (const auto & f : files) {
            if (f.backbone) out.push_back(f.path);
        }
        return out;
    }

    std::vector<std::string> extra_paths() const {
        std::vector<std::string> out;
        for (const auto & f : files) {
            if (f.extra) out.push_back(f.path);
        }
        return out;
    }
};

inline file_info open_file(const std::string & path, const char * what, inventory & inv) {
    file_info fi;
    fi.path = path;
    ggml_context * ctx = nullptr;
    const gguf_init_params gp = { /*.no_alloc = */ true, /*.ctx = */ &ctx };
    fi.gguf.reset(gguf_init_from_file(path.c_str(), gp));
    if (!fi.gguf) {
        inv.fail(format_shard("failed to load GGUF %s from %s", what, path.c_str()));
        return fi;
    }
    if (ctx != nullptr) fi.ctx.reset(ctx); // RAII ownership right away
    fi.n_tensors   = gguf_get_n_tensors(fi.gguf.get());
    fi.ple_only    = is_ple_only(fi.gguf.get());
    int64_t val = 0;
    if (read_int_value(fi.gguf.get(), "split.count", val)) {
        if (val < 0 || val > UINT16_MAX) {
            inv.fail(format_shard("invalid split.count in %s: %lld", path.c_str(), (long long) val));
            return fi;
        }
        fi.split_count = (uint16_t) val;
    }
    if (read_int_value(fi.gguf.get(), "split.no", val)) {
        if (val < 0 || val > UINT16_MAX) {
            inv.fail(format_shard("invalid split.no in %s: %lld", path.c_str(), (long long) val));
            return fi;
        }
        fi.split_no = (uint16_t) val;
    }
    const int kid = gguf_find_key(fi.gguf.get(), "general.architecture");
    if (kid >= 0 && gguf_get_kv_type(fi.gguf.get(), kid) == GGUF_TYPE_STRING && gguf_get_val_str(fi.gguf.get(), kid)) {
        fi.arch = gguf_get_val_str(fi.gguf.get(), kid);
    }
    return fi;
}

// --- Bounded, type-safe GGUF metadata comparison ---

inline bool is_supported_scalar_type(enum gguf_type t) {
    switch (t) {
        case GGUF_TYPE_STRING:
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT32:
        case GGUF_TYPE_FLOAT64:
            return true;
        default:
            return false;
    }
}

inline bool is_integral_gguf_type(enum gguf_type t) {
    switch (t) {
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
            return true;
        default:
            return false;
    }
}

inline bool is_float_gguf_type(enum gguf_type t) {
    return t == GGUF_TYPE_FLOAT32 || t == GGUF_TYPE_FLOAT64;
}

// Exact integral comparison without narrowing or signed overflow (INT64_MIN safe).
struct int_scalar {
    bool negative = false;
    uint64_t magnitude = 0;
};

inline int_scalar read_int_scalar(enum gguf_type t, const void * data, size_t i) {
    switch (t) {
        case GGUF_TYPE_BOOL:   return { false, static_cast<uint64_t>(((const bool *) data)[i] ? 1 : 0) };
        case GGUF_TYPE_UINT8:  return { false, ((const uint8_t *) data)[i] };
        case GGUF_TYPE_INT8:   {
            const int8_t v = ((const int8_t *) data)[i];
            return { v < 0, v < 0 ? (uint64_t) (-(int64_t) v) : (uint64_t) v };
        }
        case GGUF_TYPE_UINT16: return { false, ((const uint16_t *) data)[i] };
        case GGUF_TYPE_INT16:  {
            const int16_t v = ((const int16_t *) data)[i];
            return { v < 0, v < 0 ? (uint64_t) (-(int64_t) v) : (uint64_t) v };
        }
        case GGUF_TYPE_UINT32: return { false, ((const uint32_t *) data)[i] };
        case GGUF_TYPE_INT32:  {
            const int32_t v = ((const int32_t *) data)[i];
            return { v < 0, v < 0 ? (uint64_t) (-(int64_t) v) : (uint64_t) v };
        }
        case GGUF_TYPE_UINT64: return { false, ((const uint64_t *) data)[i] };
        case GGUF_TYPE_INT64:  {
            const int64_t v = ((const int64_t *) data)[i];
            if (v < 0) return { true, (uint64_t) (-(v + 1)) + 1 };
            return { false, (uint64_t) v };
        }
        default: return {};
    }
}

inline double read_float_scalar(enum gguf_type t, const void * data, size_t i) {
    if (t == GGUF_TYPE_FLOAT32) return (double) ((const float *) data)[i];
    if (t == GGUF_TYPE_FLOAT64) return ((const double *) data)[i];
    return 0.0;
}

// Signed -> negative+magnitude without wrap (INT64_MIN safe); shared by the
// array and KV scalar readers so both compare with identical semantics.
inline int_scalar make_int_scalar(int64_t v) {
    if (v < 0) return { true, (uint64_t) (-(v + 1)) + 1 };
    return { false, (uint64_t) v };
}

inline bool scalar_equal(enum gguf_type ta, const void * da, size_t ia,
                         enum gguf_type tb, const void * db, size_t ib) {
    if (is_integral_gguf_type(ta) && is_integral_gguf_type(tb)) {
        const auto a = read_int_scalar(ta, da, ia);
        const auto b = read_int_scalar(tb, db, ib);
        return a.negative == b.negative && a.magnitude == b.magnitude;
    }
    if (is_float_gguf_type(ta) && is_float_gguf_type(tb)) {
        return read_float_scalar(ta, da, ia) == read_float_scalar(tb, db, ib);
    }
    // Reject mixed/incompatible representations safely (e.g. string vs numeric).
    return false;
}

// Read one scalar KV with its OWN type's accessor (the gguf scalar accessors
// assert ne==1 and reinterpret raw bytes, so the accessor must match the type).
inline bool read_kv_int_scalar(const gguf_context * ctx, int kid, enum gguf_type t, int_scalar & out) {
    switch (t) {
        case GGUF_TYPE_BOOL:   out = { false, (uint64_t) gguf_get_val_bool(ctx, kid) }; return true;
        case GGUF_TYPE_UINT8:  out = { false, (uint64_t) gguf_get_val_u8(ctx, kid) };   return true;
        case GGUF_TYPE_INT8:   out = make_int_scalar(gguf_get_val_i8(ctx, kid));  return true;
        case GGUF_TYPE_UINT16: out = { false, (uint64_t) gguf_get_val_u16(ctx, kid) }; return true;
        case GGUF_TYPE_INT16:  out = make_int_scalar(gguf_get_val_i16(ctx, kid)); return true;
        case GGUF_TYPE_UINT32: out = { false, (uint64_t) gguf_get_val_u32(ctx, kid) }; return true;
        case GGUF_TYPE_INT32:  out = make_int_scalar(gguf_get_val_i32(ctx, kid)); return true;
        case GGUF_TYPE_UINT64: out = { false, gguf_get_val_u64(ctx, kid) };        return true;
        case GGUF_TYPE_INT64:  out = make_int_scalar(gguf_get_val_i64(ctx, kid)); return true;
        default: return false;
    }
}

inline bool read_kv_float(const gguf_context * ctx, int kid, enum gguf_type t, double & out) {
    if (t == GGUF_TYPE_FLOAT32) { out = gguf_get_val_f32(ctx, kid); return true; }
    if (t == GGUF_TYPE_FLOAT64) { out = gguf_get_val_f64(ctx, kid); return true; }
    return false;
}

// Meaningful integer equality ACROSS widths is allowed
// (u32 7 == i64 7, i64 -1 != u64 max) via per-side wrap-free sign+magnitude reads;
// strings stay exact, mixed string/numeric and float/integral remain rejected.
inline bool same_kv_value(const gguf_context * a, int ka, const gguf_context * b, int kb) {
    const enum gguf_type ta = gguf_get_kv_type(a, ka);
    const enum gguf_type tb = gguf_get_kv_type(b, kb);
    if (!is_supported_scalar_type(ta) || !is_supported_scalar_type(tb)) return false;
    if (ta == GGUF_TYPE_STRING || tb == GGUF_TYPE_STRING) {
        if (ta != GGUF_TYPE_STRING || tb != GGUF_TYPE_STRING) return false;
        const char * sa = gguf_get_val_str(a, ka);
        const char * sb = gguf_get_val_str(b, kb);
        return std::string(sa ? sa : "") == std::string(sb ? sb : "");
    }
    if (is_integral_gguf_type(ta) && is_integral_gguf_type(tb)) {
        int_scalar va{}, vb{};
        if (!read_kv_int_scalar(a, ka, ta, va) || !read_kv_int_scalar(b, kb, tb, vb)) return false;
        return va.negative == vb.negative && va.magnitude == vb.magnitude;
    }
    if (is_float_gguf_type(ta) && is_float_gguf_type(tb)) {
        double va = 0.0, vb = 0.0;
        if (!read_kv_float(a, ka, ta, va) || !read_kv_float(b, kb, tb, vb)) return false;
        return va == vb;
    }
    return false; // mixed integral/float representations are not compared.
}

inline bool same_array_value(const gguf_context * a, int ka, const gguf_context * b, int kb) {
    const size_t na = gguf_get_arr_n(a, ka);
    const size_t nb = gguf_get_arr_n(b, kb);
    if (na != nb) return false;
    const enum gguf_type at = gguf_get_arr_type(a, ka);
    const enum gguf_type bt = gguf_get_arr_type(b, kb);
    if (!is_supported_scalar_type(at) || !is_supported_scalar_type(bt)) return false;
    // Validate element-type compatibility even for empty arrays: an empty string
    // array and an empty integer array must not compare equal.
    if (at == GGUF_TYPE_STRING || bt == GGUF_TYPE_STRING) {
        if (at != GGUF_TYPE_STRING || bt != GGUF_TYPE_STRING) return false; // mixed string/numeric arrays
    } else if (is_integral_gguf_type(at) != is_integral_gguf_type(bt)) {
        return false; // integral vs float arrays are incompatible
    }
    if (na == 0) return true;
    if (at == GGUF_TYPE_STRING) {
        for (size_t i = 0; i < na; ++i) {
            const char * sa = gguf_get_arr_str(a, ka, i);
            const char * sb = gguf_get_arr_str(b, kb, i);
            if (std::string(sa ? sa : "") != std::string(sb ? sb : "")) return false;
        }
        return true;
    }
    // Numeric arrays: each side is read through its own type/stride (gguf_get_arr_data
    // is type-matched), so cross-width element equality via scalar_equal is safe.
    const void * da = gguf_get_arr_data(a, ka);
    const void * db = gguf_get_arr_data(b, kb);
    if (da == nullptr || db == nullptr) return false;
    for (size_t i = 0; i < na; ++i) {
        if (!scalar_equal(at, da, i, bt, db, i)) return false;
    }
    return true;
}

// Compare identifying Engram metadata using architecture-prefixed keys, always
// generated from the backbone architecture. These suffixes match the
// LLM_KV_NAMES entries in llama-arch.cpp without pulling in llama-arch.h.
inline ple_compat ple_metadata_compat(const gguf_context * backbone, const gguf_context * table) {
    static const char * const engram_key_suffixes[] = {
        ".embedding_length_per_layer_input",
        ".ple.layers",
        ".ple.ngram_size",
        ".ple.heads_per_ngram",
        ".ple.conv_kernel",
        ".ple.layer_multipliers",
        ".ple.head_offsets",
        ".ple.head_vocab_sizes",
        ".ple.eos_token_id",
        ".ple.image_token_id",
        ".engram.pad_token_id",
        ".engram.token_map",
    };

    const int arch_kid = backbone != nullptr ? gguf_find_key(backbone, "general.architecture") : -1;
    if (arch_kid < 0 || gguf_get_kv_type(backbone, arch_kid) != GGUF_TYPE_STRING) {
        return ple_compat::insufficient;
    }
    const char * arch_str = gguf_get_val_str(backbone, arch_kid);
    if (arch_str == nullptr || arch_str[0] == '\0') return ple_compat::insufficient;

    const int table_arch = table != nullptr ? gguf_find_key(table, "general.architecture") : -1;
    if (table_arch >= 0) {
        if (gguf_get_kv_type(table, table_arch) != GGUF_TYPE_STRING) {
            return ple_compat::contradictory;
        }
        const char * ta = gguf_get_val_str(table, table_arch);
        if (ta == nullptr || std::string(ta) != arch_str) {
            return ple_compat::contradictory;
        }
    }

    std::vector<std::string> keys;
    keys.reserve(std::size(engram_key_suffixes));
    for (const char * suffix : engram_key_suffixes) {
        keys.emplace_back(std::string(arch_str) + suffix);
    }

    int checked = 0;
    for (const auto & key : keys) {
        const int ka = gguf_find_key(backbone, key.c_str());
        const int kb = table != nullptr ? gguf_find_key(table, key.c_str()) : -1;
        if (ka < 0 || kb < 0) continue; // one side omits it: cannot contradict
        ++checked;
        const enum gguf_type ta = gguf_get_kv_type(backbone, ka);
        const enum gguf_type tb = gguf_get_kv_type(table, kb);
        const bool equal = ta == GGUF_TYPE_ARRAY && tb == GGUF_TYPE_ARRAY
            ? same_array_value(backbone, ka, table, kb)
            : same_kv_value(backbone, ka, table, kb);
        if (!equal) return ple_compat::contradictory;
    }
    return checked > 0 ? ple_compat::verified : ple_compat::insufficient;
}

// Resolve ordered backbone splits + extra weight files once, from metadata only.
// auto_discover derives numbered backbone paths from the primary's split.count;
// explicit_ordered consumes a complete ordered backbone list (custom naming).
inline inventory resolve(const std::string & primary,
                         const std::vector<std::string> & ordered_backbone,
                         const std::vector<std::string> & extras,
                         backbone_mode mode = backbone_mode::auto_discover) {
    inventory inv;
    if (primary.empty()) { inv.fail("empty model path"); return inv; }
    if (mode == backbone_mode::explicit_ordered) {
        if (ordered_backbone.empty()) { inv.fail("explicit backbone list is empty"); return inv; }
        if (ordered_backbone[0] != primary) { inv.fail("primary model file must be the first split"); return inv; }
    } else if (!ordered_backbone.empty()) {
        inv.fail("automatic split discovery requires an empty ordered backbone list");
        return inv;
    }

    std::vector<file_info> slots;
    file_info main = open_file(primary, "model", inv);
    if (!inv.ok) return inv;
    slots.push_back(std::move(main));

    int64_t split_val = 0;
    const bool has_split_count = read_int_value(slots[0].gguf.get(), "split.count", split_val);
    if (has_split_count && (split_val < 0 || split_val > UINT16_MAX)) {
        inv.fail(format_shard("invalid split.count in %s: %lld", primary.c_str(), (long long) split_val));
        return inv;
    }
    const uint16_t n_split = has_split_count ? (uint16_t) split_val : 0;
    const int n_backbone = n_split > 0 ? (int) n_split : 1;
    inv.n_backbone = (size_t) n_backbone;

    if (n_split > 1) {
        int64_t no = 0;
        if (!read_int_value(slots[0].gguf.get(), "split.no", no) || no != 0) {
            inv.fail(format_shard("illegal split file idx: %lld (file: %s), model must be loaded with the first split",
                            (long long) no, primary.c_str()));
            return inv;
        }
        int64_t declared = 0;
        if (!read_int_value(slots[0].gguf.get(), "split.tensors.count", declared) ||
            declared <= 0 || declared > std::numeric_limits<int>::max()) {
            inv.fail(format_shard("missing or invalid split.tensors.count in %s (required for multi-split models)",
                            primary.c_str()));
            return inv;
        }
        inv.declared_tensors = (int) declared;
    } else {
        inv.declared_tensors = slots[0].n_tensors;
        if (n_split == 1) {
            // split.count==1 tolerates an absent or zero split.no
            // (single-file GGUFs commonly omit split.no); a present nonzero OR
            // non-integer split.no is illegal. Multi-split strictness above is unchanged.
            const gguf_context * gguf = slots[0].gguf.get();
            if (gguf_find_key(gguf, "split.no") >= 0) {
                int64_t no = 0;
                if (!read_int_value(gguf, "split.no", no)) {
                    inv.fail(format_shard("invalid split.no type in %s (expected integer)", primary.c_str()));
                    return inv;
                }
                if (no != 0) {
                    inv.fail(format_shard("illegal split file idx: %lld (file: %s)", (long long) no, primary.c_str()));
                    return inv;
                }
            }
        }
    }
    slots[0].split_count = n_split;
    slots[0].split_no    = 0;

    std::vector<std::string> backbone;
    if (n_split > 1) {
        if (mode == backbone_mode::auto_discover) {
            std::string gen_err;
            if (!get_list_splits(primary, 0, n_split, backbone, gen_err)) {
                inv.fail(gen_err);
                return inv;
            }
            if (backbone.empty() || backbone[0] != primary) {
                inv.fail(format_shard("invalid split file: %s", primary.c_str()));
                return inv;
            }
        } else {
            if (ordered_backbone.size() != (size_t) n_split) {
                inv.fail(format_shard("invalid split count, given: %zu splits, but expected %d",
                                ordered_backbone.size(), n_split));
                return inv;
            }
            backbone = ordered_backbone;
        }
    } else {
        if (mode == backbone_mode::explicit_ordered && ordered_backbone.size() != 1) {
            inv.fail(format_shard("invalid split count, given: %zu splits, but expected 1", ordered_backbone.size()));
            return inv;
        }
        backbone.push_back(primary);
    }
    for (size_t i = 0; i < backbone.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (backbone[i] == backbone[j]) {
                inv.fail(format_shard("duplicate backbone file: %s", backbone[i].c_str()));
                return inv;
            }
        }
    }

    std::vector<file_info> extra_files;
    std::vector<std::string> seen_extras;
    size_t n_ext_ple = 0;
    for (const auto & path : extras) {
        if (path.empty()) continue;
        if (path == primary || std::find(backbone.begin(), backbone.end(), path) != backbone.end()) {
            inv.fail(format_shard("extra shard %s duplicates a backbone file", path.c_str()));
            return inv;
        }
        if (std::find(seen_extras.begin(), seen_extras.end(), path) != seen_extras.end()) {
            inv.fail(format_shard("duplicate extra shard: %s", path.c_str()));
            return inv;
        }
        seen_extras.push_back(path);
        file_info fi = open_file(path, "extra GGUF shard", inv);
        if (!inv.ok) return inv;
        if (!fi.arch.empty() && !slots[0].arch.empty() && fi.arch != slots[0].arch) {
            inv.fail(format_shard("incompatible architecture '%s' in extra shard %s (model: '%s')",
                            fi.arch.c_str(), path.c_str(), slots[0].arch.c_str()));
            return inv;
        }
        if (fi.ple_only) {
            if (++n_ext_ple > 1) {
                inv.fail("duplicate external PLE tables");
                return inv;
            }
            fi.compat = ple_metadata_compat(slots[0].gguf.get(), fi.gguf.get());
            if (fi.compat == ple_compat::contradictory) {
                inv.fail(format_shard("external PLE %s has contradictory Engram metadata", path.c_str()));
                return inv;
            }
        }
        fi.extra = true;
        extra_files.push_back(std::move(fi));
    }
    inv.n_external_ple = n_ext_ple;

    slots.resize(n_backbone);
    slots[0].backbone = true;
    for (int idx = 1; idx < n_backbone; ++idx) {
        const std::string & path = backbone[idx];
        // Distinguish a genuinely missing file (only possible for a superseded
        // standalone PLE shard) from an unreadable/corrupt one. std::filesystem::exists
        // clears ec for a genuinely absent file and sets it for access/I/O errors.
        // Match ggml_fopen's UTF-8 path handling on Windows.
        std::error_code ec;
        const bool exists = std::filesystem::exists(std::filesystem::u8path(path), ec);
        if (ec) {
            inv.fail(format_shard("failed to access GGUF split %s: %s", path.c_str(), ec.message().c_str()));
            return inv;
        }
        if (n_ext_ple > 0 && !exists) {
            slots[idx].path = path;
            slots[idx].backbone = true;
            slots[idx].skipped = true;
            slots[idx].split_no = (uint16_t) idx;
            slots[idx].split_count = n_split;
            inv.n_skipped++;
            continue;
        }
        file_info fi = open_file(path, "GGUF split", inv);
        if (!inv.ok) return inv;
        // Validate split identity of existing numbered files before skipping them.
        if (n_split > 1) {
            if (fi.split_count != n_split) {
                inv.fail(format_shard("split.count mismatch in %s: %d (expected %d)", path.c_str(), fi.split_count, n_split));
                return inv;
            }
            int64_t no = 0;
            if (!read_int_value(fi.gguf.get(), "split.no", no) || no != idx) {
                inv.fail(format_shard("invalid split file idx: %lld (file: %s), expected %d",
                                (long long) no, path.c_str(), idx));
                return inv;
            }
            fi.split_no = (uint16_t) no;
        }
        if (n_ext_ple > 0 && fi.ple_only) {
            slots[idx].path = path;
            slots[idx].backbone = true;
            slots[idx].skipped = true;
            slots[idx].split_no = (uint16_t) idx;
            slots[idx].split_count = n_split;
            inv.n_skipped++;
            continue;
        }
        fi.backbone = true;
        fi.split_no = (uint16_t) idx;
        slots[idx] = std::move(fi);
    }

    // Validate the backbone against its own declared tensor count before extras are incorporated.
    std::vector<std::string> backbone_names;
    for (auto & fi : slots) {
        if (fi.skipped) continue;
        inv.n_backbone_files++;
        inv.backbone_tensors += fi.n_tensors;
        if (!fi.ctx) continue;
        for (ggml_tensor * t = ggml_get_first_tensor(fi.ctx.get()); t; t = ggml_get_next_tensor(fi.ctx.get(), t)) {
            backbone_names.emplace_back(t->name);
        }
    }
    std::sort(backbone_names.begin(), backbone_names.end());
    if (std::adjacent_find(backbone_names.begin(), backbone_names.end()) != backbone_names.end()) {
        inv.fail("invalid model: tensor is duplicated in the backbone");
        return inv;
    }
    // Declared tensor count is strictly required and always > 0.
    if (inv.backbone_tensors != inv.declared_tensors - (int) inv.n_skipped) {
        inv.fail(format_shard("incomplete model: %d backbone tensors found, expected %d (%zu split(s) skipped)",
                        inv.backbone_tensors, inv.declared_tensors - (int) inv.n_skipped, inv.n_skipped));
        return inv;
    }
    const bool backbone_has_ple = std::binary_search(backbone_names.begin(), backbone_names.end(), PLE_TENSOR);
    if (inv.n_skipped > 0) {
        // A missing numbered split cannot conceal an unrelated tensor when an external
        // PLE also overrides an already-present embedded backbone PLE.
        if (inv.n_skipped != 1 || inv.n_external_ple != 1 ||
            inv.declared_tensors - inv.backbone_tensors != 1 || backbone_has_ple) {
            inv.fail(format_shard("incomplete model: %zu split(s) skipped, %d of %d tensors found in the backbone",
                            inv.n_skipped, inv.backbone_tensors, inv.declared_tensors));
            return inv;
        }
    }

    std::vector<std::string> extra_names;
    int extra_tensors = 0;
    for (auto & fi : extra_files) {
        extra_tensors += fi.n_tensors;
        if (!fi.ctx) continue;
        for (ggml_tensor * t = ggml_get_first_tensor(fi.ctx.get()); t; t = ggml_get_next_tensor(fi.ctx.get(), t)) {
            const std::string name = t->name;
            if (std::find(extra_names.begin(), extra_names.end(), name) != extra_names.end()) {
                inv.fail(format_shard("invalid model: tensor '%s' is duplicated across extra shards", name.c_str()));
                return inv;
            }
            if (std::binary_search(backbone_names.begin(), backbone_names.end(), name)) {
                if (!fi.ple_only || name != PLE_TENSOR || inv.n_overridden > 0) {
                    inv.fail(format_shard("invalid model: tensor '%s' is duplicated", name.c_str()));
                    return inv;
                }
                inv.n_overridden++;
            }
            extra_names.push_back(name);
        }
    }
    inv.effective_tensors = inv.backbone_tensors + extra_tensors - (int) inv.n_overridden;
    inv.files = std::move(slots);
    inv.files.insert(inv.files.end(), std::make_move_iterator(extra_files.begin()),
                     std::make_move_iterator(extra_files.end()));
    return inv;
}

} // namespace llama_shard_resolve
