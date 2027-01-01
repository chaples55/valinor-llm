#include "valinor/server/reconfigure.hpp"

#include <cmath>
#include <limits>
#include <mutex>

namespace valinor::server {

namespace {

bool is_valid_reasoning_mode(const std::string& v) noexcept {
    return v == "auto" || v == "on" || v == "off";
}

bool normalize_reasoning_effort(const std::string& v, std::string& out) {
    if (v == "none" || v == "minimal" || v == "low" || v == "medium" || v == "high" || v == "xhigh") {
        out = v;
        return true;
    }
    if (v == "default" || v == "auto") {
        out = "high";
        return true;
    }
    return false;
}

bool parse_bool_like(const nlohmann::json& j, bool& out) noexcept {
    if (j.is_boolean()) {
        out = j.get<bool>();
        return true;
    }
    if (j.is_number_integer()) {
        const int64_t n = j.get<int64_t>();
        if (n == 0 || n == 1) {
            out = (n != 0);
            return true;
        }
        return false;
    }
    if (j.is_string()) {
        const auto& s = j.get_ref<const std::string&>();
        if (s == "1" || s == "true" || s == "on" || s == "yes") {
            out = true;
            return true;
        }
        if (s == "0" || s == "false" || s == "off" || s == "no") {
            out = false;
            return true;
        }
    }
    return false;
}

} // namespace

RuntimeConfigStore::RuntimeConfigStore(RuntimeConfigSnapshot initial)
    : cfg_(std::move(initial)) {}

RuntimeConfigSnapshot RuntimeConfigStore::snapshot() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_;
}

void RuntimeConfigStore::reset(RuntimeConfigSnapshot next) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_ = std::move(next);
}

bool RuntimeConfigStore::dev_reconfigure_enabled() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_.dev_reconfigure_enabled;
}

void RuntimeConfigStore::set_dev_reconfigure_enabled(bool enabled) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_.dev_reconfigure_enabled = enabled;
}

void RuntimeConfigStore::set_loop_count_silent(uint32_t loop_count) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_.loop_count = (loop_count > 0u) ? loop_count : 1u;
}

nlohmann::json RuntimeConfigStore::to_json() const {
    const auto s = snapshot();
    nlohmann::json env_j = nlohmann::json::object();
    for (const auto& [k, v] : s.env_overrides) {
        env_j[k] = v;
    }
    return nlohmann::json{
        {"enabled",                   s.dev_reconfigure_enabled},
        {"generation",                s.generation},
        {"no_graphs",                 s.no_graphs},
        {"reasoning",                 s.reasoning},
        {"reasoning_preserve",        s.reasoning_preserve},
        {"reasoning_effort",          s.reasoning_effort},
        {"reasoning_budget",          s.reasoning_budget},
        {"default_temp",              s.default_temp},
        {"default_top_p",             s.default_top_p},
        {"default_top_k",             s.default_top_k},
        {"default_min_p",             s.default_min_p},
        {"default_repeat_penalty",    s.default_repeat_penalty},
        {"default_repeat_last_n",     s.default_repeat_last_n},
        {"default_presence_penalty",  s.default_presence_penalty},
        {"default_frequency_penalty", s.default_frequency_penalty},
        {"default_dry_multiplier",    s.default_dry_multiplier},
        {"default_xtc_probability",   s.default_xtc_probability},
        {"default_typical_p",         s.default_typical_p},
        {"default_seed",              s.default_seed},
        {"sampling", {
            {"temp",              s.default_temp},
            {"top_p",             s.default_top_p},
            {"top_k",             s.default_top_k},
            {"min_p",             s.default_min_p},
            {"repeat_penalty",    s.default_repeat_penalty},
            {"repeat_last_n",     s.default_repeat_last_n},
            {"presence_penalty",  s.default_presence_penalty},
            {"frequency_penalty", s.default_frequency_penalty},
            {"dry_multiplier",    s.default_dry_multiplier},
            {"xtc_probability",   s.default_xtc_probability},
            {"typical_p",         s.default_typical_p},
            {"seed",              s.default_seed},
        }},
        {"draft_n_max",               s.draft_n_max},
        {"draft_score_scale",         s.tree_alpha},
        {"tree_alpha",                s.tree_alpha},
        {"tree_min_p",                s.tree_min_p},
        {"decode_deadline_ms",        s.decode_deadline_ms},
        {"loop_count",                s.loop_count},
        {"idle_unload_sec",           s.idle_unload_sec},
        {"auto_reload_on_request",    s.auto_reload_on_request},
        {"enable_prompt_cache",       s.enable_prompt_cache},
        {"profile_roofline",          s.profile_roofline},
        {"disable_fusion",            s.disable_fusion},
        {"dense_f16",                 s.dense_f16},
        {"wres_fuse",                 s.wres_fuse},
        {"moe_shadow_patch",          s.moe_shadow_patch},
        {"env",                       std::move(env_j)},
    };
}

core::Result<ReconfigureActions> RuntimeConfigStore::apply_json(const nlohmann::json& body) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "reconfigure body must be a JSON object");
    }

    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!cfg_.dev_reconfigure_enabled) {
        return core::Status::Error(
            core::ErrorCode::PermissionDenied,
            "feature_disabled: enable with --enable-dev-reconfigure or VALINOR_DEV_RECONFIGURE=1");
    }

    const RuntimeConfigSnapshot defaults{};
    RuntimeConfigSnapshot       next = cfg_;
    ReconfigureActions          act{};

    auto apply_sampling_field = [&](const char* key, const nlohmann::json& val) -> core::Status {
        const std::string k(key);
        if (k == "default_temp" || k == "temp") {
            if (val.is_null()) { next.default_temp = defaults.default_temp; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || v < 0.0f) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be >= 0");
            next.default_temp = v;
        } else if (k == "default_top_p" || k == "top_p") {
            if (val.is_null()) { next.default_top_p = defaults.default_top_p; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || !(v > 0.0f && v <= 1.0f)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be in (0, 1]");
            next.default_top_p = v;
        } else if (k == "default_top_k" || k == "top_k") {
            if (val.is_null()) { next.default_top_k = defaults.default_top_k; return core::Status::Ok(); }
            if (!val.is_number_integer() || val.get<int64_t>() < 0) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be >= 0 integer");
            next.default_top_k = static_cast<int32_t>(val.get<int64_t>());
        } else if (k == "default_min_p" || k == "min_p") {
            if (val.is_null()) { next.default_min_p = defaults.default_min_p; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || !(v >= 0.0f && v <= 1.0f)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be in [0, 1]");
            next.default_min_p = v;
        } else if (k == "default_repeat_penalty" || k == "repeat_penalty") {
            if (val.is_null()) { next.default_repeat_penalty = defaults.default_repeat_penalty; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || !(v > 0.0f)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be > 0");
            next.default_repeat_penalty = v;
        } else if (k == "default_repeat_last_n" || k == "repeat_last_n") {
            if (val.is_null()) { next.default_repeat_last_n = defaults.default_repeat_last_n; return core::Status::Ok(); }
            if (!val.is_number_integer() || val.get<int64_t>() < -1) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be >= -1 integer");
            next.default_repeat_last_n = static_cast<int32_t>(val.get<int64_t>());
        } else if (k == "default_presence_penalty" || k == "presence_penalty") {
            if (val.is_null()) { next.default_presence_penalty = defaults.default_presence_penalty; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be finite");
            next.default_presence_penalty = v;
        } else if (k == "default_frequency_penalty" || k == "frequency_penalty") {
            if (val.is_null()) { next.default_frequency_penalty = defaults.default_frequency_penalty; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be finite");
            next.default_frequency_penalty = v;
        } else if (k == "default_dry_multiplier" || k == "dry_multiplier") {
            if (val.is_null()) { next.default_dry_multiplier = defaults.default_dry_multiplier; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || v < 0.0f) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be >= 0");
            next.default_dry_multiplier = v;
        } else if (k == "default_xtc_probability" || k == "xtc_probability") {
            if (val.is_null()) { next.default_xtc_probability = defaults.default_xtc_probability; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || !(v >= 0.0f && v <= 1.0f)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be in [0, 1]");
            next.default_xtc_probability = v;
        } else if (k == "default_typical_p" || k == "typical_p") {
            if (val.is_null()) { next.default_typical_p = defaults.default_typical_p; return core::Status::Ok(); }
            if (!val.is_number()) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be numeric");
            const float v = val.get<float>();
            if (!std::isfinite(v) || !(v > 0.0f && v <= 1.0f)) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be in (0, 1]");
            next.default_typical_p = v;
        } else if (k == "default_seed" || k == "seed") {
            if (val.is_null()) { next.default_seed = defaults.default_seed; return core::Status::Ok(); }
            if (!val.is_number_integer() || val.get<int64_t>() < -1) return core::Status::Error(core::ErrorCode::InvalidArgument, k + " must be >= -1 integer");
            next.default_seed = val.get<int64_t>();
        }
        return core::Status::Ok();
    };

    if (body.contains("no_graphs")) {
        bool v = defaults.no_graphs;
        if (!body["no_graphs"].is_null()) {
            if (!body["no_graphs"].is_boolean()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "no_graphs must be boolean");
            }
            v = body["no_graphs"].get<bool>();
        }
        if (v != next.no_graphs) {
            act.graphs_toggled = true;
            next.no_graphs     = v;
        }
    }
    if (body.contains("reasoning")) {
        if (body["reasoning"].is_null()) {
            next.reasoning = defaults.reasoning;
        } else if (!body["reasoning"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning must be string");
        } else {
            const std::string v = body["reasoning"].get<std::string>();
            if (!is_valid_reasoning_mode(v)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "reasoning must be one of: auto, on, off");
            }
            next.reasoning = v;
        }
    }
    if (body.contains("reasoning_preserve")) {
        if (body["reasoning_preserve"].is_null()) {
            next.reasoning_preserve = defaults.reasoning_preserve;
        } else if (!body["reasoning_preserve"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_preserve must be string");
        } else {
            const std::string v = body["reasoning_preserve"].get<std::string>();
            if (!is_valid_reasoning_mode(v)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "reasoning_preserve must be one of: auto, on, off");
            }
            next.reasoning_preserve = v;
        }
    }
    if (body.contains("reasoning_effort")) {
        if (body["reasoning_effort"].is_null()) {
            next.reasoning_effort = defaults.reasoning_effort;
        } else if (!body["reasoning_effort"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_effort must be string");
        } else {
            std::string norm;
            if (!normalize_reasoning_effort(body["reasoning_effort"].get<std::string>(), norm)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "reasoning_effort must be one of: none, minimal, low, medium, high, xhigh, default, auto");
            }
            next.reasoning_effort = std::move(norm);
        }
    }
    if (body.contains("reasoning_budget")) {
        if (body["reasoning_budget"].is_null()) {
            next.reasoning_budget = defaults.reasoning_budget;
        } else if (!body["reasoning_budget"].is_number_integer()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_budget must be >= -1 integer");
        } else {
            const int64_t rb = body["reasoning_budget"].get<int64_t>();
            if (rb < -1 || rb > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "reasoning_budget must be >= -1 integer");
            }
            next.reasoning_budget = static_cast<int32_t>(rb);
        }
    }

    // Nested "sampling" object (applied first so explicit flat default_* keys override if both sent)
    if (body.contains("sampling")) {
        if (!body["sampling"].is_object()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "sampling must be a JSON object");
        }
        const auto& smp = body["sampling"];
        static constexpr const char* kNestedKeys[] = {
            "temp", "top_p", "top_k", "min_p", "repeat_penalty", "repeat_last_n",
            "presence_penalty", "frequency_penalty", "dry_multiplier",
            "xtc_probability", "typical_p", "seed",
        };
        for (const char* k : kNestedKeys) {
            if (smp.contains(k)) {
                if (auto st = apply_sampling_field(k, smp[k]); !st.ok()) {
                    return st;
                }
            }
        }
    }
    static constexpr const char* kFlatSamplingKeys[] = {
        "default_temp", "default_top_p", "default_top_k", "default_min_p",
        "default_repeat_penalty", "default_repeat_last_n",
        "default_presence_penalty", "default_frequency_penalty",
        "default_dry_multiplier", "default_xtc_probability",
        "default_typical_p", "default_seed",
    };
    for (const char* k : kFlatSamplingKeys) {
        if (body.contains(k)) {
            if (auto st = apply_sampling_field(k, body[k]); !st.ok()) {
                return st;
            }
        }
    }

    if (body.contains("draft_n_max")) {
        if (!body["draft_n_max"].is_number_integer()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "draft_n_max must be integer");
        }
        const int64_t v = body["draft_n_max"].get<int64_t>();
        if (v < 0 || v > 15) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "draft_n_max must be in [0, 15]");
        }
        if (static_cast<uint32_t>(v) != next.draft_n_max) {
            act.tree_config_changed = true;
            next.draft_n_max        = static_cast<uint32_t>(v);
        }
    }
    const char* scale_key = body.contains("draft_score_scale")
                                ? "draft_score_scale"
                                : (body.contains("tree_alpha") ? "tree_alpha" : nullptr);
    if (scale_key != nullptr) {
        if (!body[scale_key].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, std::string(scale_key) + " must be numeric");
        }
        const float v = body[scale_key].get<float>();
        if (!std::isfinite(v) || !(v > 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, std::string(scale_key) + " must be in (0, 1]");
        }
        if (v != next.tree_alpha) {
            act.tree_config_changed = true;
            next.tree_alpha         = v;
        }
    }
    if (body.contains("tree_min_p")) {
        if (!body["tree_min_p"].is_number()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_min_p must be numeric");
        }
        const float v = body["tree_min_p"].get<float>();
        if (!(v >= 0.0f && v <= 1.0f)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "tree_min_p must be in [0, 1]");
        }
        if (v != next.tree_min_p) {
            act.tree_config_changed = true;
            next.tree_min_p         = v;
        }
    }
    if (body.contains("decode_deadline_ms")) {
        if (!body["decode_deadline_ms"].is_number_integer() || body["decode_deadline_ms"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "decode_deadline_ms must be >= 0 integer");
        }
        next.decode_deadline_ms = static_cast<uint32_t>(body["decode_deadline_ms"].get<int64_t>());
    }
    if (body.contains("loop_count")) {
        if (!body["loop_count"].is_number_integer() || body["loop_count"].get<int64_t>() < 1) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_count must be >= 1 integer");
        }
        const uint32_t v = static_cast<uint32_t>(body["loop_count"].get<int64_t>());
        if (v != next.loop_count) {
            act.loop_count_changed = true;
            next.loop_count        = v;
        }
    }
    if (body.contains("idle_unload_sec")) {
        if (!body["idle_unload_sec"].is_number_integer() || body["idle_unload_sec"].get<int64_t>() < 0) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "idle_unload_sec must be >= 0 integer");
        }
        const uint32_t v = static_cast<uint32_t>(body["idle_unload_sec"].get<int64_t>());
        if (v != next.idle_unload_sec) {
            act.idle_unload_changed = true;
            next.idle_unload_sec    = v;
        }
    }
    if (body.contains("auto_reload_on_request")) {
        if (!body["auto_reload_on_request"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "auto_reload_on_request must be boolean");
        }
        const bool v = body["auto_reload_on_request"].get<bool>();
        if (v != next.auto_reload_on_request) {
            act.idle_unload_changed     = true;
            next.auto_reload_on_request = v;
        }
    }
    if (body.contains("enable_prompt_cache")) {
        if (!body["enable_prompt_cache"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "enable_prompt_cache must be boolean");
        }
        next.enable_prompt_cache = body["enable_prompt_cache"].get<bool>();
    }
    if (body.contains("profile_roofline")) {
        if (!body["profile_roofline"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "profile_roofline must be boolean");
        }
        const bool v = body["profile_roofline"].get<bool>();
        if (v != next.profile_roofline) {
            act.profile_roofline_changed = true;
            next.profile_roofline        = v;
        }
    }

    auto apply_kernel_toggle = [&](const char* key, const nlohmann::json& val, bool& dst, bool def_v) -> core::Status {
        bool v = def_v;
        if (!val.is_null() && !parse_bool_like(val, v)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, std::string(key) + " must be boolean or 0/1");
        }
        if (v != dst) {
            dst                        = v;
            act.kernel_toggles_changed = true;
            act.reset_graphs           = true;
        }
        return core::Status::Ok();
    };

    if (body.contains("env")) {
        if (!body["env"].is_object()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "env must be a JSON object");
        }
        for (auto it = body["env"].begin(); it != body["env"].end(); ++it) {
            const std::string& k = it.key();
            const auto&        v = it.value();
            if (v.is_null()) {
                next.env_overrides.erase(k);
            } else if (v.is_string()) {
                next.env_overrides[k] = v.get<std::string>();
            } else if (v.is_boolean()) {
                next.env_overrides[k] = v.get<bool>() ? "1" : "0";
            } else if (v.is_number_integer()) {
                next.env_overrides[k] = std::to_string(v.get<int64_t>());
            } else {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "env[" + k + "] must be string, integer, boolean, or null");
            }
            if (k == "VALINOR_DISABLE_FUSION") {
                if (auto st = apply_kernel_toggle(k.c_str(), v, next.disable_fusion, defaults.disable_fusion); !st.ok()) return st;
            } else if (k == "VALINOR_DENSE_F16") {
                if (auto st = apply_kernel_toggle(k.c_str(), v, next.dense_f16, defaults.dense_f16); !st.ok()) return st;
            } else if (k == "VALINOR_WRES_FUSE") {
                if (auto st = apply_kernel_toggle(k.c_str(), v, next.wres_fuse, defaults.wres_fuse); !st.ok()) return st;
            } else if (k == "VALINOR_MOE_SHADOW_PATCH") {
                if (auto st = apply_kernel_toggle(k.c_str(), v, next.moe_shadow_patch, defaults.moe_shadow_patch); !st.ok()) return st;
            }
        }
    }

    if (body.contains("disable_fusion")) {
        if (auto st = apply_kernel_toggle("disable_fusion", body["disable_fusion"], next.disable_fusion, defaults.disable_fusion); !st.ok()) return st;
    }
    if (body.contains("dense_f16")) {
        if (auto st = apply_kernel_toggle("dense_f16", body["dense_f16"], next.dense_f16, defaults.dense_f16); !st.ok()) return st;
    }
    if (body.contains("wres_fuse")) {
        if (auto st = apply_kernel_toggle("wres_fuse", body["wres_fuse"], next.wres_fuse, defaults.wres_fuse); !st.ok()) return st;
    }
    if (body.contains("moe_shadow_patch")) {
        if (auto st = apply_kernel_toggle("moe_shadow_patch", body["moe_shadow_patch"], next.moe_shadow_patch, defaults.moe_shadow_patch); !st.ok()) return st;
    }

    auto read_action_flag = [&](const char* key, bool& dst) -> core::Status {
        if (body.contains(key)) {
            if (!body[key].is_boolean()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, std::string(key) + " must be boolean");
            }
            dst = dst || body[key].get<bool>();
        }
        return core::Status::Ok();
    };
    if (auto st = read_action_flag("reset_graphs", act.reset_graphs); !st.ok()) return st;
    if (auto st = read_action_flag("clear_kv", act.clear_kv); !st.ok()) return st;
    if (auto st = read_action_flag("clear_prompt_cache", act.clear_prompt_cache); !st.ok()) return st;
    if (auto st = read_action_flag("reset_metrics", act.reset_metrics); !st.ok()) return st;

    next.generation = cfg_.generation + 1u;
    cfg_            = std::move(next);
    return act;
}

} // namespace valinor::server
