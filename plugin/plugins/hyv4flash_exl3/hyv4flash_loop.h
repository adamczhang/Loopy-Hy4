// Training-free Hy4-flash loop configuration and schedule.
#pragma once

#include "rad_builder.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace hyv4flash {

enum class LoopEngram { anchor, pass0, every };

struct LoopConfig {
    static constexpr int max_passes = 8;
    static constexpr int virtual_base = 64;
    static constexpr int virtual_stride = 32;
    int start = 11, end = 21;  // End is exclusive internally.
    int passes = 1;
    float damp = 1.0f;
    bool per_layer = false;
    bool reuse_routes = false;
    LoopEngram engram = LoopEngram::anchor;

    bool enabled() const { return passes > 1; }
    bool contains(int l) const { return enabled() && l >= start && l < end; }
    bool boundary_after(int l) const { return contains(l) && (per_layer || l + 1 == end); }
    bool boundary_before(int l) const {
        return (contains(l) && l == start) || boundary_after(l - 1);
    }
    int virtual_layer(int pass, int l) const {
        return virtual_base + (pass - 1) * virtual_stride + (l - start);
    }

    static std::string_view env(const char* name, std::string_view fallback) {
        const char* value = std::getenv(name);
        return value && *value ? std::string_view(value) : fallback;
    }

    static bool parse_int(std::string_view s, int& value) {
        const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
        return result.ec == std::errc{} && result.ptr == s.data() + s.size();
    }

    const char* read_passes() {
        if (!parse_int(env("RADIANCE_LOOP_PASSES", "1"), passes) || passes < 1 ||
            passes > max_passes)
            return "RADIANCE_LOOP_PASSES must be an integer from 1 to 8";
        return nullptr;
    }

    const char* read(int64_t layers, const std::vector<int>& engrams) {
        if (const char* error = read_passes()) return error;
        if (!enabled()) return nullptr;
        const auto core = env("RADIANCE_LOOP_CORE", "11-20");
        const auto dash = core.find('-');
        int last = 0;
        if (dash == std::string_view::npos || !parse_int(core.substr(0, dash), start) ||
            !parse_int(core.substr(dash + 1), last) || start < 0 || last < start ||
            last >= layers || last - start >= virtual_stride || layers > virtual_base)
            return "RADIANCE_LOOP_CORE must be a zero-based inclusive START-END range of at most 32 layers";
        end = last + 1;
        if (const char* value = std::getenv("RADIANCE_LOOP_DAMP"); value && *value) {
            char* rest = nullptr;
            damp = std::strtof(value, &rest);
            if (rest == value || *rest || !std::isfinite(damp) || damp < 0.0f || damp > 1.0f)
                return "RADIANCE_LOOP_DAMP must be a finite scalar in [0, 1]";
        }
        const auto mode = env("RADIANCE_LOOP_MODE", "block");
        if (mode != "block" && mode != "layer") return "RADIANCE_LOOP_MODE must be block or layer";
        per_layer = mode == "layer";
        const auto route = env("RADIANCE_LOOP_ROUTE", "fresh");
        if (route != "fresh" && route != "reuse") return "RADIANCE_LOOP_ROUTE must be fresh or reuse";
        reuse_routes = route == "reuse";
        const auto rule = env("RADIANCE_LOOP_ENGRAM", "anchor");
        if (rule == "every") engram = LoopEngram::every;
        else if (rule == "pass0") engram = LoopEngram::pass0;
        else if (rule != "anchor") return "RADIANCE_LOOP_ENGRAM must be anchor, pass0 or every";
        if (engram == LoopEngram::anchor)
            for (int l : engrams)
                if (contains(l) && l != start)
                    return "anchor requires every Engram in the core to be at its entry; use pass0 or every";
        return nullptr;
    }
};

struct LoopStep {
    int layer;
    int pass = 0;
    bool save_input = false;
    bool damp_output = false;
};

inline std::vector<LoopStep> loop_schedule(const LoopConfig& cfg, int layers) {
    std::vector<LoopStep> schedule;
    for (int l = 0; l < layers; ++l) {
        schedule.push_back({l});
        if (!cfg.boundary_after(l)) continue;
        const int start = cfg.per_layer ? l : cfg.start;
        for (int p = 1; p < cfg.passes; ++p)
            for (int i = start; i <= l; ++i)
                schedule.push_back({i, p, i == start, i == l});
    }
    return schedule;
}

// The stock planner assumes each op runs once in declaration order. Track the declared operands
// of the reused ops, including those in SDK helpers, and keep them out of the aliasing arena.
inline thread_local std::unordered_set<rad_buf>* loop_live_buffers = nullptr;

class LoopLiveScope {
public:
    explicit LoopLiveScope(std::unordered_set<rad_buf>* buffers)
        : previous_(loop_live_buffers) { loop_live_buffers = buffers; }
    ~LoopLiveScope() { loop_live_buffers = previous_; }
    LoopLiveScope(const LoopLiveScope&) = delete;
    LoopLiveScope& operator=(const LoopLiveScope&) = delete;

private:
    std::unordered_set<rad_buf>* previous_;
};

inline void track_loop_buffers(const rad_buf* buffers, int count) {
    if (!loop_live_buffers) return;
    for (int i = 0; i < count; ++i)
        if (buffers[i]) loop_live_buffers->insert(buffers[i]);
}

inline int loop_op_reads(RadBuilder* b, rad_op op, const rad_buf* buffers, int count) {
    track_loop_buffers(buffers, count);
    return rad_op_reads(b, op, buffers, count);
}

inline int loop_op_writes(RadBuilder* b, rad_op op, const rad_buf* buffers, int count) {
    track_loop_buffers(buffers, count);
    return rad_op_writes(b, op, buffers, count);
}

} // namespace hyv4flash
