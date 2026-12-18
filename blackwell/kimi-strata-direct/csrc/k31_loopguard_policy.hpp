// Kimi K3.1 LoopGuard, tool-safe policy (K31_LOOPGUARD_TOOL_SAFE).
//
// Header-only C++17, standard library only, no heap: every buffer is a fixed array inside the
// detector, so a detector can live in a std::vector element or on the stack and is trivially
// copyable. The engine patch kimi-strata-direct/patches/kimi-loopguard-tool-safe.patch adds this
// exact file to llama.cpp as common/k31-loopguard-policy.h; common/sampling.cpp and
// common/speculative.cpp call it only when K31_LOOPGUARD_TOOL_SAFE=1. Unset or "0" runs none of it
// and keeps the inherited rule; any other value (an empty one included) aborts the process the
// first time a sampler or drafter state is reset, before it decodes a token.
//
// The inherited rule (both files): after each token, take the last 48 bytes of a 3-4 KiB window of
// committed text and count its non-overlapping copies anywhere in that window; three or more trip
// Stage 1 (64-token hold) and a second trip in the request latches Stage 2 until the think block
// closes or the request ends. Parallel tool calls repeat 48-byte prefixes ("<|open|>call tool=",
// "<|tool_call_begin|>functions.read:", '{"path":"workspace/...') in every call, so three calls are
// enough to trip it, and the second trip disables drafting and the hot-route prior for the rest of
// the request. Labels: (C) the lead's live run measured this; (A) everything below is a proposed
// policy checked on host fixtures only.
//
// The tool-safe rule:
//  1. Contiguous exact periodicity. For every period p in [1, 1536] the detector keeps L[p], the
//     number of trailing bytes equal to the byte p positions earlier. A run of span L[p] + p bytes
//     is a back-to-back repetition of one p-byte unit: the zero-entropy limit of a degenerate loop.
//     Three calls that share a prefix but differ in their arguments are not periodic, so L[p] resets
//     at the first differing byte of every call.
//  2. Region-aware thresholds. Prose (think and answer text) trips when the span reaches
//     max(256, 2p + 48): the inherited "three copies of the last 48 bytes", but back to back.
//     Structured regions need a long span and many periods: tool sections 4096 B and 16 periods;
//     fenced code, Markdown tables and JSON 2048 B and 8 periods.
//  3. Identical calls. Inside a tool section, 8 consecutive calls with byte-identical name and
//     arguments (digits of the call header, i.e. the index, masked) trip: that is a tool loop.
//  4. Recovery. Stage 1 holds 64 tokens (the inherited window, with its repetition penalty). After the
//     hold it releases once the last 128 bytes hold no 64-byte echo of the previous 1536 bytes, and
//     escalates to Stage 2 if the text is still repeating at a tripping length. Stage 2 releases after
//     512 echo-free bytes instead of latching. A new trip within 2048 bytes of a release starts at Stage 2.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define K31_LG_RESTRICT __restrict__
#else
#define K31_LG_RESTRICT
#endif

namespace k31_loopguard {

// ---------------------------------------------------------------------------------------------
// Switch
// ---------------------------------------------------------------------------------------------
enum class mode : int { inherited = 0, tool_safe = 1, invalid = -1 };

// unset -> inherited, "0" -> inherited, "1" -> tool_safe, anything else (empty, " 1", "01", "true",
// "1\n") -> invalid.
inline mode parse_mode(const char * raw) noexcept {
    if (raw == nullptr) {
        return mode::inherited;
    }
    if (raw[0] == '0' && raw[1] == '\0') {
        return mode::inherited;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return mode::tool_safe;
    }
    return mode::invalid;
}

constexpr const char * k_env_name = "K31_LOOPGUARD_TOOL_SAFE";

// Read once per process (thread-safe static initialisation); an invalid value aborts.
inline bool tool_safe() {
    static const mode m = [] {
        const mode r = parse_mode(std::getenv(k_env_name));
        if (r == mode::invalid) {
            std::fprintf(stderr, "[K31-LoopGuard] FATAL: %s must be unset, 0 or 1; refusing to run a guessed policy\n",
                         k_env_name);
            std::fflush(stderr);
            std::abort();
        }
        if (r == mode::tool_safe) {
            std::fprintf(stderr, "[K31-LoopGuard] tool-safe policy ON (%s=1): periodic span + structured regions\n",
                         k_env_name);
        }
        return r;
    }();
    return m == mode::tool_safe;
}

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------
constexpr uint32_t k_max_period = 1536;  // longest loop unit tracked (bytes)
constexpr uint32_t k_ring       = 2048;  // power of two > k_max_period
constexpr uint32_t k_mark       = 64;    // marker tail, longer than the longest marker
static_assert((k_ring & (k_ring - 1)) == 0 && k_ring > k_max_period, "ring must be a power of two above the longest period");

enum region : uint8_t { r_prose = 0, r_tools = 1, r_code = 2, r_table = 3, r_json = 4, r_count = 5 };

inline const char * region_name(uint8_t r) noexcept {
    switch (r) {
        case r_prose: return "prose";
        case r_tools: return "tools";
        case r_code:  return "code";
        case r_table: return "table";
        case r_json:  return "json";
        default:      return "?";
    }
}

struct config {
    uint32_t max_period;          // <= k_max_period
    uint32_t prose_floor;         // prose: span >= max(prose_floor, 2p + prose_tail)
    uint32_t prose_tail;
    uint32_t struct_floor;        // code / table / json: span >= max(struct_floor, struct_reps * p)
    uint32_t struct_reps;
    uint32_t tools_floor;         // tool sections: span >= max(tools_floor, tools_reps * p)
    uint32_t tools_reps;
    uint32_t same_call_limit;     // consecutive identical calls that trip
    uint32_t hold_tokens;         // Stage 1 hold, as the inherited recovery window
    uint32_t echo_bytes;          // a run this long at any period counts as "still repeating"
    uint32_t clear_bytes;         // echo-free bytes needed to release Stage 1 at the end of its hold
    uint32_t stage2_clear_bytes;  // echo-free bytes needed to release Stage 2
    uint32_t rearm_bytes;         // a trip this close after a release starts at Stage 2
};

constexpr config default_config() noexcept {
    return config{ k_max_period, 256, 48, 2048, 8, 4096, 16, 8, 64, 64, 128, 512, 2048 };
}

// A configuration is usable only when every threshold is in range; the detector refuses others.
constexpr bool config_ok(const config & c) noexcept {
    return c.max_period >= 1 && c.max_period <= k_max_period && c.prose_floor >= 64 && c.prose_floor <= 65535 &&
           c.prose_tail >= 16 && c.prose_tail <= 1024 && c.struct_floor >= c.prose_floor && c.struct_floor <= 65535 &&
           c.struct_reps >= 3 && c.struct_reps <= 32 && c.tools_floor >= c.struct_floor && c.tools_floor <= 65535 &&
           c.tools_reps >= c.struct_reps && c.tools_reps <= 32 && c.same_call_limit >= 3 && c.same_call_limit <= 1024 &&
           c.hold_tokens >= 1 && c.hold_tokens <= 4096 && c.echo_bytes >= 16 && c.echo_bytes <= 65535 &&
           c.clear_bytes >= 1 && c.stage2_clear_bytes >= c.clear_bytes && c.rearm_bytes <= (1u << 30) &&
           // every threshold must be reachable by a saturating 16-bit run counter
           uint64_t(2) * c.max_period + c.prose_tail <= 65535 && uint64_t(c.struct_reps) * c.max_period <= 65535 &&
           uint64_t(c.tools_reps) * c.max_period <= 65535;
}

// ---------------------------------------------------------------------------------------------
// Markers (bytes of the detokenised stream; the special tokens' pieces are fed with special=true)
// ---------------------------------------------------------------------------------------------
enum marker_id : uint8_t {
    m_k3_tools_open, m_k3_tools_close, m_k3_call_open, m_k3_call_close, m_k3_sep,
    m_k2_section_open, m_k2_section_close, m_k2_call_open, m_k2_arg_begin, m_k2_call_close,
    m_xml_call_open, m_xml_call_close,
    m_msg_close, m_end_of_msg, m_im_end,
    m_count
};

struct marker {
    const char * text;
    uint8_t      len;
};

inline const marker & marker_at(uint8_t id) noexcept {
    static constexpr marker table[m_count] = {
        { "<|open|>tools<|sep|>", 20 },
        { "<|close|>tools<|sep|>", 21 },
        { "<|open|>call tool=\"", 19 },
        { "<|close|>call<|sep|>", 20 },
        { "<|sep|>", 7 },
        { "<|tool_calls_section_begin|>", 28 },
        { "<|tool_calls_section_end|>", 26 },
        { "<|tool_call_begin|>", 19 },
        { "<|tool_call_argument_begin|>", 28 },
        { "<|tool_call_end|>", 17 },
        { "<tool_call>", 11 },
        { "</tool_call>", 12 },
        { "<|close|>message<|sep|>", 23 },
        { "<|end_of_msg|>", 14 },
        { "<|im_end|>", 10 },
    };
    return table[id];
}

// ---------------------------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------------------------
enum event_kind : uint8_t { ev_none = 0, ev_trip = 1, ev_release = 2 };
enum reason_kind : uint8_t { why_none = 0, why_periodic = 1, why_same_call = 2, why_persist = 3 };

inline const char * reason_name(uint8_t r) noexcept {
    switch (r) {
        case why_periodic:  return "periodic";
        case why_same_call: return "identical-calls";
        case why_persist:   return "still-repeating-after-hold";
        default:            return "none";
    }
}

struct event {
    uint8_t  kind   = ev_none;
    uint8_t  stage  = 0;          // 1 or 2 for a trip, 0 otherwise
    uint8_t  reason = why_none;
    uint8_t  region = r_prose;
    uint32_t period = 0;          // loop unit in bytes (call length for identical calls)
    uint32_t span   = 0;          // repeated bytes behind the trip
};

class detector {
  public:
    detector() noexcept { reset(); }
    explicit detector(const config & c) noexcept { configure(c); }

    // Returns false (and keeps the defaults) for an out-of-range configuration.
    bool configure(const config & c) noexcept {
        if (!config_ok(c)) {
            cfg_ = default_config();
            reset();
            return false;
        }
        cfg_ = c;
        reset();
        return true;
    }

    // Start of a request: forget everything.
    void reset() noexcept {
        clear_window();
        std::memset(mark_, 0, sizeof(mark_));
        mark_n_         = 0;
        in_tools_       = false;
        tools_implicit_ = false;
        in_call_        = false;
        call_header_    = false;
        call_hash_      = 0;
        call_len_       = 0;
        last_call_hash_ = 0;
        last_call_len_  = 0;
        same_calls_     = 0;
        stage_          = 0;
        hold_left_      = 0;
        clean_          = 0;
        pos_            = 0;
        released_       = false;
        release_pos_    = 0;
        trips_          = 0;
        releases_       = 0;
    }

    // The host's committed text window was cleared (think block opened or closed): forget the
    // periodicity runs and the prose-level structures, keep the tool-section state and the marker tail
    // (the marker that caused the clear may still be completing).
    void clear_window() noexcept {
        std::memset(run_, 0, sizeof(run_));
        std::memset(hist_, 0, sizeof(hist_));
        n_valid_       = 0;
        in_code_       = false;
        line_table_    = false;
        line_decided_  = false;
        lead_spaces_   = 0;
        fence_char_    = 0;
        fence_ticks_   = 0;
        json_depth_    = 0;
        json_in_str_   = false;
        json_escape_   = false;
        prev_newline_  = true;
    }

    // The host released the alarm on its own (think block closed): a later trip within rearm_bytes
    // starts at Stage 2, as the inherited rule keeps its trip count across the close.
    void external_release() noexcept {
        if (stage_ != 0) {
            stage_     = 0;
            hold_left_ = 0;
            released_  = true;
            release_pos_ = pos_;
        }
    }

    // Feed the bytes of one committed token. At most one event per token.
    event feed(const char * piece, size_t len) noexcept {
        bool     trip_now   = false;
        uint8_t  why        = why_none;
        uint8_t  where      = r_prose;
        uint32_t period     = 0;
        uint32_t span       = 0;
        for (size_t i = 0; i < len; ++i) {
            const step s = push(static_cast<unsigned char>(piece[i]));
            if (s.echo) {
                clean_ = 0;
            } else if (clean_ < 0xFFFFFFFFu) {
                ++clean_;
            }
            if (s.trip && !trip_now) {
                trip_now = true;
                why      = s.why;
                where    = s.region;
                period   = s.period;
                span     = s.span;
            }
        }
        return advance(trip_now, why, where, period, span);
    }

    // State, for the host and the tests.
    int      stage() const noexcept { return stage_; }
    uint32_t hold_left() const noexcept { return hold_left_; }
    uint8_t  current_region() const noexcept { return region_now(); }
    bool     in_tools() const noexcept { return in_tools_; }
    bool     in_code() const noexcept { return in_code_; }
    uint32_t same_calls() const noexcept { return same_calls_; }
    uint32_t trips() const noexcept { return trips_; }
    uint32_t releases() const noexcept { return releases_; }
    uint64_t bytes() const noexcept { return pos_; }
    const config & cfg() const noexcept { return cfg_; }

  private:
    struct step {
        bool     trip   = false;
        bool     echo   = false;
        uint8_t  why    = why_none;
        uint8_t  region = r_prose;
        uint32_t period = 0;
        uint32_t span   = 0;
    };

    uint8_t region_now() const noexcept {
        if (in_tools_) return r_tools;
        if (in_code_) return r_code;
        if (line_table_) return r_table;
        if (json_depth_ > 0) return r_json;
        return r_prose;
    }

    bool mark_ends_with(uint8_t id) const noexcept {
        const marker & m = marker_at(id);
        if (mark_n_ < m.len) {
            return false;
        }
        for (uint32_t k = 0; k < m.len; ++k) {
            if (mark_[(mark_n_ - 1 - k) % k_mark] != static_cast<unsigned char>(m.text[m.len - 1 - k])) {
                return false;
            }
        }
        return true;
    }

    void reset_text_structures() noexcept {
        in_code_      = false;
        line_table_   = false;
        json_depth_   = 0;
        json_in_str_  = false;
        json_escape_  = false;
    }

    void enter_tools(bool implicit) noexcept {
        if (!in_tools_) {
            in_tools_       = true;
            tools_implicit_ = implicit;
            reset_text_structures();
        }
    }

    void leave_tools() noexcept {
        in_tools_       = false;
        tools_implicit_ = false;
        in_call_        = false;
        call_header_    = false;
        reset_text_structures();
    }

    void call_begin(bool has_header) noexcept {
        in_call_     = true;
        call_header_ = has_header;
        call_hash_   = 1469598103934665603ull;
        call_len_    = 0;
    }

    // returns true when this call completes a run of identical calls long enough to trip
    bool call_end() noexcept {
        if (!in_call_) {
            return false;
        }
        in_call_     = false;
        call_header_ = false;
        if (same_calls_ > 0 && call_hash_ == last_call_hash_ && call_len_ == last_call_len_) {
            ++same_calls_;
        } else {
            same_calls_ = 1;
        }
        last_call_hash_ = call_hash_;
        last_call_len_  = call_len_;
        return same_calls_ >= cfg_.same_call_limit;
    }

    // markers end with '>' or '"'; returns true if an identical-call run tripped
    bool on_marker_byte() noexcept {
        if (mark_ends_with(m_k3_tools_open) || mark_ends_with(m_k2_section_open)) {
            enter_tools(false);
            return false;
        }
        if (mark_ends_with(m_k3_tools_close) || mark_ends_with(m_k2_section_close) || mark_ends_with(m_msg_close) ||
            mark_ends_with(m_end_of_msg) || mark_ends_with(m_im_end)) {
            leave_tools();
            return false;
        }
        if (mark_ends_with(m_k3_call_open)) {
            enter_tools(true);
            call_begin(true);
            return false;
        }
        if (mark_ends_with(m_k2_call_open)) {
            enter_tools(true);
            call_begin(true);
            return false;
        }
        if (mark_ends_with(m_xml_call_open)) {
            enter_tools(true);
            call_begin(false);
            return false;
        }
        if (mark_ends_with(m_k3_call_close) || mark_ends_with(m_k2_call_close) || mark_ends_with(m_xml_call_close)) {
            return call_end();
        }
        if (call_header_ && (mark_ends_with(m_k3_sep) || mark_ends_with(m_k2_arg_begin))) {
            call_header_ = false;
        }
        return false;
    }

    void track_text(unsigned char b) noexcept {
        if (in_tools_) {
            return;  // tool sections are one structured region; their contents do not open others
        }
        // line lead: Markdown tables and code fences are decided by the first bytes of a line
        if (!line_decided_) {
            if (b == ' ' && lead_spaces_ < 3) {
                ++lead_spaces_;
            } else if (b != '\n') {
                line_decided_ = true;
                line_table_   = (b == '|');
                if (b == '`' || b == '~') {
                    fence_char_  = b;
                    fence_ticks_ = 1;
                } else {
                    fence_ticks_ = 0;
                }
            }
        } else if (fence_ticks_ > 0) {
            if (b == fence_char_) {
                if (++fence_ticks_ == 3) {
                    in_code_     = !in_code_;
                    json_depth_  = 0;
                    json_in_str_ = false;
                    fence_ticks_ = 0;
                }
            } else {
                fence_ticks_ = 0;
            }
        }
        // JSON outside fences: bracket depth with string awareness; a blank line ends it
        if (!in_code_) {
            if (json_depth_ > 0 && json_in_str_) {
                if (json_escape_) {
                    json_escape_ = false;
                } else if (b == '\\') {
                    json_escape_ = true;
                } else if (b == '"') {
                    json_in_str_ = false;
                } else if (b == '\n') {
                    json_in_str_ = false;  // JSON strings hold no raw newline: this was prose
                }
            } else if (b == '{' || b == '[') {
                if (json_depth_ < 32) {
                    ++json_depth_;
                }
            } else if ((b == '}' || b == ']') && json_depth_ > 0) {
                --json_depth_;
            } else if (b == '"' && json_depth_ > 0) {
                json_in_str_ = true;
            }
        }
        if (b == '\n') {
            if (prev_newline_) {
                json_depth_  = 0;
                json_in_str_ = false;
            }
            prev_newline_ = true;
            line_decided_ = false;
            lead_spaces_  = 0;
            fence_ticks_  = 0;
            // line_table_ keeps its value until the next line's first byte decides it
        } else {
            prev_newline_ = false;
        }
    }

    step push(unsigned char b) noexcept {
        step s;
        // marker tail and structure
        mark_[mark_n_ % k_mark] = b;
        ++mark_n_;
        if (in_call_) {
            const bool masked = call_header_ && b >= '0' && b <= '9';
            if (!masked) {
                call_hash_ = (call_hash_ ^ b) * 1099511628211ull;
                ++call_len_;
            }
        }
        bool same_call_trip = false;
        if (b == '>' || b == '"') {
            same_call_trip = on_marker_byte();
        }
        track_text(b);
        const uint8_t r = region_now();
        s.region        = r;

        // periodicity runs. hist_ is written backwards and holds every byte twice (at i and i + k_ring),
        // so the byte p positions before the current one is hb[p], read forwards with no wrap: the loop
        // below has no early exit and vectorises.
        const uint32_t pmax = n_valid_ < cfg_.max_period ? static_cast<uint32_t>(n_valid_) : cfg_.max_period;
        const uint32_t cur  = (k_ring - 1) - static_cast<uint32_t>(pos_ & (k_ring - 1));
        // need(p) on L[p] = max(floor - p, mul * p + add) (span = L[p] + p)
        uint32_t floor_b, mul, add;
        if (r == r_prose) {
            floor_b = cfg_.prose_floor; mul = 1; add = cfg_.prose_tail;
        } else if (r == r_tools) {
            floor_b = cfg_.tools_floor; mul = cfg_.tools_reps - 1; add = 0;
        } else {
            floor_b = cfg_.struct_floor; mul = cfg_.struct_reps - 1; add = 0;
        }
        const unsigned char * K31_LG_RESTRICT hb = hist_ + cur;
        uint16_t * K31_LG_RESTRICT            rn = run_;
        uint32_t best_run = 0;
        uint32_t any_trip = 0;
        for (uint32_t p = 1; p <= pmax; ++p) {
            const uint32_t eq   = hb[p] == b;
            const uint32_t prev = rn[p];
            const uint32_t L    = (prev + (prev < 0xFFFFu)) * eq;  // grows on a match, else 0; saturates
            rn[p]               = static_cast<uint16_t>(L);
            best_run            = L > best_run ? L : best_run;
            const uint32_t f    = floor_b > p ? floor_b - p : 0u;
            const uint32_t g    = mul * p + add;
            any_trip |= static_cast<uint32_t>(L >= (f > g ? f : g));
        }
        if (any_trip) {  // rare: find the smallest tripping period for the report
            for (uint32_t p = 1; p <= pmax; ++p) {
                const uint32_t L = run_[p];
                const uint32_t f = floor_b > p ? floor_b - p : 0u;
                const uint32_t g = mul * p + add;
                if (L >= (f > g ? f : g)) {
                    s.trip   = true;
                    s.why    = why_periodic;
                    s.period = p;
                    s.span   = L + p;
                    break;
                }
            }
        }
        hist_[cur]          = b;
        hist_[cur + k_ring] = b;
        ++pos_;
        if (n_valid_ < k_ring) {
            ++n_valid_;
        }
        s.echo = best_run >= cfg_.echo_bytes;
        if (same_call_trip && !s.trip) {
            s.trip   = true;
            s.why    = why_same_call;
            s.region = r_tools;
            s.period = last_call_len_;
            s.span   = last_call_len_ * same_calls_;
        }
        return s;
    }

    event advance(bool trip_now, uint8_t why, uint8_t where, uint32_t period, uint32_t span) noexcept {
        event ev;
        if (stage_ == 0) {
            if (trip_now) {
                const bool recent = released_ && (pos_ - release_pos_) <= cfg_.rearm_bytes;
                stage_     = recent ? 2 : 1;
                hold_left_ = stage_ == 1 ? cfg_.hold_tokens : 0;
                clean_     = 0;
                ++trips_;
                ev.kind   = ev_trip;
                ev.stage  = static_cast<uint8_t>(stage_);
                ev.reason = why;
                ev.region = where;
                ev.period = period;
                ev.span   = span;
            }
            return ev;
        }
        if (stage_ == 1) {
            if (hold_left_ > 0) {
                --hold_left_;
                return ev;
            }
            // hold over: release once the output has left the repetition, escalate if it is still
            // repeating at a tripping length, otherwise wait
            if (clean_ >= cfg_.clear_bytes) {
                return release();
            }
            if (trip_now) {
                stage_ = 2;
                ++trips_;
                ev.kind   = ev_trip;
                ev.stage  = 2;
                ev.reason = why_persist;
                ev.region = where;
                ev.period = period;
                ev.span   = span;
            }
            return ev;
        }
        if (clean_ >= cfg_.stage2_clear_bytes) {
            return release();
        }
        return ev;
    }

    event release() noexcept {
        event ev;
        ev.kind      = ev_release;
        stage_       = 0;
        hold_left_   = 0;
        released_    = true;
        release_pos_ = pos_;
        ++releases_;
        return ev;
    }

    config        cfg_ = default_config();
    // periodicity
    uint16_t      run_[k_max_period + 1];
    unsigned char hist_[2 * k_ring];
    uint64_t      n_valid_ = 0;
    uint64_t      pos_     = 0;
    // markers and structure
    unsigned char mark_[k_mark];
    uint64_t      mark_n_         = 0;
    bool          in_tools_       = false;
    bool          tools_implicit_ = false;
    bool          in_call_        = false;
    bool          call_header_    = false;
    uint64_t      call_hash_      = 0;
    uint32_t      call_len_       = 0;
    uint64_t      last_call_hash_ = 0;
    uint32_t      last_call_len_  = 0;
    uint32_t      same_calls_     = 0;
    bool          in_code_        = false;
    bool          line_table_     = false;
    bool          line_decided_   = false;
    uint8_t       lead_spaces_    = 0;
    unsigned char fence_char_     = 0;
    uint8_t       fence_ticks_    = 0;
    uint8_t       json_depth_     = 0;
    bool          json_in_str_    = false;
    bool          json_escape_    = false;
    bool          prev_newline_   = true;
    // alarm
    int           stage_       = 0;
    uint32_t      hold_left_   = 0;
    uint32_t      clean_       = 0;
    bool          released_    = false;
    uint64_t      release_pos_ = 0;
    uint32_t      trips_       = 0;
    uint32_t      releases_    = 0;
};

}  // namespace k31_loopguard
