// Kimi K3.1 multi-turn prompt prefix reuse policy for llama-server (K31_KDA_PREFIX_CACHE_FIX).
//
// Header-only C++17, no dependency beyond the standard library. The engine patch
// kimi-strata-direct/patches/kimi-kda-prefix-cache.patch adds this exact file to the server as
// tools/server/k31-prefix-cache-policy.h, and server-context.cpp calls it only when
// K31_KDA_PREFIX_CACHE_FIX=1 (or K31_KDA_PREFIX_CACHE_DIAG=1 for the log line alone). With
// neither switch set, no function here runs and the server behaves as before.
//
// Why it exists (see review/kimi-kda-prefix-cache-fix/README.md):
//   the engine chain's phase-policy patch sets n_past = 0 for every request unless the disk
//   anchor fingerprint is exported, and the launcher exports it only with K31_ANCHOR_REUSE=1
//   (default 0). Every multi-turn tool call therefore re-prefills from token 0.
//
// What the fix keeps exact:
//   1. Only prompt tokens computed by the prefill path are reused (k31_prompt_prefix). Tokens the
//      model generated were computed by the decode/verify path (Matryoshka stripes, drafts) and
//      are always re-prefilled.
//   2. Reuse is cut on a grid G (default n_ubatch). In fix mode prompt batches start and stop only
//      on the grid (plus the final tail), and checkpoints are taken only on the grid. Every ubatch
//      that produced a reused state therefore has the same start, end and length as in a
//      prefill of the same tokens from token 0, so the reused bytes are the bytes that prefill
//      would have produced (given a deterministic engine; label B).
//   3. A restored checkpoint is the byte image saved at that grid point; VERIFY=1 re-reads the
//      state after the restore and compares every byte.
//   4. Checkpoint RAM is capped by a byte budget, evicting the oldest first, before allocating.
//
// Labels: (A) proposed policy, (B) engine arithmetic read from source at llama.cpp b80ec40d plus
// the launcher's patch chain, not checked against the installed binary, (C) measured: none.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace k31pc {

// Exact bytes of one Kimi K3.1 target checkpoint (partial state = recurrent rows only), label B:
// 69 KDA layers x 4 B x [3*96*128*(3+8) conv+replay window + 96*128*128 state + 4*96*128*8 replay inputs].
constexpr int64_t kKdaLayers = 69;
constexpr int64_t kKdaHeads = 96;
constexpr int64_t kKdaHeadDim = 128;
constexpr int64_t kConvTail = 3;      // d_conv - 1
constexpr int64_t kPending = 8;       // n_rs_seq + 1, n_rs_seq = DSpark --spec-draft-n-max 7
constexpr int64_t kLayerElems = 3 * kKdaHeads * kKdaHeadDim * (kConvTail + kPending) +
                                kKdaHeads * kKdaHeadDim * kKdaHeadDim +
                                4 * kKdaHeads * kKdaHeadDim * kPending;
constexpr int64_t kLayerBytes = 4 * kLayerElems;
constexpr int64_t kCheckpointPayloadBytes = kKdaLayers * kLayerBytes;
static_assert(kLayerBytes == 9486336, "KDA layer row bytes");
static_assert(kCheckpointPayloadBytes == 654557184, "Kimi checkpoint payload bytes");

constexpr int64_t kMiB = 1048576;
constexpr int64_t kDefaultBudgetMiB = 5120;  // 8 checkpoints of 624.234375 MiB fit, 9 do not
constexpr int64_t kMaxBudgetMiB = 1048576;
constexpr int32_t kMaxGrid = 1 << 20;
constexpr int64_t kRamFloorMiB = 19 * 1024;

// Strict canonical ASCII decimal: digits only, no sign, no space, no leading zero, at most 18 digits.
inline bool parse_decimal(const char * s, int64_t lo, int64_t hi, int64_t & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    if (s[0] == '0' && s[1] != '\0') {
        return false;
    }
    int64_t v = 0;
    int n = 0;
    for (const char * p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || ++n > 18) {
            return false;
        }
        v = v * 10 + (*p - '0');
    }
    if (v < lo || v > hi) {
        return false;
    }
    out = v;
    return true;
}

// A switch is unset, "0" or "1"; anything else is an error.
inline bool parse_switch(const char * s, bool & out) {
    if (s == nullptr) {
        out = false;
        return true;
    }
    if (s[0] != '\0' && s[1] == '\0' && (s[0] == '0' || s[0] == '1')) {
        out = s[0] == '1';
        return true;
    }
    return false;
}

struct env_values {
    const char * fix = nullptr;     // K31_KDA_PREFIX_CACHE_FIX
    const char * diag = nullptr;    // K31_KDA_PREFIX_CACHE_DIAG
    const char * verify = nullptr;  // K31_KDA_PREFIX_CACHE_VERIFY
    const char * grid = nullptr;    // K31_KDA_PREFIX_GRID
    const char * budget = nullptr;  // K31_KDA_PREFIX_CKPT_MAX_MIB
    const char * floor = nullptr;   // K31_KDA_PREFIX_RAM_FLOOR_MIB
};

struct server_shape {
    int32_t n_parallel = 0;
    int32_t n_batch = 0;
    int32_t n_ubatch = 0;
    int32_t n_ctx_checkpoints = 0;
    bool strata_active = false;      // K31_STRATA_MOE=1, which maintains k31_prompt_prefix
    bool memory_needs_checkpoints = false;  // seq_rm type FULL or RS (hybrid / recurrent)
};

struct config {
    bool fix = false;
    bool diag = false;
    bool verify = false;
    int32_t grid = 0;
    int64_t budget_bytes = 0;
    int64_t floor_bytes = 0;
};

// Validate everything before the server starts. Returns an empty string on success, otherwise
// the reason; the caller refuses to start. With fix and diag both off nothing else is read.
inline std::string configure(const env_values & env, const server_shape & shape, config & out) {
    config c;
    if (!parse_switch(env.fix, c.fix)) {
        return "K31_KDA_PREFIX_CACHE_FIX must be 0 or 1";
    }
    if (!parse_switch(env.diag, c.diag)) {
        return "K31_KDA_PREFIX_CACHE_DIAG must be 0 or 1";
    }
    if (!parse_switch(env.verify, c.verify)) {
        return "K31_KDA_PREFIX_CACHE_VERIFY must be 0 or 1";
    }
    if (!c.fix) {
        if (c.verify || env.grid != nullptr || env.budget != nullptr || env.floor != nullptr) {
            return "K31_KDA_PREFIX_CACHE_VERIFY, K31_KDA_PREFIX_GRID, K31_KDA_PREFIX_CKPT_MAX_MIB and K31_KDA_PREFIX_RAM_FLOOR_MIB need K31_KDA_PREFIX_CACHE_FIX=1";
        }
        out = c;
        return "";
    }
    c.diag = true;  // the fix always logs its decisions
    if (!shape.strata_active) {
        return "K31_KDA_PREFIX_CACHE_FIX=1 needs K31_STRATA_MOE=1 (it tracks the prefill-computed prefix)";
    }
    if (shape.n_parallel != 1) {
        return "K31_KDA_PREFIX_CACHE_FIX=1 needs -np 1: with several slots the ubatch partition depends on the other slots";
    }
    if (!shape.memory_needs_checkpoints) {
        return "K31_KDA_PREFIX_CACHE_FIX=1 is for hybrid/recurrent memory (seq_rm type FULL or RS)";
    }
    if (shape.n_ctx_checkpoints <= 0) {
        return "K31_KDA_PREFIX_CACHE_FIX=1 needs --ctx-checkpoints > 0";
    }
    if (shape.n_ubatch <= 0 || shape.n_batch <= 0) {
        return "invalid batch sizes";
    }
    int64_t grid = shape.n_ubatch;
    if (env.grid != nullptr && !parse_decimal(env.grid, 1, kMaxGrid, grid)) {
        return "K31_KDA_PREFIX_GRID must be a canonical decimal in [1, 1048576]";
    }
    if (grid % shape.n_ubatch != 0) {
        return "K31_KDA_PREFIX_GRID must be a multiple of -ub";
    }
    if (shape.n_batch % grid != 0) {
        return "-b must be a multiple of K31_KDA_PREFIX_GRID";
    }
    int64_t budget_mib = kDefaultBudgetMiB;
    if (env.budget != nullptr && !parse_decimal(env.budget, 1, kMaxBudgetMiB, budget_mib)) {
        return "K31_KDA_PREFIX_CKPT_MAX_MIB must be a canonical decimal in [1, 1048576]";
    }
    int64_t floor_mib = kRamFloorMiB;
    if (env.floor != nullptr && !parse_decimal(env.floor, 0, kMaxBudgetMiB, floor_mib)) {
        return "K31_KDA_PREFIX_RAM_FLOOR_MIB must be a canonical decimal in [0, 1048576]";
    }
    c.grid = static_cast<int32_t>(grid);
    c.budget_bytes = budget_mib * kMiB;
    c.floor_bytes = floor_mib * kMiB;
    out = c;
    return "";
}

// Host RAM floor: the checkpoint budget may only be granted while MemAvailable stays at or above
// the floor after it (default 19 GiB, which the box keeps free for the desktop). Checked once at
// start-up, before any checkpoint exists. K31_KDA_PREFIX_RAM_FLOOR_MIB changes it (tests on small hosts).

// MemAvailable of /proc/meminfo in bytes, or -1 if the line is missing or malformed.
inline int64_t parse_meminfo_available(const std::string & text) {
    const std::string key = "MemAvailable:";
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) {
            end = text.size();
        }
        if (text.compare(at, key.size(), key) == 0) {
            size_t p = at + key.size();
            while (p < end && text[p] == ' ') {
                ++p;
            }
            const size_t q = text.find(' ', p);
            if (q == std::string::npos || q >= end || text.compare(q, end - q, " kB") != 0) {
                return -1;
            }
            const std::string digits = text.substr(p, q - p);
            int64_t kb = 0;
            if (!parse_decimal(digits.c_str(), 0, INT64_C(1) << 40, kb)) {
                return -1;
            }
            return kb * 1024;
        }
        at = end + 1;
    }
    return -1;
}

// Empty string if the budget fits above the floor, else the reason.
inline std::string check_ram_floor(int64_t mem_available_bytes, int64_t budget_bytes, int64_t floor_bytes) {
    if (mem_available_bytes < 0) {
        return "cannot read MemAvailable from /proc/meminfo";
    }
    if (mem_available_bytes - budget_bytes < floor_bytes) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "MemAvailable %lld MiB minus the checkpoint budget %lld MiB is below the %lld MiB floor",
                      static_cast<long long>(mem_available_bytes / kMiB), static_cast<long long>(budget_bytes / kMiB),
                      static_cast<long long>(floor_bytes / kMiB));
        return buf;
    }
    return "";
}

// Tokens of the cached prompt the new request may reuse before checkpoints are consulted:
// the common prefix, capped at the prefill-computed prefix, rounded down to the grid.
inline int32_t request_prefix(int32_t lcp, int32_t prefill_prefix, int32_t grid) {
    int32_t n = lcp < prefill_prefix ? lcp : prefill_prefix;
    if (n <= 0 || grid <= 0) {
        return 0;
    }
    return n - n % grid;
}

// The largest grid point strictly below the prompt length (0 if none): the last checkpoint
// position, and the place where the prompt batch is broken so that the tail starts on the grid.
inline int32_t last_grid_below(int32_t n_prompt, int32_t grid) {
    if (n_prompt <= 1 || grid <= 0) {
        return 0;
    }
    const int32_t m = n_prompt - 1;
    return m - m % grid;
}

// Break the prompt batch after the token that brings the slot to n_tokens.
inline bool break_batch_at(int32_t n_tokens, int32_t n_prompt, int32_t grid) {
    const int32_t g = last_grid_below(n_prompt, grid);
    return g > 0 && n_tokens == g;
}

// Checkpoint before decoding the batch that starts at n_start. has_last / last_n_tokens describe
// the newest existing checkpoint of the slot.
inline bool want_checkpoint(int32_t n_start, int32_t n_prompt, int32_t grid, bool has_last, int64_t last_n_tokens,
                            int32_t min_step) {
    if (grid <= 0 || n_start <= 0 || n_start % grid != 0 || n_start >= n_prompt) {
        return false;
    }
    if (n_start == last_grid_below(n_prompt, grid)) {
        return true;
    }
    return !has_last || n_start >= last_n_tokens + min_step;
}

// How many of the oldest checkpoints must go so that a new one of new_bytes fits the budget,
// with the eviction done before the new state is allocated. Returns -1 when the new checkpoint
// alone exceeds the budget (it is then not taken).
inline int evict_before_save(const std::vector<int64_t> & sizes_oldest_first, int64_t new_bytes, int64_t budget) {
    if (new_bytes > budget) {
        return -1;
    }
    int64_t total = 0;
    for (int64_t s : sizes_oldest_first) {
        total += s;
    }
    int n = 0;
    while (n < static_cast<int>(sizes_oldest_first.size()) && total + new_bytes > budget) {
        total -= sizes_oldest_first[static_cast<size_t>(n)];
        ++n;
    }
    return n;
}

// One-line request record. kimi-diagnose-prefix-cache.py parses exactly this format.
struct request_record {
    int32_t n_prompt = 0;        // tokens of the new prompt
    int32_t n_cached = 0;        // tokens held by the slot before the request
    int32_t lcp = 0;             // common prefix with the slot's tokens
    int32_t prefill_prefix = 0;  // k31_prompt_prefix: tokens computed by prefill
    int32_t grid = 0;            // 0 when the fix is off
    int32_t n_past_req = 0;      // prefix asked of the memory after cap and grid (0 under the old gate)
    int32_t n_past = 0;          // tokens actually kept
    int64_t ckpt_n_tokens = -1;  // restored checkpoint, -1 if none
    int64_t ckpt_bytes = 0;
    const char * result = "miss";  // hit-live | hit-ckpt | miss
    const char * reason = "";      // why, for a miss or a partial hit
};

inline std::string format_request(const request_record & r) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "k31-prefix-cache: request n_prompt=%d n_cached=%d lcp=%d prefill_prefix=%d grid=%d n_past_req=%d "
                  "n_past=%d reprefill=%d ckpt_n_tokens=%lld ckpt_bytes=%lld result=%s reason=%s",
                  r.n_prompt, r.n_cached, r.lcp, r.prefill_prefix, r.grid, r.n_past_req, r.n_past,
                  r.n_prompt - r.n_past, static_cast<long long>(r.ckpt_n_tokens), static_cast<long long>(r.ckpt_bytes),
                  r.result, r.reason[0] ? r.reason : "-");
    return buf;
}

inline std::string format_save(int64_t n_tokens, int64_t bytes, int64_t total_bytes, int64_t budget_bytes, int count,
                               int evicted) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "k31-prefix-cache: save n_tokens=%lld bytes=%lld total=%lld budget=%lld count=%d evicted=%d",
                  static_cast<long long>(n_tokens), static_cast<long long>(bytes), static_cast<long long>(total_bytes),
                  static_cast<long long>(budget_bytes), count, evicted);
    return buf;
}

}  // namespace k31pc
