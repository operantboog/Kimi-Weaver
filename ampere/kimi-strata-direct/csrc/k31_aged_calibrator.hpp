// Kimi K3.1 aged draft-length calibrator (K31_SPEC_AGED_CALIB).
//
// Header-only C++17 (also C++20), standard library only, no heap: the calibrator is a fixed block
// of plain arrays that can live inside the drafter. The engine patch
// kimi-strata-direct/patches/kimi-spec-aged-calibrator.patch adds this exact file to llama.cpp as
// common/k31-aged-calibrator.h. common/speculative.cpp and common/sampling.cpp use it only when
// K31_SPEC_AGED_CALIB=1. Unset or "0" runs none of it and keeps the inherited calibrator; any other
// value (an empty one included) stops the drafter at start-up.
//
// What it replaces. The DSpark drafter's online calibrator (LLAMA_DSPARK_ONLINE_CAL=1) turns the
// draft head's per-slot confidence into a survival estimate per (phase, position, decile of the
// raw survival) and picks the draft length k in {0, 2, 4, 6} that maximises the expected committed
// tokens per unit of verify cost. Its table is a pair of non-aging 64-bit counters per bin, fed a
// binary label (accepted or not) and smoothed with Laplace (a + 1) / (n + 2). After a long turn the
// counters hold thousands of labels, so a change of regime (think to answer, prose to code, a tool
// call) moves the estimate by a fraction of a percent per step and k stays where it was.
//
// The aged rule (draft-length selection only: it never changes a logit, a probability or a draw):
//  1. Rao-Blackwellised feedback. When the target verified the draft by rejection sampling it knew
//     a_j = min(1, p_tgt(x_j) / q_dft(x_j)) for every position it reached: the probability that the
//     coin at j accepts. The label for "survived through position j" is 1{all coins before j
//     accepted} * a_j instead of 1{all coins up to j accepted}: the same mean, without the variance
//     of the last coin. Positions after the first rejection get 0, as before. A greedy step (no
//     draft distribution, or a replayed or synthetic step) has no ratios and keeps the {0, 1}
//     label.
//  2. Aging. Every bin keeps a weight W and a sum S, both multiplied by 2^(-dt / 128), where dt is
//     the number of tokens committed since the bin was last touched. A label 128 tokens old counts
//     half, one 1024 tokens old 1/256. The clock counts committed tokens, steps without a draft
//     included (tick).
//  3. Shrinkage toward a capped prior. Every (phase, position) also keeps an aged global W, S over
//     all its deciles. The global mean is shrunk toward the head's own raw survival with weight 1,
//     and a bin's estimate is (S_bin + w * m_global) / (W_bin + w) with w = min(kPriorCap, W_global
//     + 1). A bin with no labels returns the global mean, and one with no global labels returns the
//     raw survival, as the inherited table backs off to the head. The cap (32 here, accepted range
//     32 to 64) keeps the prior from outweighing a bin's own recent labels, so that k can move
//     within one turn.
//
// Labels: (A) proposed rule, checked on synthetic replays only; (B) the inherited calibrator, read
// from common/speculative.cpp; (C) measured device evidence: none.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace k31_aged_calib {

constexpr const char* kEnv = "K31_SPEC_AGED_CALIB";
constexpr int kPhases = 2;                    // 0 answer, 1 think
constexpr int kPositions = 8;                 // draft rows the prediction can carry
constexpr int kDeciles = 10;
constexpr double kHalfLifeTokens = 128.0;
constexpr double kPriorCap = 32.0;
constexpr double kHeadWeight = 1.0;
static_assert(kPriorCap >= 32.0 && kPriorCap <= 64.0, "the prior weight cap must stay in [32, 64]");

enum class Status : uint8_t { kOff, kOn, kRefused };

// Unset or "0": off. "1": on. Anything else, an empty value included: refused.
inline Status parse(const char* v) noexcept {
    if (v == nullptr || std::strcmp(v, "0") == 0) return Status::kOff;
    if (std::strcmp(v, "1") == 0) return Status::kOn;
    return Status::kRefused;
}

// The process's switch, read once.
inline Status status() noexcept {
    static const Status s = parse(std::getenv(kEnv));
    return s;
}

// Aged weight and sum, both as of the clock `at`.
struct Cell {
    double w = 0.0;
    double s = 0.0;
    uint64_t at = 0;

    static double decay(uint64_t from, uint64_t to) noexcept {
        return to > from ? std::exp2(-double(to - from) / kHalfLifeTokens) : 1.0;
    }
    void read(uint64_t now, double* w_out, double* s_out) const noexcept {
        const double d = decay(at, now);
        *w_out = w * d;
        *s_out = s * d;
    }
    void add(uint64_t now, double label) noexcept {
        const double d = decay(at, now);
        w = w * d + 1.0;
        s = s * d + label;
        at = now;
    }
};

// The verifier's acceptance probabilities for one draft, keyed by the draft's buffer so that a
// note can never be read for another draft. One per thread: the server verifies and observes a
// slot on the same thread, one slot after another.
struct RatioNote {
    const void* key = nullptr;
    uint32_t size = 0;      // draft length
    uint32_t n = 0;         // ratios written: the positions the verifier reached
    float a[kPositions] = {};
};

inline RatioNote& note() noexcept {
    thread_local RatioNote r;
    return r;
}

// The verifier starts a draft of `size` tokens held at `key`.
inline void note_begin(const void* key, size_t size) noexcept {
    RatioNote& r = note();
    r.key = key;
    r.size = uint32_t(size);
    r.n = 0;
}

// The verifier reached position i with target probability p and draft probability q.
inline void note_ratio(size_t i, float p, float q) noexcept {
    RatioNote& r = note();
    if (i != r.n || i >= size_t(kPositions)) { r.key = nullptr; return; }
    const float a = q > 0.0f && p >= 0.0f ? (p >= q ? 1.0f : p / q) : 0.0f;
    r.a[i] = std::isfinite(a) ? a : 0.0f;
    r.n = uint32_t(i + 1);
}

// Takes the note for the draft at `key` of `size` tokens with `accepted` tokens accepted, and
// clears it. True only when the verifier reached every position up to the first rejection.
inline bool take(const void* key, size_t size, size_t accepted, float* out) noexcept {
    RatioNote& r = note();
    const bool ok = key != nullptr && r.key == key && r.size == size && accepted <= size &&
                    r.n == uint32_t(accepted < size ? accepted + 1 : size);
    if (ok)
        for (uint32_t i = 0; i < r.n; ++i) out[i] = r.a[i];
    r.key = nullptr;
    r.n = 0;
    return ok;
}

struct Calibrator {
    Cell bin[kPhases][kPositions][kDeciles];
    Cell global[kPhases][kPositions];
    uint64_t clock = 0;                // tokens committed so far
    uint64_t steps = 0;
    uint64_t rb_steps = 0;             // steps fed Rao-Blackwellised labels
    uint64_t binary_steps = 0;         // steps fed {0, 1} labels

    // Survival through `pos` for a draft whose raw survival there is `raw` (decile `dec`).
    float estimate(int phase, int pos, int dec, float raw) const noexcept {
        if (phase < 0 || phase >= kPhases || pos < 0 || pos >= kPositions || dec < 0 || dec >= kDeciles ||
            !(raw >= 0.0f && raw <= 1.0f))
            return raw;
        double wg, sg, wb, sb;
        global[phase][pos].read(clock, &wg, &sg);
        bin[phase][pos][dec].read(clock, &wb, &sb);
        const double mg = (sg + kHeadWeight * double(raw)) / (wg + kHeadWeight);
        const double w = wg + kHeadWeight < kPriorCap ? wg + kHeadWeight : kPriorCap;
        const double e = (sb + w * mg) / (wb + w);
        return float(e < 0.0 ? 0.0 : e > 1.0 ? 1.0 : e);
    }

    // A step with no draft still commits one token: time moves for the aging.
    void tick(uint64_t tokens) noexcept { clock += tokens; }

    // One verified draft: `tried` positions with raw deciles `dec`, `accepted` accepted, and the
    // verifier's acceptance probabilities `a` for positions 0..min(accepted, tried - 1), or null
    // for a greedy step. Then the clock moves by the accepted + 1 committed tokens.
    void observe(int phase, const uint8_t* dec, size_t tried, size_t accepted, const float* a) noexcept {
        if (phase < 0 || phase >= kPhases || dec == nullptr || accepted > tried) return;
        if (tried > size_t(kPositions)) tried = size_t(kPositions);
        for (size_t pos = 0; pos < tried; ++pos) {
            const int d = dec[pos] < kDeciles ? dec[pos] : kDeciles - 1;
            double label;
            if (a != nullptr) label = pos <= accepted ? double(a[pos]) : 0.0;
            else label = pos < accepted ? 1.0 : 0.0;
            bin[phase][pos][d].add(clock, label);
            global[phase][pos].add(clock, label);
        }
        ++steps;
        ++(a != nullptr ? rb_steps : binary_steps);
        clock += uint64_t(accepted) + 1;
    }
};

}  // namespace k31_aged_calib
