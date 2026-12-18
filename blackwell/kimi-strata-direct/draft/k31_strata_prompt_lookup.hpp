#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace k31_strata_order8 {

// Token tuples are compared directly. The result is one contiguous earlier
// prompt span, bounded by the prompt end and the first control token.
class PromptLookup {
public:
    template<class IsText>
    void prepare(const std::vector<int32_t>& prompt, const IsText& is_text) {
        prompt_ = prompt;
        valid_.clear();
        valid_.reserve(prompt.size());
        for (int32_t token : prompt) valid_.push_back(is_text(token));
        entries_.clear();
        if (prompt.size() <= match_min) return;
        entries_.reserve(prompt.size() - match_min);
        for (size_t end = match_min; end < prompt.size(); ++end) {
            if (!valid_[end - 3] || !valid_[end - 2] || !valid_[end - 1] || !valid_[end]) continue;
            entries_.push_back({{prompt[end - 3], prompt[end - 2], prompt[end - 1]}, end});
        }
        std::sort(entries_.begin(), entries_.end(), [](const auto& a, const auto& b) {
            return a.key != b.key ? a.key < b.key : a.end < b.end;
        });
    }

    template<class IsText>
    std::vector<int32_t> propose(const std::vector<int32_t>& committed, int32_t anchor,
                                 int maximum, int minimum, const IsText& is_text) const {
        const int cap = std::clamp(maximum, 0, 6) & ~1;
        if (cap < std::max(2, minimum) || committed.size() < match_min - 1 || entries_.empty()) return {};
        const auto suffix = [&](size_t back) {
            return back == 0 ? anchor : committed[committed.size() - back];
        };
        const auto key = std::array<int32_t, 3>{suffix(2), suffix(1), suffix(0)};
        if (!std::all_of(key.begin(), key.end(), is_text)) return {};
        auto candidate = std::upper_bound(entries_.begin(), entries_.end(), key,
            [](const auto& value, const Entry& entry) { return value < entry.key; });
        size_t best_match = 0, best_end = 0;
        int best_width = 0;
        for (size_t checked = 0; checked < 16 && candidate != entries_.begin(); ++checked) {
            --candidate;
            if (candidate->key != key) break;
            const size_t end = candidate->end;
            const size_t max_match = std::min({end, committed.size() + 1, size_t(32)});
            size_t matched = match_min;
            while (matched < max_match && valid_[end - matched - 1] &&
                   suffix(matched) == prompt_[end - matched - 1]) ++matched;
            if (matched < best_match) continue;
            int width = 0;
            while (width < cap && end + size_t(width) < prompt_.size() && valid_[end + width]) ++width;
            width &= ~1;
            if (width < std::max(2, minimum) || (matched == best_match && width <= best_width)) continue;
            best_match = matched;
            best_end = end;
            best_width = width;
        }
        return {prompt_.begin() + best_end, prompt_.begin() + best_end + best_width};
    }

private:
    static constexpr size_t match_min = 3;
    struct Entry { std::array<int32_t, match_min> key; size_t end; };
    std::vector<int32_t> prompt_;
    std::vector<uint8_t> valid_;
    std::vector<Entry> entries_;
};
} // namespace k31_strata_order8
