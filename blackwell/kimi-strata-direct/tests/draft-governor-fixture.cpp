#include "k31_strata_prompt_lookup.hpp"
#include "phase-estimates.hpp"

#include <cassert>
#include <cstdio>
#include <future>

int main() {
    using k31_strata_order8::PromptLookup;
    using Tokens = std::vector<int32_t>;
    const auto text = [](auto token) { return token > 0 && token != 99; };
    PromptLookup lookup;
    Tokens p{4,1,2,3,10,11,12,13,14,15,99,5,1,2,3,20,21,99};
    lookup.prepare(p,text);
    p[4] = 777;
    assert((lookup.propose({4,1,2},3,7,2,text) == Tokens{10,11,12,13,14,15}));
    assert((lookup.propose({4,1,2},3,5,2,text) == Tokens{10,11,12,13}));
    assert((lookup.propose({5,1,2},3,6,2,text) == Tokens{20,21}));
    assert((lookup.propose({5,1,2},3,6,3,text) == Tokens{10,11,12,13,14,15}));
    assert(lookup.propose({1,2},99,6,2,text).empty());
    assert(lookup.propose({1},3,6,2,text).empty());
    assert(lookup.propose({4,1,2},3,1,2,text).empty());
    lookup.prepare({4,1,2,3,11,99,12},text);
    assert(lookup.propose({4,1,2},3,6,2,text).empty());
    lookup.prepare({5,1,2,3,20,21},text);
    assert((lookup.propose({5,1,2},3,6,2,text) == Tokens{20,21}));
    auto first = std::async(std::launch::async, [&] { return lookup.propose({5,1,2},3,6,2,text); });
    auto second = std::async(std::launch::async, [&] { return lookup.propose({5,1,2},3,6,2,text); });
    assert(first.get() == second.get());

    struct OneRequest : k31_phase_adapt_estimates { unsigned phase_epoch = 17; };
    OneRequest controller;
    controller.surv_ewma[0][0]=0.01f;
    controller.step_us_ewma[1][3]=1.f;
    controller.phase_steps[0]=100;
    controller.bucket_picks[0][1]=82;
    static_cast<k31_phase_adapt_estimates&>(controller)={};
    assert(controller.surv_ewma[0][0]==0.68f && controller.step_us_ewma[1][3]==171000.f);
    assert(controller.phase_steps[0]==0 && controller.bucket_picks[0][1]==0);
    assert(controller.phase_epoch==17);
    std::puts("Passed contiguous prompt lookup, even caps, prompt isolation, and request-local estimator reset.");
}
