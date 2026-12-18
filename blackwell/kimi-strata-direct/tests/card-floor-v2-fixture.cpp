// Card floor policy 2 of k31_strata_fable.hpp, checked beside the original policy. The original
// policy's own assertions are in fable-k1-fixture.cpp, which this file does not replace.
#include "k31_strata_fable.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using namespace k31_strata_fable;
    // Two separate quantities: the floor that stays free while a load serves, and the reserve
    // held on top of it only until the host store is registered.
    static_assert(card_safety_floor == 512 * mib && registration_reserve == 800 * mib);
    static_assert(registration_reserve == pte_reserve);
    static_assert(minimum_free_v2(true) == card_safety_floor);
    static_assert(minimum_free_v2(false) == card_safety_floor + registration_reserve);
    // Equal to the original policy on every rank whenever the engine reads the load as headless.
    for (int rank = 0; rank < 4; ++rank)
        for (bool registered : {false, true})
            assert(minimum_free(rank, true, registered) == minimum_free_v2(registered));
    // Without that reading the original policy asks more of rank 0, before and after registration.
    assert(minimum_free(0, false, false) == 2600 * mib);
    assert(minimum_free(0, false, true) == 1800 * mib);
    assert(minimum_free(0, false, true) - minimum_free_v2(true) == 1288 * mib);
    for (int rank = 1; rank < 4; ++rank)
        for (bool registered : {false, true})
            assert(minimum_free(rank, false, registered) == minimum_free_v2(registered));
    std::puts("card-floor-v2-fixture: ok");
    return 0;
}
