#include <cstdint>
struct k31_phase_adapt_estimates {
    float                  surv_ewma[2][6]     = {
        { 0.68f, 0.46f, 0.31f, 0.21f, 0.14f, 0.09f },
        { 0.84f, 0.71f, 0.60f, 0.50f, 0.42f, 0.35f },
    };
    float                  cum_conf_ewma[2][6] = {
        { 0.42f, 0.22f, 0.12f, 0.07f, 0.04f, 0.025f },
        { 0.72f, 0.54f, 0.40f, 0.30f, 0.22f, 0.16f },
    };
    float                  step_us_ewma[2][4]  = {
        { 126000.0f, 133000.0f, 152000.0f, 171000.0f },
        { 126000.0f, 133000.0f, 152000.0f, 171000.0f },
    };
    uint32_t               raw_seen[2][4]      = {{0}};
    uint32_t               step_obs[2][4]      = {{0}};
    uint64_t               phase_steps[2]      = {0, 0};
    uint64_t               bucket_picks[2][4]  = {{0}};
};
