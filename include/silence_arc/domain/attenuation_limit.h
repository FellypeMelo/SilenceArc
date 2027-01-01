#pragma once

#include <cmath>
#include <cstddef>

namespace silence_arc::domain {

// Maps attenuation limit (dB) -> linear weight of DRY signal (matches libDF):
//   |db| >= 100  -> 0.0 (fully wet)
//   |db| <  0.01 -> 1.0 (bypass / fully dry)
//   otherwise    -> 10^(-|db|/20)
inline float AttenLimitDryMix(float limit_db) {
    const float lim = std::fabs(limit_db);
    if (lim >= 100.0f) return 0.0f;
    if (lim < 0.01f) return 1.0f;
    return std::pow(10.0f, -lim / 20.0f);
}

inline void ApplyAttenuationMix(const float* in, float* out, size_t n, float dry) {
    if (dry <= 0.0f) return;
    const float wet = 1.0f - dry;
    for (size_t i = 0; i < n; ++i) {
        out[i] = wet * out[i] + dry * in[i];
    }
}

} // namespace silence_arc::domain
