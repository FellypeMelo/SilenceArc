#include <gtest/gtest.h>
#include "silence_arc/domain/attenuation_limit.h"
#include "silence_arc/sycl_engine.h"
#include <cmath>
#include <vector>

using silence_arc::domain::AttenLimitDryMix;
using silence_arc::domain::ApplyAttenuationMix;

TEST(AttenuationLimitTest, DryMixMappingMatchesLibDf) {
    EXPECT_FLOAT_EQ(AttenLimitDryMix(100.0f), 0.0f);
    EXPECT_FLOAT_EQ(AttenLimitDryMix(150.0f), 0.0f);
    EXPECT_FLOAT_EQ(AttenLimitDryMix(0.0f), 1.0f);
    EXPECT_FLOAT_EQ(AttenLimitDryMix(0.005f), 1.0f);
    EXPECT_NEAR(AttenLimitDryMix(40.0f), 0.01f, 1e-6f);
    EXPECT_NEAR(AttenLimitDryMix(20.0f), 0.1f, 1e-6f);
    EXPECT_NEAR(AttenLimitDryMix(6.0206f), 0.5f, 1e-3f);
    EXPECT_FLOAT_EQ(AttenLimitDryMix(-40.0f), AttenLimitDryMix(40.0f));
}

TEST(AttenuationLimitTest, MixDryWetAndBypass) {
    std::vector<float> in = {1, 2, 3, 4}, out = {0, 0, 0, 0};
    ApplyAttenuationMix(in.data(), out.data(), in.size(), 0.25f);
    EXPECT_FLOAT_EQ(out[0], 0.25f); EXPECT_FLOAT_EQ(out[3], 1.0f);
    ApplyAttenuationMix(in.data(), out.data(), in.size(), AttenLimitDryMix(0.0f));
    for (size_t i = 0; i < in.size(); ++i) EXPECT_FLOAT_EQ(out[i], in[i]);
}

TEST(AttenuationLimitTest, GpuBypassLimitYieldsIdentity) {
    silence_arc::infra::SyclEngine eng;
    if (!eng.Init()) GTEST_SKIP() << "No SYCL device available.";
    std::vector<float> in(eng.GetFrameLength()), wet(eng.GetFrameLength()), bypass(eng.GetFrameLength());
    for (size_t i = 0; i < in.size(); ++i)
        in[i] = 0.3f * std::sin(2.0f * 3.14159265f * 440.0f * i / 48000.0f);
    eng.SetAttenuationLimit(100.0f);
    eng.ProcessFrame(in.data(), wet.data());
    eng.SetAttenuationLimit(0.0f);
    eng.ProcessFrame(in.data(), bypass.data());
    for (size_t i = 0; i < in.size(); ++i) EXPECT_FLOAT_EQ(bypass[i], in[i]);
}
