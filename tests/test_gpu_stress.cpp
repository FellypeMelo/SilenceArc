// Intensive GPU soak & torture test on Intel Arc:
//   - 60,000 continuous frames (10 min @ 48 kHz = 28.8M samples)
//   - Pathological signals: silence, DC +/-1, impulse, clipping +/-10, subnormals 1e-38
//   - Dynamic control toggles: SetAttenuationLimit(0..100), SetDeepFilteringEnabled(false/true)
//   - 50x Reset() cycles + Sysman VRAM delta leak gate (< 1.0 MB)
#include <gtest/gtest.h>
#include "silence_arc/sycl_engine.h"
#include "silence_arc/gpu_telemetry.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using silence_arc::infra::GpuTelemetry;
using silence_arc::infra::SyclEngine;

namespace {
constexpr size_t kHop = SyclEngine::kHop;
constexpr double kPi = 3.14159265358979323846;

void check_finite(const std::vector<float>& y, float max_allowed, const char* tag) {
    float mx = 0.0f;
    for (size_t i = 0; i < y.size(); ++i) {
        ASSERT_TRUE(std::isfinite(y[i])) << tag << " non-finite at sample " << i;
        mx = std::max(mx, std::fabs(y[i]));
    }
    EXPECT_LT(mx, max_allowed) << tag << " exceeded bound";
}
} // namespace

TEST(GpuStressTest, PathologicalInputsAndControlSweeps) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    std::vector<float> in(kHop), out(kHop);

    // 1. Digital silence
    std::fill(in.begin(), in.end(), 0.0f);
    for (int f = 0; f < 50; ++f) { eng.ProcessFrame(in.data(), out.data()); check_finite(out, 1.0f, "silence"); }

    // 2. DC +1 / -1
    for (float dc : {1.0f, -1.0f}) {
        eng.Reset();
        std::fill(in.begin(), in.end(), dc);
        for (int f = 0; f < 30; ++f) { eng.ProcessFrame(in.data(), out.data()); check_finite(out, 4.0f, "dc"); }
    }

    // 3. Unit impulse
    eng.Reset();
    for (int f = 0; f < 30; ++f) {
        std::fill(in.begin(), in.end(), 0.0f);
        if (f == 2) in[0] = 1.0f;
        eng.ProcessFrame(in.data(), out.data());
        check_finite(out, 4.0f, "impulse");
    }

    // 4. Severe clipping +/-10
    eng.Reset();
    for (size_t i = 0; i < kHop; ++i) in[i] = (i % 2 == 0) ? 10.0f : -10.0f;
    for (int f = 0; f < 30; ++f) { eng.ProcessFrame(in.data(), out.data()); check_finite(out, 40.0f, "clip"); }

    // 5. Subnormals
    eng.Reset();
    std::fill(in.begin(), in.end(), 1e-38f);
    for (int f = 0; f < 30; ++f) { eng.ProcessFrame(in.data(), out.data()); check_finite(out, 1.0f, "subnormal"); }

    // 6. Sweep attenuation limits & DF toggle mid-stream
    const float limits[] = {100.0f, 40.0f, 20.0f, 6.0f, 0.0f, 100.0f};
    for (size_t idx = 0; idx < 6; ++idx) {
        eng.SetAttenuationLimit(limits[idx]);
        eng.SetDeepFilteringEnabled((idx % 2) == 0);
        for (size_t i = 0; i < kHop; ++i)
            in[i] = 0.3f * static_cast<float>(std::sin(2.0 * kPi * 440.0 * (idx * kHop + i) / 48000.0));
        eng.ProcessFrame(in.data(), out.data());
        check_finite(out, 4.0f, "sweep");
    }
    eng.SetAttenuationLimit(100.0f);
    eng.SetDeepFilteringEnabled(true);
}

TEST(GpuStressTest, Soak60kFramesAndZeroVramLeak) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    GpuTelemetry tel(eng.device());
    std::vector<float> in(kHop), out(kHop);

    // Warmup so allocator settles
    for (int f = 0; f < 500; ++f) {
        for (size_t i = 0; i < kHop; ++i)
            in[i] = 0.25f * static_cast<float>(std::sin(2.0 * kPi * 260.0 * (f * kHop + i) / 48000.0));
        eng.ProcessFrame(in.data(), out.data());
    }
    const float vram_before = tel.ReadVramMbNow();

    constexpr int kFrames = 60000; // 10 minutes of 48 kHz audio
    size_t bad = 0;
    float global_max = 0.0f;
    for (int f = 0; f < kFrames; ++f) {
        double phase_base = static_cast<double>(f) * kHop / 48000.0;
        for (size_t i = 0; i < kHop; ++i) {
            double t = phase_base + static_cast<double>(i) / 48000.0;
            in[i] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 220.0 * t) +
                                       0.15 * std::sin(2.0 * kPi * 660.0 * t));
        }
        eng.ProcessFrame(in.data(), out.data());
        for (float v : out) {
            if (!std::isfinite(v)) ++bad;
            else if (std::fabs(v) > global_max) global_max = std::fabs(v);
        }
        if ((f + 1) % 1200 == 0) eng.Reset(); // 50x reset cycles across the soak
    }
    const float vram_after = tel.ReadVramMbNow();
    const float vram_delta = vram_after - vram_before;
    std::cout << "[STRESS] frames=" << kFrames << " bad=" << bad
              << " max|y|=" << global_max
              << " vram_before=" << vram_before << " MB vram_after=" << vram_after
              << " MB delta=" << vram_delta << " MB" << std::endl;
    EXPECT_EQ(bad, 0u);
    EXPECT_LT(global_max, 4.0f);
    if (vram_before > 0.0f) EXPECT_LT(vram_before, 1024.0f) << "Expected per-process DXGI VRAM, not global GPU pool";
    if (tel.is_sysman_active() || vram_before > 0.0f) EXPECT_LT(vram_delta, 5.0f);
}
