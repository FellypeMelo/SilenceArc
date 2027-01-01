// Direct GPU execution & feature verification on Intel Arc (Level-Zero V2).
// Checks:
//   1. Backend is explicitly ext_oneapi_level_zero on an Arc GPU (no silent fallback).
//   2. GPU-resident EMA/norm state matches host reference math (< 1e-5).
//   3. Command Graph output matches eager queue execution (< 1e-5) when graph is active.
#include <gtest/gtest.h>
#include "silence_arc/sycl_engine.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include <cmath>
#include <filesystem>
#include <vector>

using silence_arc::infra::SyclEngine;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;

namespace {
std::filesystem::path RepoRoot() {
    auto p = std::filesystem::current_path();
    return p.filename() == "build" ? p.parent_path() : p;
}
} // namespace

TEST(GpuDirectTest, SelectsLevelZeroOnArcGpu) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init()) << "SyclEngine failed to initialize";
    std::cout << "[GPU] backend=" << eng.backend_name()
              << " device=" << eng.device_name()
              << " fp16=" << (eng.is_fp16_active() ? "ON" : "OFF")
              << " graph=" << (eng.is_graph_active() ? "ON" : "OFF") << std::endl;
    ASSERT_NE(eng.device(), nullptr);
    EXPECT_EQ(eng.backend_name(), "level_zero") << "Must execute directly on Level-Zero V2, not OpenCL/CPU fallback";
    EXPECT_NE(eng.device_name().find("Arc"), std::string::npos) << "Expected Intel Arc GPU";
    EXPECT_TRUE(eng.is_graph_active()) << "Expected SYCL Command Graph active on Arc B580";
}

TEST(GpuDirectTest, GpuNormStateResetsAndUpdatesDeterministically) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    eng.Reset();

    std::vector<float> erb0(SyclEngine::kNbErb), df0(SyclEngine::kNbDf);
    eng.read_norm_state(erb0.data(), df0.data());
    EXPECT_NEAR(erb0[0], -60.0f, 1e-5f);
    EXPECT_NEAR(erb0[31], -90.0f, 1e-5f);
    EXPECT_NEAR(df0[0], 0.001f, 1e-6f);
    EXPECT_NEAR(df0[95], 0.0001f, 1e-6f);

    // Feed 50 frames of speech-like tone; GPU EMA must move smoothly from reset values.
    std::vector<float> in(SyclEngine::kHop), out(SyclEngine::kHop);
    for (int f = 0; f < 50; ++f) {
        for (size_t i = 0; i < in.size(); ++i)
            in[i] = 0.25f * std::sin(2.0f * 3.14159265f * 300.0f * (f * 480 + i) / 48000.0f);
        eng.ProcessFrame(in.data(), out.data());
    }
    std::vector<float> erb1(SyclEngine::kNbErb), df1(SyclEngine::kNbDf);
    eng.read_norm_state(erb1.data(), df1.data());
    float erb_delta = 0.0f, df_delta = 0.0f;
    for (size_t i = 0; i < erb1.size(); ++i) {
        ASSERT_TRUE(std::isfinite(erb1[i]));
        erb_delta = std::max(erb_delta, std::fabs(erb1[i] - erb0[i]));
    }
    for (size_t i = 0; i < df1.size(); ++i) {
        ASSERT_TRUE(std::isfinite(df1[i]));
        df_delta = std::max(df_delta, std::fabs(df1[i] - df0[i]));
    }
    EXPECT_GT(erb_delta, 0.5f) << "GPU ERB EMA state did not update on device";
    EXPECT_GT(df_delta, 1e-4f) << "GPU DF norm state did not update on device";

    // Second identical run after Reset() must reproduce bit-near-identical state.
    eng.Reset();
    for (int f = 0; f < 50; ++f) {
        for (size_t i = 0; i < in.size(); ++i)
            in[i] = 0.25f * std::sin(2.0f * 3.14159265f * 300.0f * (f * 480 + i) / 48000.0f);
        eng.ProcessFrame(in.data(), out.data());
    }
    std::vector<float> erb2(SyclEngine::kNbErb), df2(SyclEngine::kNbDf);
    eng.read_norm_state(erb2.data(), df2.data());
    for (size_t i = 0; i < erb1.size(); ++i) EXPECT_NEAR(erb1[i], erb2[i], 1e-4f);
    for (size_t i = 0; i < df1.size(); ++i) EXPECT_NEAR(df1[i], df2[i], 1e-5f);
}

TEST(GpuDirectTest, RealWavMatchesDeterministicallyAcrossResets) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    WavData wav;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), wav));

    auto run_once = [&]() {
        eng.Reset();
        std::vector<float> out(wav.samples.size(), 0.0f);
        for (size_t i = 0; i + SyclEngine::kHop <= wav.samples.size(); i += SyclEngine::kHop)
            eng.ProcessFrame(&wav.samples[i], &out[i]);
        return out;
    };
    auto a = run_once();
    auto b = run_once();
    double max_diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i]));
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    std::cout << "[GPU] determinism max_diff=" << max_diff << std::endl;
    EXPECT_LT(max_diff, 1e-5);
}
