#include "sycl_test_harness.h"
#include "silence_arc/sycl_engine.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace silence_arc::test;
using silence_arc::infra::SyclEngine;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;

namespace {
constexpr size_t kHop = SyclEngine::kHop;
std::filesystem::path RepoRoot() {
    auto p = std::filesystem::current_path();
    return p.filename() == "build" ? p.parent_path() : p;
}
bool env_set(const char* name) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    const char* v = std::getenv(name);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
    return v && v[0] != '\0' && v[0] != '0';
}
} // namespace

void test_sycl_golden_output() {
    SyclEngine eng;
    SA_ASSERT(eng.Init(), "SyclEngine init failed");
    eng.SetProQualityMode(false); // Compare raw DF3 math against pre-refactor golden

    WavData clean;
    SA_ASSERT(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean),
              "Could not load No-Noise.wav");

    std::vector<float> out(clean.samples.size(), 0.0f);
    eng.Reset();
    for (size_t i = 0; i + kHop <= clean.samples.size(); i += kHop)
        eng.ProcessFrame(&clean.samples[i], &out[i]);

    auto golden_path = RepoRoot() / "tests" / "samples" / "No-Noise_sycl_golden.bin";
    std::ifstream gin(golden_path, std::ios::binary);
    if (env_set("SA_REGEN_GOLDEN") || !gin) {
        std::ofstream gout(golden_path, std::ios::binary);
        gout.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * 4));
        std::cout << "[GOLDEN] Captured " << out.size() << " samples." << std::endl;
        return;
    }

    std::vector<float> golden(out.size());
    gin.read(reinterpret_cast<char*>(golden.data()), static_cast<std::streamsize>(golden.size() * 4));
    SA_ASSERT(gin.gcount() == static_cast<std::streamsize>(golden.size() * 4), "Golden size mismatch");

    double max_abs = 0.0, sse = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        double d = static_cast<double>(out[i]) - golden[i];
        max_abs = std::max(max_abs, std::abs(d));
        sse += d * d;
    }
    double rmse = std::sqrt(sse / out.size());
    std::cout << "[GOLDEN] fp16=" << eng.is_fp16_active()
              << " graph=" << eng.is_graph_active()
              << " max_abs_diff=" << max_abs << " rmse=" << rmse << std::endl;

    if (eng.is_fp16_active()) {
        SA_ASSERT(rmse < 5e-3, "FP16 output diverged beyond RMSE 5e-3 from FP32 golden");
    } else {
        SA_ASSERT(max_abs < 1e-4, "FP32 output diverged from golden");
    }
}

int main() {
    TestHarness::instance().add_test("SyclGoldenOutput", test_sycl_golden_output);
    return TestHarness::instance().run_all();
}
