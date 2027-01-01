#include <gtest/gtest.h>
#include "silence_arc/domain/audio_metrics.h"
#include "silence_arc/infrastructure/deep_filter_adapter.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include "silence_arc/sycl_engine.h"
#include <filesystem>
#include <string>
#include <vector>

using silence_arc::domain::AudioMetrics;
using silence_arc::infra::SyclEngine;
using silence_arc::infrastructure::DeepFilterAdapter;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;

namespace {
constexpr size_t kHop = 480;
std::filesystem::path RepoRoot() {
    auto p = std::filesystem::current_path();
    return p.filename() == "build" ? p.parent_path() : p;
}
bool LoadSample(const std::string& name, WavData& out) {
    return WavLoader::Load((RepoRoot() / "tests" / "samples" / name).string(), out);
}
std::string ModelPath() {
    return (RepoRoot() / "DeepFilterNet" / "models" / "DeepFilterNet3_onnx.tar.gz").string();
}
float DbRed(const std::vector<float>& in, const std::vector<float>& out) {
    size_t skip = std::min(kHop * 8, in.size());
    return AudioMetrics::CalculateDbReduction({in.begin() + skip, in.end()}, {out.begin() + skip, out.end()});
}
std::vector<float> RunSycl(SyclEngine& eng, const std::vector<float>& in) {
    std::vector<float> out(in.size(), 0.0f);
    eng.Reset();
    for (size_t i = 0; i + kHop <= in.size(); i += kHop) eng.ProcessFrame(&in[i], &out[i]);
    return out;
}
std::vector<float> RunCpu(DeepFilterAdapter& cpu, const std::vector<float>& in) {
    std::vector<float> out(in.size(), 0.0f);
    for (size_t i = 0; i + kHop <= in.size(); i += kHop) cpu.ProcessFrame(&in[i], &out[i]);
    return out;
}
} // namespace

TEST(BackendParityTest, SyclDenoisesNoiseMoreThanSpeech) {
    SyclEngine eng;
    if (!eng.Init()) GTEST_SKIP() << "No SYCL device available.";
    WavData clean, low, noisy;
    ASSERT_TRUE(LoadSample("No-Noise.wav", clean));
    ASSERT_TRUE(LoadSample("Low-Noise.wav", low));
    ASSERT_TRUE(LoadSample("High-Noise.wav", noisy));

    float c_red = DbRed(clean.samples, RunSycl(eng, clean.samples));
    float l_red = DbRed(low.samples, RunSycl(eng, low.samples));
    float n_red = DbRed(noisy.samples, RunSycl(eng, noisy.samples));
    std::cout << "[SYCL] clean=" << c_red << " dB low=" << l_red << " dB noisy=" << n_red << " dB" << std::endl;

    EXPECT_LT(c_red, 6.0f);
    EXPECT_GT(n_red, 6.0f);
    EXPECT_GT(n_red, c_red + 4.0f);
}

TEST(BackendParityTest, CpuDenoisesNoiseMoreThanSpeech) {
    DeepFilterAdapter cpu;
    ASSERT_TRUE(cpu.Init(ModelPath()));
    WavData clean, noisy;
    ASSERT_TRUE(LoadSample("No-Noise.wav", clean));
    ASSERT_TRUE(LoadSample("High-Noise.wav", noisy));
    float c_red = DbRed(clean.samples, RunCpu(cpu, clean.samples));
    ASSERT_TRUE(cpu.Init(ModelPath()));
    float n_red = DbRed(noisy.samples, RunCpu(cpu, noisy.samples));
    std::cout << "[CPU] clean=" << c_red << " dB noisy=" << n_red << " dB" << std::endl;
    EXPECT_LT(c_red, 6.0f);
    EXPECT_GT(n_red, c_red + 1.5f);
}

TEST(BackendParityTest, BackendsAgreeInDirection) {
    SyclEngine eng;
    if (!eng.Init()) GTEST_SKIP() << "No SYCL device available.";
    DeepFilterAdapter cpu;
    ASSERT_TRUE(cpu.Init(ModelPath()));
    WavData noisy;
    ASSERT_TRUE(LoadSample("High-Noise.wav", noisy));
    float s_red = DbRed(noisy.samples, RunSycl(eng, noisy.samples));
    float c_red = DbRed(noisy.samples, RunCpu(cpu, noisy.samples));
    std::cout << "[PARITY] SYCL=" << s_red << " dB CPU=" << c_red << " dB" << std::endl;
    EXPECT_GT(s_red, 3.0f);
    EXPECT_GT(c_red, 3.0f);
}
