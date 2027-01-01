// Production-readiness E2E CLI, lifecycle, chaos, real-time pacing & device tests.
#include <gtest/gtest.h>
#include "silence_arc/audio_engine.h"
#include "silence_arc/domain/audio_metrics.h"
#include "silence_arc/gpu_telemetry.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include "silence_arc/sycl_engine.h"
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using silence_arc::domain::AudioMetrics;
using silence_arc::infra::AudioDevice;
using silence_arc::infra::AudioEngine;
using silence_arc::infra::FindVirtualMicSink;
using silence_arc::infra::FrameSlot;
using silence_arc::infra::GpuTelemetry;
using silence_arc::infra::SyclEngine;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;

namespace {
std::filesystem::path RepoRoot() {
    auto p = std::filesystem::current_path();
    return p.filename() == "build" ? p.parent_path() : p;
}

std::filesystem::path ExePath() {
    auto a = RepoRoot() / "build" / "silence_arc.exe";
    if (std::filesystem::exists(a)) return a;
    return std::filesystem::current_path() / "silence_arc.exe";
}

struct ProcResult { DWORD exit_code = 1; std::string output; };

ProcResult RunExe(const std::string& args, const char* extra_env_key = nullptr, const char* extra_env_val = nullptr) {
    ProcResult res;
    if (extra_env_key) SetEnvironmentVariableA(extra_env_key, extra_env_val);

    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return res;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{}; si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    std::string cmd = "\"" + ExePath().string() + "\" " + args;
    std::string cwd = RepoRoot().string();

    BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, cwd.c_str(), &si, &pi);
    CloseHandle(wr);
    if (extra_env_key) SetEnvironmentVariableA(extra_env_key, nullptr);

    if (ok) {
        char buf[512]; DWORD got = 0;
        while (ReadFile(rd, buf, sizeof(buf), &got, nullptr) && got > 0) res.output.append(buf, got);
        WaitForSingleObject(pi.hProcess, 60000);
        GetExitCodeProcess(pi.hProcess, &res.exit_code);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    }
    CloseHandle(rd);
    return res;
}
} // namespace

TEST(E2EProductionReliabilityTest, CliProcessE2E_HeadlessAndDenoiseWav) {
    ASSERT_TRUE(std::filesystem::exists(ExePath())) << "Missing binary: " << ExePath();

    // 1. Headless smoke
    auto hl = RunExe("--headless-check");
    std::cout << "[CLI] headless rc=" << hl.exit_code << " out=" << hl.output;
    EXPECT_EQ(hl.exit_code, 0u);
    EXPECT_NE(hl.output.find("Level-Zero V2"), std::string::npos);
    EXPECT_NE(hl.output.find("Graph"), std::string::npos);

    // 2. Denoise WAV (default FP32 + Graph)
    auto noisy_path = (RepoRoot() / "tests" / "samples" / "High-Noise.wav").string();
    auto out_def = (RepoRoot() / "build" / "e2e_tmp_fp32_graph.wav").string();
    auto out_eager = (RepoRoot() / "build" / "e2e_tmp_fp32_eager.wav").string();
    auto out_fp16 = (RepoRoot() / "build" / "e2e_tmp_fp16_graph.wav").string();

    auto r_def = RunExe("--denoise-wav \"" + noisy_path + "\" \"" + out_def + "\"");
    std::cout << "[CLI] fp32_graph rc=" << r_def.exit_code << " out=" << r_def.output;
    ASSERT_EQ(r_def.exit_code, 0u);

    WavData src, w_def;
    ASSERT_TRUE(WavLoader::Load(noisy_path, src));
    ASSERT_TRUE(WavLoader::Load(out_def, w_def));
    EXPECT_EQ(w_def.samples.size(), src.samples.size());
    EXPECT_EQ(w_def.sample_rate, 48000u);
    EXPECT_EQ(w_def.num_channels, 1u);
    for (float x : w_def.samples) { ASSERT_TRUE(std::isfinite(x)); EXPECT_LE(std::fabs(x), 1.001f); }
    EXPECT_GT(AudioMetrics::CalculateDbReduction(src.samples, w_def.samples), 6.0f);

    // 3. Missing input fails cleanly (non-zero exit, no crash)
    auto r_bad = RunExe("--denoise-wav \"nonexistent_file_xyz.wav\" \"" + out_def + "\"");
    EXPECT_NE(r_bad.exit_code, 0u);

    // 4. Command Graph ON vs OFF (eager) parity
    auto r_eager = RunExe("--denoise-wav \"" + noisy_path + "\" \"" + out_eager + "\"", "SILENCEARC_NO_GRAPH", "1");
    ASSERT_EQ(r_eager.exit_code, 0u);
    WavData w_eager;
    ASSERT_TRUE(WavLoader::Load(out_eager, w_eager));
    ASSERT_EQ(w_eager.samples.size(), w_def.samples.size());
    double max_diff = 0.0;
    for (size_t i = 0; i < w_def.samples.size(); ++i)
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(w_def.samples[i] - w_eager.samples[i])));
    std::cout << "[CLI] graph_vs_eager max_abs_diff=" << max_diff << std::endl;
    EXPECT_LT(max_diff, 1e-4);

    // 5. FP16 + Graph vs FP32 + Graph parity
    auto r_fp16 = RunExe("--denoise-wav \"" + noisy_path + "\" \"" + out_fp16 + "\"", "SILENCEARC_FP16", "1");
    ASSERT_EQ(r_fp16.exit_code, 0u);
    WavData w_fp16;
    ASSERT_TRUE(WavLoader::Load(out_fp16, w_fp16));
    float rmse_16 = AudioMetrics::CalculateRMSE(w_def.samples, w_fp16.samples);
    std::cout << "[CLI] fp16_vs_fp32 rmse=" << rmse_16 << std::endl;
    EXPECT_LT(rmse_16, 5e-3f);

    std::filesystem::remove(out_def);
    std::filesystem::remove(out_eager);
    std::filesystem::remove(out_fp16);
}

TEST(E2EProductionReliabilityTest, EngineCreateDestroyLifecycleNoVramLeak) {
    float vram_c2 = 0.0f, vram_c10 = 0.0f;
    bool sysman_ok = false;
    std::vector<float> in(SyclEngine::kHop, 0.2f), out(SyclEngine::kHop, 0.0f);

    for (int c = 1; c <= 10; ++c) {
        SyclEngine eng;
        ASSERT_TRUE(eng.Init()) << "cycle " << c;
        for (int f = 0; f < 200; ++f) eng.ProcessFrame(in.data(), out.data());
        if (c == 2 || c == 10) {
            GpuTelemetry tel(eng.device());
            sysman_ok = tel.is_sysman_active();
            if (c == 2) vram_c2 = tel.ReadVramMbNow();
            else vram_c10 = tel.ReadVramMbNow();
        }
    }
    std::cout << "[LIFECYCLE] 10x create/destroy vram_c2=" << vram_c2
              << " MB vram_c10=" << vram_c10 << " MB delta=" << (vram_c10 - vram_c2) << " MB" << std::endl;
    if (sysman_ok) EXPECT_LT(vram_c10 - vram_c2, 5.0f);
}

TEST(E2EProductionReliabilityTest, AudioEngineChaosStartStopAndConcurrentUpdates) {
    AudioEngine audio;
    std::vector<float> buf(AudioEngine::kHop, 0.1f);
    std::atomic<int> calls{0};
    for (int c = 0; c < 25; ++c) {
        audio.SetProcessFn([&](const float* in, float* out, size_t n) {
            std::copy(in, in + n, out);
            calls.fetch_add(1, std::memory_order_relaxed);
        });
        audio.StartWorker();
        for (int i = 0; i < 8; ++i) audio.PushInputFrame(buf.data(), buf.size());
        if (c % 3 == 0) {
            audio.SetProcessFn([](const float* in, float* out, size_t n) {
                for (size_t k = 0; k < n; ++k) out[k] = in[k] * 0.5f;
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        audio.StopWorker();
    }
    std::cout << "[CHAOS] 25x start/stop completed calls=" << calls.load() << std::endl;
    EXPECT_GT(calls.load(), 0);
}

TEST(E2EProductionReliabilityTest, RealTimePacedGpuInTheLoop5Seconds) {
    SyclEngine gpu;
    ASSERT_TRUE(gpu.Init());
    AudioEngine audio;
    std::atomic<int> processed{0};
    audio.SetProcessFn([&](const float* in, float* out, size_t) {
        gpu.ProcessFrame(in, out);
        processed.fetch_add(1, std::memory_order_relaxed);
    });
    audio.StartWorker();

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> jitter_us(-2000, 2000);
    std::vector<float> in(AudioEngine::kHop);
    std::vector<double> e2e_ms;
    e2e_ms.reserve(500);
    FrameSlot done;
    auto next_tick = std::chrono::steady_clock::now();

    for (int f = 0; f < 500; ++f) {
        for (size_t i = 0; i < in.size(); ++i)
            in[i] = 0.2f * std::sin(2.0f * 3.14159265f * 300.0f * (f * 480 + i) / 48000.0f);
        int64_t t0 = AudioEngine::NowNs();
        audio.PushInputFrame(in.data(), in.size(), t0);
        while (!audio.PopOutputFrame(done)) std::this_thread::yield();
        e2e_ms.push_back(static_cast<double>(AudioEngine::NowNs() - done.ts_ns) * 1e-6);

        next_tick += std::chrono::microseconds(10000 + jitter_us(rng));
        auto now = std::chrono::steady_clock::now();
        if (next_tick > now) std::this_thread::sleep_until(next_tick);
        else next_tick = now;
    }
    audio.StopWorker();

    std::sort(e2e_ms.begin(), e2e_ms.end());
    double p50 = e2e_ms[250], p99 = e2e_ms[static_cast<size_t>(0.99 * (e2e_ms.size() - 1))], mx = e2e_ms.back();
    std::cout << "[RT-GPU] frames=" << processed.load() << " dropped=" << audio.frames_dropped()
              << " e2e p50=" << p50 << " ms p99=" << p99 << " ms max=" << mx << " ms" << std::endl;
    EXPECT_EQ(processed.load(), 500);
    EXPECT_EQ(audio.frames_dropped(), 0u);
    EXPECT_LT(p99, 5.0);
}

TEST(E2EProductionReliabilityTest, RealWindowsDeviceEnumerationDoesNotCrash) {
    AudioEngine audio;
    std::vector<AudioDevice> ins, outs;
    audio.EnumerateDevices(ins, outs);
    auto vmic = FindVirtualMicSink(outs);
    std::cout << "[DEVICES] inputs=" << ins.size() << " outputs=" << outs.size()
              << " virtual_mic_idx=" << vmic.sink_idx << std::endl;
    EXPECT_TRUE(true);
}
