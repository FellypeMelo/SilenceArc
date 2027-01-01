// Production-readiness E2E audio & DSP test suite on real Intel Arc GPU.
#include <gtest/gtest.h>
#include "silence_arc/audio_engine.h"
#include "silence_arc/domain/audio_metrics.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include "silence_arc/sycl_engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using silence_arc::domain::AudioMetrics;
using silence_arc::infra::AudioEngine;
using silence_arc::infra::SyclEngine;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;

namespace {
constexpr size_t kHop = SyclEngine::kHop;
constexpr double kSr = 48000.0;
constexpr double kPi = 3.14159265358979323846;

std::filesystem::path RepoRoot() {
    auto p = std::filesystem::current_path();
    return p.filename() == "build" ? p.parent_path() : p;
}

float RmsSlice(const std::vector<float>& v, size_t s, size_t e) {
    if (e <= s) return 0.0f;
    double acc = 0.0;
    for (size_t i = s; i < e; ++i) acc += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(acc / (e - s)));
}

float MeanAbs(const std::vector<float>& v) {
    double acc = 0.0;
    for (float x : v) acc += x;
    return static_cast<float>(std::fabs(acc / v.size()));
}

enum class NoiseKind { White, FanRumble, AcHum60, KeyboardClicks };

std::vector<float> MakeNoise(NoiseKind kind, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(n, 0.0f);
    float lp = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        double t = i / kSr;
        switch (kind) {
        case NoiseKind::White:
            x[i] = dist(rng);
            break;
        case NoiseKind::FanRumble:
            lp = 0.96f * lp + 0.04f * dist(rng);
            x[i] = lp * 3.0f;
            break;
        case NoiseKind::AcHum60:
            x[i] = static_cast<float>(0.5 * std::sin(2 * kPi * 60 * t) +
                                      0.3 * std::sin(2 * kPi * 120 * t) +
                                      0.2 * std::sin(2 * kPi * 180 * t));
            break;
        case NoiseKind::KeyboardClicks:
            if (i % 7200 == 100 && i + 200 < n) {
                for (size_t k = 0; k < 200; ++k)
                    x[i + k] += std::exp(-static_cast<float>(k) / 25.0f) * dist(rng) * 2.0f;
            }
            break;
        }
    }
    return x;
}

const char* NoiseName(NoiseKind k) {
    switch (k) {
    case NoiseKind::White: return "White";
    case NoiseKind::FanRumble: return "FanRumble";
    case NoiseKind::AcHum60: return "AcHum60";
    case NoiseKind::KeyboardClicks: return "KeyboardClicks";
    }
    return "?";
}
} // namespace

TEST(E2EProductionAudioTest, MultiNoiseTypeAndSnrMatrix) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    // Pick the loudest 1-second speech window in No-Noise.wav (avoids leading silence).
    WavData clean_wav;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean_wav));
    const size_t lead = 24000, speech_len = 48000, tail = 24000;
    const size_t n = lead + speech_len + tail;
    ASSERT_GE(clean_wav.samples.size(), speech_len);
    size_t best_off = 0; float best_rms = -1.0f;
    for (size_t off = 0; off + speech_len <= clean_wav.samples.size(); off += 4800) {
        float r = RmsSlice(clean_wav.samples, off, off + speech_len);
        if (r > best_rms) { best_rms = r; best_off = off; }
    }
    std::vector<float> speech(n, 0.0f);
    std::copy(clean_wav.samples.begin() + best_off, clean_wav.samples.begin() + best_off + speech_len, speech.begin() + lead);
    const float sp_rms = RmsSlice(speech, lead, lead + speech_len);
    ASSERT_GT(sp_rms, 0.01f);
    const float snrs[] = {-5.0f, 0.0f, 5.0f, 10.0f, 20.0f};
    const NoiseKind kinds[] = {NoiseKind::White, NoiseKind::FanRumble, NoiseKind::AcHum60, NoiseKind::KeyboardClicks};

    for (auto kind : kinds) {
        auto noise = MakeNoise(kind, n, 42 + static_cast<uint32_t>(kind));
        float n_rms = std::max(1e-6f, RmsSlice(noise, 0, n));
        for (float snr_db : snrs) {
            float gain = (sp_rms / std::pow(10.0f, snr_db / 20.0f)) / n_rms;
            std::vector<float> mix(n), out(n, 0.0f);
            for (size_t i = 0; i < n; ++i) mix[i] = std::clamp(speech[i] + noise[i] * gain, -1.0f, 1.0f);

            eng.Reset();
            eng.SetAttenuationLimit(100.0f);
            eng.SetDeepFilteringEnabled(true);
            for (size_t i = 0; i + kHop <= n; i += kHop) eng.ProcessFrame(&mix[i], &out[i]);

            float mx = 0.0f;
            for (float y : out) {
                ASSERT_TRUE(std::isfinite(y)) << NoiseName(kind) << " snr=" << snr_db;
                mx = std::max(mx, std::fabs(y));
            }
            EXPECT_LT(mx, 2.0f) << NoiseName(kind) << " snr=" << snr_db;
            EXPECT_LT(MeanAbs(out), 0.02f) << NoiseName(kind) << " snr=" << snr_db;

            // Skip first 10 frames (warmup) in first pause [4800..22000]
            float pause_in = RmsSlice(mix, 4800, 22000);
            float pause_out = RmsSlice(out, 4800, 22000);
            float pause_red_db = 20.0f * std::log10(std::max(1e-9f, pause_in) / std::max(1e-9f, pause_out));
            float active_out = RmsSlice(out, 28000, 68000);

            if (kind != NoiseKind::KeyboardClicks && snr_db <= 10.0f) {
                EXPECT_GT(pause_red_db, 8.0f) << NoiseName(kind) << " snr=" << snr_db << " dB";
            }
            if (snr_db >= 0.0f) {
                EXPECT_GT(active_out, sp_rms * 0.15f) << "Speech crushed: " << NoiseName(kind) << " snr=" << snr_db;
            } else {
                EXPECT_GT(active_out, 1e-4f) << "Speech dead at -5dB: " << NoiseName(kind);
            }
            if (snr_db == 0.0f || snr_db == 10.0f) {
                std::cout << "[MATRIX] " << NoiseName(kind) << " snr=" << snr_db
                          << " dB -> pause_red=" << pause_red_db << " dB active_rms=" << active_out << std::endl;
            }
        }
    }
}

TEST(E2EProductionAudioTest, NonAlignedWasapiChunkSizesThroughAudioEngineGpu) {
    SyclEngine gpu;
    ASSERT_TRUE(gpu.Init());
    WavData noisy;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "High-Noise.wav").string(), noisy));

    const uint32_t chunks[] = {128, 256, 441, 480, 512, 960, 1024};
    for (uint32_t ch : chunks) {
        gpu.Reset();
        AudioEngine audio;
        audio.SetProcessFn([&](const float* in, float* out, size_t) { gpu.ProcessFrame(in, out); });
        audio.StartWorker();

        const size_t pad = kHop * 8;
        std::vector<float> src = noisy.samples;
        src.resize(src.size() + pad, 0.0f);
        std::vector<float> dst(src.size(), 0.0f);

        for (size_t off = 0; off + ch <= src.size(); off += ch) {
            while (audio.InputQueueDepth() >= 8) std::this_thread::yield();
            audio.ProcessBlockForTest(&src[off], &dst[off], ch);
            // Yield instead of sleep_for: Windows default timer rounds 1ms sleeps to ~15.6ms.
            std::this_thread::yield();
        }
        // Flush tail
        std::vector<float> z(ch, 0.0f), zb(ch, 0.0f);
        for (int k = 0; k < 20; ++k) {
            while (audio.InputQueueDepth() > 0) std::this_thread::yield();
            audio.ProcessBlockForTest(z.data(), zb.data(), ch);
        }
        audio.StopWorker();

        float rms_out = AudioMetrics::CalculateRMS(dst);
        float red_db = AudioMetrics::CalculateDbReduction(noisy.samples, {dst.begin(), dst.begin() + noisy.samples.size()});
        std::cout << "[CHUNK] size=" << ch << " dropped=" << audio.frames_dropped()
                  << " rms_out=" << rms_out << " red=" << red_db
                  << " dB e2e=" << audio.e2e_latency_ms() << " ms" << std::endl;

        EXPECT_EQ(audio.frames_dropped(), 0u) << "chunk=" << ch;
        EXPECT_GT(rms_out, 1e-4f) << "chunk=" << ch;
        EXPECT_GT(red_db, 6.0f) << "chunk=" << ch;
        EXPECT_LT(audio.e2e_latency_ms(), 20.0f) << "chunk=" << ch;
    }
}

TEST(E2EProductionAudioTest, MidStreamControlTransitionsNoClicksOrSpikes) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    const float limits[] = {100.0f, 40.0f, 20.0f, 0.0f, 100.0f, 10.0f, 60.0f};
    std::vector<float> in(kHop), out(kHop);
    float prev = 0.0f, max_step = 0.0f;

    for (int f = 0; f < 140; ++f) {
        if (f % 20 == 0) {
            eng.SetAttenuationLimit(limits[(f / 20) % 7]);
            eng.SetDeepFilteringEnabled(((f / 20) % 2) == 0);
        }
        for (size_t i = 0; i < kHop; ++i) {
            double t = (f * kHop + i) / kSr;
            in[i] = static_cast<float>(0.3 * std::sin(2 * kPi * 240 * t) + 0.15 * std::sin(2 * kPi * 720 * t));
        }
        eng.ProcessFrame(in.data(), out.data());
        for (float y : out) {
            ASSERT_TRUE(std::isfinite(y));
            max_step = std::max(max_step, std::fabs(y - prev));
            prev = y;
        }
    }
    std::cout << "[TRANSITIONS] max_sample_delta=" << max_step << std::endl;
    EXPECT_LT(max_step, 1.5f);
}

TEST(E2EProductionAudioTest, AlgorithmicGroupDelayIsBoundedAndStable) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    WavData clean;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean));

    std::vector<float> out(clean.samples.size(), 0.0f);
    eng.Reset();
    for (size_t i = 0; i + kHop <= clean.samples.size(); i += kHop)
        eng.ProcessFrame(&clean.samples[i], &out[i]);

    // Correlate 10ms frame-RMS envelopes over the full active speech clip.
    const size_t start = kHop * 12;
    const size_t max_lag = 2400;
    const size_t len = clean.samples.size() - start - max_lag;
    const size_t nframes = len / kHop;
    std::vector<double> env_in(nframes);
    double e_in = 0.0;
    for (size_t f = 0; f < nframes; ++f) {
        env_in[f] = RmsSlice(clean.samples, start + f * kHop, start + (f + 1) * kHop);
        e_in += env_in[f] * env_in[f];
    }
    size_t best_lag = 0;
    double best_corr = -1.0;
    for (size_t lag = 0; lag <= max_lag; lag += 48) {
        double num = 0.0, e_out = 0.0;
        for (size_t f = 0; f < nframes; ++f) {
            double b = RmsSlice(out, start + f * kHop + lag, start + (f + 1) * kHop + lag);
            num += env_in[f] * b;
            e_out += b * b;
        }
        double corr = (e_in > 0 && e_out > 0) ? num / std::sqrt(e_in * e_out) : 0.0;
        if (corr > best_corr) { best_corr = corr; best_lag = lag; }
    }
    std::cout << "[DELAY] best_lag=" << best_lag << " samples (" << (best_lag * 1000.0 / kSr)
              << " ms) frame_env_corr=" << best_corr << std::endl;
    // DeepFilterNet3 algorithmic delay is ~40 ms (1920 samples at 48 kHz).
    EXPECT_GT(best_corr, 0.85);
    EXPECT_GE(best_lag, 480u);
    EXPECT_LE(best_lag, 2160u);
}

TEST(E2EProductionAudioTest, ProQualityEnhancesSuppressionWithoutCrushingSpeech) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    WavData clean, noisy;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean));
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "High-Noise.wav").string(), noisy));

    auto run = [&](const std::vector<float>& in, bool pro) {
        eng.Reset();
        eng.SetAttenuationLimit(100.0f);
        eng.SetProQualityMode(pro);
        std::vector<float> out(in.size(), 0.0f);
        for (size_t i = 0; i + kHop <= in.size(); i += kHop) eng.ProcessFrame(&in[i], &out[i]);
        for (float y : out) EXPECT_TRUE(std::isfinite(y));
        size_t skip = std::min(kHop * 8, in.size());
        return AudioMetrics::CalculateDbReduction({in.begin() + skip, in.end()}, {out.begin() + skip, out.end()});
    };

    float base_clean = run(clean.samples, false), pro_clean = run(clean.samples, true);
    float base_noisy = run(noisy.samples, false), pro_noisy = run(noisy.samples, true);
    std::cout << "[PRO] clean: base=" << base_clean << " dB -> pro=" << pro_clean
              << " dB | noisy: base=" << base_noisy << " dB -> pro=" << pro_noisy << " dB" << std::endl;
    EXPECT_GE(pro_noisy, base_noisy);
    EXPECT_LT(pro_clean, 6.0f);
}

TEST(E2EProductionAudioTest, LongSilenceRecoveryNoAudioCutout) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    WavData clean;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean));

    // Maximo preset + quiet mic input (+6 dB in, +6 dB out)
    eng.SetProQualityMode(true);
    eng.SetAttenuationLimit(80.0f);
    eng.SetPostFilterBeta(0.025f);
    eng.SetLsnrGateThreshold(-13.0f);
    eng.SetInputGainDb(6.0f);
    eng.SetOutputBoostDb(6.0f);

    // 30 seconds (3,000 frames) of digital silence + ultra-low room hiss
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> hiss(-1.5e-5f, 1.5e-5f);
    std::vector<float> in(kHop), out(kHop);
    for (int f = 0; f < 3000; ++f) {
        for (size_t i = 0; i < kHop; ++i) in[i] = (f < 1500) ? 0.0f : hiss(rng);
        eng.ProcessFrame(in.data(), out.data());
        for (float y : out) ASSERT_TRUE(std::isfinite(y));
    }

    // Immediately feed quiet human speech (0.2x) — audio must recover cleanly, never stay dead!
    float clean_rms = AudioMetrics::CalculateRMS(clean.samples);
    std::vector<float> speech_out(clean.samples.size(), 0.0f);
    for (size_t i = 0; i + kHop <= clean.samples.size(); i += kHop) {
        for (size_t k = 0; k < kHop; ++k) in[k] = clean.samples[i + k] * 0.2f;
        eng.ProcessFrame(in.data(), &speech_out[i]);
    }
    float out_rms = AudioMetrics::CalculateRMS(speech_out);
    std::cout << "[SILENCE-RECOVERY] clean_rms=" << clean_rms
              << " post-30s quiet-speech(0.2x) rms=" << out_rms << std::endl;
    for (float y : speech_out) ASSERT_TRUE(std::isfinite(y));
    EXPECT_GT(out_rms, clean_rms * 0.35f) << "Audio remained cut out after 30 seconds of silence";
}

TEST(E2EProductionAudioTest, InputGainAndOutputBoosterWithSoftLimiter) {
    SyclEngine eng;
    ASSERT_TRUE(eng.Init());
    WavData clean;
    ASSERT_TRUE(WavLoader::Load((RepoRoot() / "tests" / "samples" / "No-Noise.wav").string(), clean));

    auto run_boost = [&](float in_db, float out_db, float scale) {
        eng.Reset();
        eng.SetProQualityMode(true);
        eng.SetAttenuationLimit(40.0f);
        eng.SetInputGainDb(in_db);
        eng.SetOutputBoostDb(out_db);
        std::vector<float> out(clean.samples.size(), 0.0f), buf(kHop);
        for (size_t i = 0; i + kHop <= clean.samples.size(); i += kHop) {
            for (size_t k = 0; k < kHop; ++k) buf[k] = clean.samples[i + k] * scale;
            eng.ProcessFrame(buf.data(), &out[i]);
        }
        return out;
    };

    auto y0 = run_boost(0.0f, 0.0f, 0.5f);
    auto y12 = run_boost(0.0f, 12.0f, 0.5f);
    auto y24 = run_boost(12.0f, 24.0f, 1.0f);

    float rms0 = AudioMetrics::CalculateRMS(y0);
    float rms12 = AudioMetrics::CalculateRMS(y12);
    float max24 = 0.0f;
    for (float v : y24) {
        ASSERT_TRUE(std::isfinite(v));
        max24 = std::max(max24, std::fabs(v));
    }
    std::cout << "[BOOSTER] rms_0dB=" << rms0 << " rms_12dB=" << rms12 << " max_24dB=" << max24 << std::endl;
    EXPECT_GT(rms12, rms0 * 2.5f);
    EXPECT_LE(max24, 0.985f) << "Soft limiter failed to prevent hard clipping";
}
