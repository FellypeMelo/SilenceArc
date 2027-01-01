#include <gtest/gtest.h>
#include "silence_arc/audio_engine.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

using silence_arc::infra::AudioDevice;
using silence_arc::infra::AudioEngine;
using silence_arc::infra::FindVirtualMicSink;
using silence_arc::infra::FrameSlot;
using silence_arc::infra::SpscFrameRing;

TEST(AudioEngineTest, SpscRingPushPopAndBounds) {
    SpscFrameRing<4> ring;
    FrameSlot s, o;
    EXPECT_FALSE(ring.pop(o));
    for (int i = 0; i < 4; ++i) {
        s.data[0] = static_cast<float>(i);
        EXPECT_TRUE(ring.push(s));
    }
    EXPECT_FALSE(ring.push(s)); // Full
    EXPECT_TRUE(ring.drop_oldest());
    EXPECT_TRUE(ring.push(s));
    EXPECT_TRUE(ring.pop(o));
    EXPECT_FLOAT_EQ(o.data[0], 1.0f);
    EXPECT_EQ(ring.size(), 3u);
}

TEST(AudioEngineTest, VirtualMicDetection) {
    std::vector<AudioDevice> devs = {
        {"Alto-falantes (Realtek)", "0"},
        {"LG ULTRAGEAR", "1"}
    };
    EXPECT_EQ(FindVirtualMicSink(devs).sink_idx, -1);

    devs.push_back({"CABLE Input (VB-Audio Virtual Cable)", "2"});
    auto info = FindVirtualMicSink(devs);
    EXPECT_EQ(info.sink_idx, 2);
    EXPECT_NE(info.mic_pair_name.find("CABLE Output"), std::string::npos);

    std::vector<AudioDevice> vm = {{"Voicemeeter Input (VB-Audio)", "0"}};
    EXPECT_EQ(FindVirtualMicSink(vm).sink_idx, 0);

    std::vector<AudioDevice> mon = {
        {"CABLE Input (VB-Audio Virtual Cable)", "0"},
        {"Headset (USB Audio)", "1"}
    };
    EXPECT_EQ(silence_arc::infra::FindDefaultMonitorDevice(mon), 1);
}

TEST(AudioEngineTest, WorkerDropsUnderOverloadAndStaysLockFree) {
    AudioEngine eng;
    eng.SetProcessFn([](const float* in, float* out, size_t n) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::copy(in, in + n, out);
    });
    eng.StartWorker();
    std::vector<float> buf(AudioEngine::kHop, 0.25f);
    for (int i = 0; i < 80; ++i) eng.PushInputFrame(buf.data(), buf.size());
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    eng.StopWorker();
    EXPECT_GT(eng.frames_dropped(), 0u);
}

TEST(AudioEngineTest, Stress20kFramesUnderNormalCadence) {
    AudioEngine eng;
    std::atomic<int> processed{0};
    std::vector<double> lat_ms;
    lat_ms.reserve(2000);
    eng.SetProcessFn([&](const float* in, float* out, size_t n) {
        std::copy(in, in + n, out);
        processed.fetch_add(1, std::memory_order_relaxed);
    });
    eng.StartWorker();
    std::vector<float> buf(AudioEngine::kHop, 0.1f);
    FrameSlot done;
    for (int i = 0; i < 20000; ++i) {
        int64_t t0 = AudioEngine::NowNs();
        eng.PushInputFrame(buf.data(), buf.size(), t0);
        while (!eng.PopOutputFrame(done)) std::this_thread::yield();
        if (i % 10 == 0) lat_ms.push_back(static_cast<double>(AudioEngine::NowNs() - done.ts_ns) * 1e-6);
    }
    eng.StopWorker();
    std::sort(lat_ms.begin(), lat_ms.end());
    double p99 = lat_ms[static_cast<size_t>(0.99 * (lat_ms.size() - 1))];
    std::cout << "[AUDIO] 20k frames processed=" << processed.load()
              << " dropped=" << eng.frames_dropped() << " e2e_p99=" << p99 << " ms" << std::endl;
    EXPECT_EQ(processed.load(), 20000);
    EXPECT_EQ(eng.frames_dropped(), 0u);
    EXPECT_LT(p99, 20.0);
}
