#include <gtest/gtest.h>
#include "silence_arc/audio_engine.h"
#include "silence_arc/infrastructure/deep_filter_adapter.h"
#include <filesystem>
#include <vector>

TEST(E2ELoopbackTest, AudioWorkerProcessesFramesWithCpuFallback) {
    auto p = std::filesystem::current_path();
    if (p.filename() == "build") p = p.parent_path();
    silence_arc::infrastructure::DeepFilterAdapter adapter;
    ASSERT_TRUE(adapter.Init((p / "DeepFilterNet" / "models" / "DeepFilterNet3_onnx.tar.gz").string()));

    silence_arc::infra::AudioEngine audio;
    audio.SetProcessFn([&](const float* in, float* out, size_t) { adapter.ProcessFrame(in, out); });
    audio.StartWorker();
    std::vector<float> buf(silence_arc::infra::AudioEngine::kHop, 0.1f);
    silence_arc::infra::FrameSlot out;
    for (int i = 0; i < 5; ++i) audio.PushInputFrame(buf.data(), buf.size());
    int got = 0;
    while (got < 5) { if (audio.PopOutputFrame(out)) ++got; }
    audio.StopWorker();
    EXPECT_EQ(got, 5);
}
