#include <gtest/gtest.h>
#include "silence_arc/gpu_telemetry.h"

TEST(TelemetryProviderTest, ReadsValidFields) {
    silence_arc::infra::GpuTelemetry tel;
    tel.SetLatencies(0.35f, 12.0f);
    tel.SetFramesDropped(7);
    auto d = tel.GetLatest();
    EXPECT_GE(d.gpu_utilization, 0.0f);
    EXPECT_LE(d.gpu_utilization, 1.0f);
    EXPECT_GE(d.memory_mb, 0.0f);
}
