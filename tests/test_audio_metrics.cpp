#include <gtest/gtest.h>
#include "silence_arc/domain/audio_metrics.h"
#include <vector>

using silence_arc::domain::AudioMetrics;

TEST(AudioMetricsTest, RmsAndDbReduction) {
    std::vector<float> silence(480, 0.0f), full(480, 1.0f), half(480, 0.5f);
    EXPECT_FLOAT_EQ(AudioMetrics::CalculateRMS(silence), 0.0f);
    EXPECT_FLOAT_EQ(AudioMetrics::CalculateRMS(full), 1.0f);
    EXPECT_NEAR(AudioMetrics::CalculateDbReduction(full, half), 6.0206f, 1e-3f);
    EXPECT_FLOAT_EQ(AudioMetrics::CalculateDbReduction(full, silence), 100.0f);
    EXPECT_FLOAT_EQ(AudioMetrics::CalculateRMSE(full, full), 0.0f);
    EXPECT_FLOAT_EQ(AudioMetrics::CalculateRMSE(full, half), 0.5f);
}
