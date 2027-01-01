#include "silence_arc/sycl_engine.h"
#include "silence_arc/gpu_telemetry.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using silence_arc::infra::GpuTelemetry;
using silence_arc::infra::SyclEngine;

namespace {
constexpr size_t kHop = SyclEngine::kHop;
constexpr double kPi = 3.14159265358979323846;
double Pct(const std::vector<double>& s, double p) { return s.empty() ? 0.0 : s[static_cast<size_t>(p * (s.size() - 1))]; }
} // namespace

int main() {
    SyclEngine eng;
    if (!eng.Init()) {
        std::printf("[BENCH] No SYCL device -- skipping.\n");
        return 0;
    }
    GpuTelemetry tel(eng.device());
    std::vector<float> in(kHop), out(kHop);
    auto fill = [&](long long f) {
        for (size_t i = 0; i < kHop; ++i) {
            double t = static_cast<double>(f * static_cast<long long>(kHop) + i) / 48000.0;
            in[i] = static_cast<float>(0.3 * std::sin(2 * kPi * 220.0 * t) +
                                       0.2 * std::sin(2 * kPi * 700.0 * t) +
                                       0.1 * std::sin(2 * kPi * 2500.0 * t));
        }
    };

    eng.Reset();
    auto ws = std::chrono::high_resolution_clock::now();
    long long wf = 0;
    while (wf < 2000 || std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - ws).count() < 3000.0) {
        fill(wf++); eng.ProcessFrame(in.data(), out.data());
    }

    constexpr int kMeasured = 10000;
    std::vector<double> lat;
    lat.reserve(kMeasured);
    for (int f = 0; f < kMeasured; ++f) {
        fill(wf + f);
        auto t0 = std::chrono::high_resolution_clock::now();
        eng.ProcessFrame(in.data(), out.data());
        lat.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }

    double avg = std::accumulate(lat.begin(), lat.end(), 0.0) / lat.size();
    std::sort(lat.begin(), lat.end());
    double p50 = Pct(lat, 0.50), p90 = Pct(lat, 0.90), p99 = Pct(lat, 0.99), mx = lat.back();
    float vram = tel.ReadVramMbNow();
    double rtf = avg / 10.0;

    std::printf("[BENCH] backend=%s fp16=%d graph=%d frames=%d avg=%.3f ms p50=%.3f p90=%.3f p99=%.3f max=%.3f ms RTF=%.4f vram=%.1f MB\n",
                eng.backend_name().c_str(), eng.is_fp16_active() ? 1 : 0, eng.is_graph_active() ? 1 : 0,
                kMeasured, avg, p50, p90, p99, mx, rtf, vram);

    if (p99 > 10.0) {
        std::printf("[BENCH] FAIL: p99 %.3f ms exceeds 10 ms real-time budget.\n", p99);
        return 1;
    }
    return 0;
}
