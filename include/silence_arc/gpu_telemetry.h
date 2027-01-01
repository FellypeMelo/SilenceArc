#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <level_zero/zes_api.h>
#include <sycl/sycl.hpp>

namespace silence_arc::infra {

struct TelemetryData {
    float gpu_utilization = 0.0f, gpu_latency_ms = 0.0f, e2e_latency_ms = 0.0f, memory_mb = 0.0f;
    uint64_t frames_dropped = 0;
};

class GpuTelemetry {
public:
    explicit GpuTelemetry(const sycl::device* existing_device = nullptr);
    ~GpuTelemetry();
    TelemetryData GetLatest() const;
    float ReadVramMbNow() const;
    bool is_sysman_active() const { return sysman_ok_; }
    void SetLatencies(float gpu_ms, float e2e_ms) { gpu_ms_.store(gpu_ms); e2e_ms_.store(e2e_ms); }
    void SetFramesDropped(uint64_t n) { dropped_.store(n); }
private:
    void InitSysman(const sycl::device* existing);
    void Sample();
    void PollLoop();
    bool sysman_ok_ = false;
    zes_device_handle_t h_dev_ = nullptr;
    zes_engine_handle_t h_eng_ = nullptr;
    zes_mem_handle_t h_mem_ = nullptr;
    void* dxgi_adapter3_ = nullptr;
    zes_engine_stats_t last_stats_{};
    uint64_t last_ts_ = 0;
    mutable std::mutex mu_;
    TelemetryData data_{};
    std::atomic<float> gpu_ms_{0.0f}, e2e_ms_{0.0f};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<bool> running_{false};
    std::thread worker_;
};
} // namespace silence_arc::infra
