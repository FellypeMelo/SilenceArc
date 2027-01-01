#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace silence_arc::infra {

struct AudioDevice { std::string name, id; };
struct VirtualMicInfo { int sink_idx = -1; std::string sink_name, mic_pair_name; };
struct FrameSlot { static constexpr size_t kHop = 480; std::array<float, kHop> data{}; int64_t ts_ns = 0; };

template <size_t Cap = 16>
class SpscFrameRing {
    static_assert((Cap & (Cap - 1)) == 0, "Cap must be power of two");
public:
    bool push(const FrameSlot& s) noexcept {
        uint32_t w = w_.load(std::memory_order_relaxed);
        if (w - r_.load(std::memory_order_acquire) >= Cap) return false;
        buf_[w & (Cap - 1)] = s; w_.store(w + 1, std::memory_order_release); return true;
    }
    bool pop(FrameSlot& out) noexcept {
        uint32_t r = r_.load(std::memory_order_relaxed);
        if (w_.load(std::memory_order_acquire) == r) return false;
        out = buf_[r & (Cap - 1)]; r_.store(r + 1, std::memory_order_release); return true;
    }
    bool drop_oldest() noexcept {
        uint32_t r = r_.load(std::memory_order_relaxed);
        if (w_.load(std::memory_order_acquire) == r) return false;
        r_.store(r + 1, std::memory_order_release); return true;
    }
    void reset() noexcept { r_.store(0, std::memory_order_relaxed); w_.store(0, std::memory_order_relaxed); }
    size_t size() const noexcept { return w_.load(std::memory_order_acquire) - r_.load(std::memory_order_acquire); }
private:
    std::array<FrameSlot, Cap> buf_{};
    alignas(64) std::atomic<uint32_t> w_{0};
    alignas(64) std::atomic<uint32_t> r_{0};
};

VirtualMicInfo FindVirtualMicSink(const std::vector<AudioDevice>& playback_devices);
int FindDefaultMonitorDevice(const std::vector<AudioDevice>& playback_devices);
bool LaunchVirtualMicInstaller(const std::string& script_path = "");

class AudioEngine {
public:
    using ProcessFn = std::function<void(const float* in, float* out, size_t n)>;
    static constexpr size_t kHop = FrameSlot::kHop;
    static constexpr uint32_t kSampleRate = 48000;

    AudioEngine();
    ~AudioEngine();

    void EnumerateDevices(std::vector<AudioDevice>& inputs, std::vector<AudioDevice>& outputs);
    void SetProcessFn(ProcessFn fn);
    void StartWorker();
    void StopWorker();
    void PushInputFrame(const float* samples, size_t n, int64_t ts_ns = 0);
    bool PopOutputFrame(FrameSlot& out);
    void ProcessBlockForTest(const float* in, float* out, uint32_t n) { OnAudioCallback(in, out, n); }
    size_t InputQueueDepth() const noexcept { return in_ring_.size(); }
    bool StartDevice(int input_idx, int output_idx);
    void StopDevice();
    bool IsDeviceRunning() const;
    uint64_t frames_dropped() const { return frames_dropped_.load(std::memory_order_relaxed); }
    void reset_counters() { frames_dropped_.store(0); e2e_ms_.store(0.0f); }
    float e2e_latency_ms() const { return e2e_ms_.load(std::memory_order_relaxed); }
    static int64_t NowNs();

private:
    void WorkerLoop();
    void OnAudioCallback(const float* in, float* out, uint32_t frame_count);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    ProcessFn process_fn_;
    std::mutex fn_mu_, wake_mu_;
    SpscFrameRing<16> in_ring_, out_ring_;
    std::array<float, kHop * 2> in_acc_{}, out_acc_{};
    size_t in_acc_len_ = 0, out_acc_pos_ = 0, out_acc_len_ = 0;
    std::atomic<bool> running_{false};
    std::thread worker_;
    std::condition_variable wake_cv_;
    std::atomic<uint64_t> frames_dropped_{0};
    std::atomic<float> e2e_ms_{0.0f};
};
} // namespace silence_arc::infra
