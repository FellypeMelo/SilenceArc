#include "silence_arc/audio_engine.h"
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#include <windows.h>
#include <shellapi.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace silence_arc::infra {

VirtualMicInfo FindVirtualMicSink(const std::vector<AudioDevice>& playback_devices) {
    static const char* kPats[] = {"cable input", "silencearc virtual", "voicemeeter input", "virtual audio cable", "blackhole"};
    for (size_t i = 0; i < playback_devices.size(); ++i) {
        std::string low = playback_devices[i].name;
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        for (const char* pat : kPats) {
            if (low.find(pat) != std::string::npos) {
                std::string pair = (low.find("cable input") != std::string::npos) ? "CABLE Output (VB-Audio Virtual Cable)"
                                 : (low.find("voicemeeter input") != std::string::npos) ? "Voicemeeter Out"
                                 : playback_devices[i].name;
                return {static_cast<int>(i), playback_devices[i].name, pair};
            }
        }
    }
    return {};
}

int FindDefaultMonitorDevice(const std::vector<AudioDevice>& playback_devices) {
    int vmic = FindVirtualMicSink(playback_devices).sink_idx;
    for (size_t i = 0; i < playback_devices.size(); ++i)
        if (static_cast<int>(i) != vmic) return static_cast<int>(i);
    return playback_devices.empty() ? -1 : 0;
}

bool LaunchVirtualMicInstaller(const std::string& script_path) {
    std::filesystem::path sp = script_path.empty() ? std::filesystem::current_path() / "scripts" / "setup_virtual_mic.ps1" : script_path;
    if (!std::filesystem::exists(sp)) sp = std::filesystem::current_path().parent_path() / "scripts" / "setup_virtual_mic.ps1";
    std::wstring args = L"-NoProfile -ExecutionPolicy Bypass -File \"" + sp.wstring() + L"\"";
    return reinterpret_cast<intptr_t>(ShellExecuteW(nullptr, L"runas", L"powershell.exe", args.c_str(), nullptr, SW_SHOWNORMAL)) > 32;
}

int64_t AudioEngine::NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct AudioEngine::Impl {
    ma_context ctx{}; ma_device dev{}; bool ctx_ok = false, dev_ok = false; AudioEngine* owner = nullptr;
    bool ensure_ctx() { return ctx_ok || (ctx_ok = (ma_context_init(nullptr, 0, nullptr, &ctx) == MA_SUCCESS)); }
    static void DataCb(ma_device* d, void* out, const void* in, ma_uint32 n) {
        auto* self = static_cast<Impl*>(d->pUserData);
        if (self && self->owner && in && out) self->owner->OnAudioCallback(static_cast<const float*>(in), static_cast<float*>(out), n);
    }
};

AudioEngine::AudioEngine() : impl_(std::make_unique<Impl>()) { impl_->owner = this; }
AudioEngine::~AudioEngine() { StopDevice(); StopWorker(); if (impl_->ctx_ok) ma_context_uninit(&impl_->ctx); }

void AudioEngine::EnumerateDevices(std::vector<AudioDevice>& inputs, std::vector<AudioDevice>& outputs) {
    inputs.clear(); outputs.clear();
    if (!impl_->ensure_ctx()) return;
    ma_device_info *pb = nullptr, *cp = nullptr; ma_uint32 pb_n = 0, cp_n = 0;
    if (ma_context_get_devices(&impl_->ctx, &pb, &pb_n, &cp, &cp_n) != MA_SUCCESS) return;
    for (ma_uint32 i = 0; i < cp_n; ++i) inputs.push_back({cp[i].name, std::to_string(i)});
    for (ma_uint32 i = 0; i < pb_n; ++i) outputs.push_back({pb[i].name, std::to_string(i)});
}

void AudioEngine::SetProcessFn(ProcessFn fn) { std::lock_guard<std::mutex> l(fn_mu_); process_fn_ = std::move(fn); }

void AudioEngine::StartWorker() {
    if (running_.exchange(true)) return;
    worker_ = std::thread(&AudioEngine::WorkerLoop, this);
    SetThreadPriority(reinterpret_cast<HANDLE>(worker_.native_handle()), THREAD_PRIORITY_TIME_CRITICAL);
}

void AudioEngine::StopWorker() {
    if (!running_.exchange(false)) return;
    wake_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void AudioEngine::PushInputFrame(const float* samples, size_t n, int64_t ts_ns) {
    FrameSlot s; s.ts_ns = ts_ns > 0 ? ts_ns : NowNs();
    std::memcpy(s.data.data(), samples, std::min(n, kHop) * 4);
    if (!in_ring_.push(s)) { in_ring_.drop_oldest(); frames_dropped_.fetch_add(1, std::memory_order_relaxed); in_ring_.push(s); }
    wake_cv_.notify_one();
}

bool AudioEngine::PopOutputFrame(FrameSlot& out) { return out_ring_.pop(out); }

void AudioEngine::WorkerLoop() {
    FrameSlot in_s, out_s;
    while (running_.load(std::memory_order_relaxed)) {
        if (!in_ring_.pop(in_s)) {
            std::unique_lock<std::mutex> l(wake_mu_);
            wake_cv_.wait_for(l, std::chrono::milliseconds(2), [this] { return !running_.load(std::memory_order_relaxed) || in_ring_.size() > 0; });
            continue;
        }
        out_s.ts_ns = in_s.ts_ns;
        {
            std::lock_guard<std::mutex> l(fn_mu_);
            if (process_fn_) process_fn_(in_s.data.data(), out_s.data.data(), kHop);
            else out_s.data = in_s.data;
        }
        if (!out_ring_.push(out_s)) { out_ring_.drop_oldest(); frames_dropped_.fetch_add(1, std::memory_order_relaxed); out_ring_.push(out_s); }
    }
}

void AudioEngine::OnAudioCallback(const float* in, float* out, uint32_t count) {
    const int64_t now = NowNs();
    for (size_t off = 0; off < count;) {
        size_t take = std::min(static_cast<size_t>(count) - off, in_acc_.size() - in_acc_len_);
        std::memcpy(in_acc_.data() + in_acc_len_, in + off, take * 4);
        in_acc_len_ += take; off += take;
        while (in_acc_len_ >= kHop) {
            PushInputFrame(in_acc_.data(), kHop, now);
            in_acc_len_ -= kHop;
            if (in_acc_len_ > 0) std::memmove(in_acc_.data(), in_acc_.data() + kHop, in_acc_len_ * 4);
        }
    }
    std::memset(out, 0, count * 4);
    for (size_t wr = 0; wr < count;) {
        if (out_acc_pos_ >= out_acc_len_) {
            FrameSlot done; if (!out_ring_.pop(done)) break;
            std::memcpy(out_acc_.data(), done.data.data(), kHop * 4);
            out_acc_pos_ = 0; out_acc_len_ = kHop;
            if (done.ts_ns > 0) {
                float ms = static_cast<float>(now - done.ts_ns) * 1e-6f, p = e2e_ms_.load(std::memory_order_relaxed);
                e2e_ms_.store(p == 0.0f ? ms : p * 0.9f + ms * 0.1f, std::memory_order_relaxed);
            }
        }
        size_t take = std::min(static_cast<size_t>(count) - wr, out_acc_len_ - out_acc_pos_);
        std::memcpy(out + wr, out_acc_.data() + out_acc_pos_, take * 4);
        out_acc_pos_ += take; wr += take;
    }
}

bool AudioEngine::StartDevice(int in_idx, int out_idx) {
    StopDevice();
    if (!impl_->ensure_ctx()) return false;
    ma_device_info *pb = nullptr, *cp = nullptr; ma_uint32 pb_n = 0, cp_n = 0;
    if (ma_context_get_devices(&impl_->ctx, &pb, &pb_n, &cp, &cp_n) != MA_SUCCESS) return false;
    in_ring_.reset(); out_ring_.reset(); in_acc_len_ = out_acc_pos_ = out_acc_len_ = 0;
    StartWorker();
    ma_device_config cfg = ma_device_config_init(ma_device_type_duplex);
    if (in_idx >= 0 && static_cast<ma_uint32>(in_idx) < cp_n) cfg.capture.pDeviceID = &cp[in_idx].id;
    if (out_idx >= 0 && static_cast<ma_uint32>(out_idx) < pb_n) cfg.playback.pDeviceID = &pb[out_idx].id;
    cfg.capture.format = cfg.playback.format = ma_format_f32;
    cfg.capture.channels = cfg.playback.channels = 1;
    cfg.capture.shareMode = ma_share_mode_shared;
    cfg.sampleRate = kSampleRate; cfg.periodSizeInFrames = static_cast<ma_uint32>(kHop);
    cfg.dataCallback = Impl::DataCb; cfg.pUserData = impl_.get();
    if (ma_device_init(&impl_->ctx, &cfg, &impl_->dev) != MA_SUCCESS) return false;
    if (ma_device_start(&impl_->dev) != MA_SUCCESS) { ma_device_uninit(&impl_->dev); return false; }
    impl_->dev_ok = true; return true;
}

void AudioEngine::StopDevice() {
    if (impl_->dev_ok) { impl_->dev.pUserData = nullptr; ma_device_uninit(&impl_->dev); impl_->dev_ok = false; }
}
bool AudioEngine::IsDeviceRunning() const { return impl_->dev_ok; }
} // namespace silence_arc::infra
