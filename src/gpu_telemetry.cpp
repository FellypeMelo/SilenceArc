#include "silence_arc/gpu_telemetry.h"
#include "silence_arc/log.h"
#include <level_zero/ze_api.h>
#include <dxgi1_4.h>
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <vector>

#pragma comment(lib, "dxgi.lib")

namespace silence_arc::infra {

GpuTelemetry::GpuTelemetry(const sycl::device* existing_device) {
    SetEnvironmentVariableA("ZES_ENABLE_SYSMAN", "1");
    InitSysman(existing_device);
    running_.store(true);
    worker_ = std::thread(&GpuTelemetry::PollLoop, this);
}

GpuTelemetry::~GpuTelemetry() {
    running_.store(false);
    if (worker_.joinable()) worker_.join();
    if (dxgi_adapter3_) { static_cast<IDXGIAdapter3*>(dxgi_adapter3_)->Release(); dxgi_adapter3_ = nullptr; }
}

void GpuTelemetry::InitSysman(const sycl::device* existing) {
    try {
        sycl::device dev;
        bool found = false;
        if (existing && existing->get_backend() == sycl::backend::ext_oneapi_level_zero) {
            dev = *existing;
            found = true;
        } else {
            for (auto& pl : sycl::platform::get_platforms()) {
                if (pl.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
                for (auto& d : pl.get_devices()) {
                    if (d.is_gpu() && d.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos) {
                        dev = d; found = true; break;
                    }
                }
                if (found) break;
            }
        }
        if (!found) return;

        auto h_ze = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        if (!h_ze) return;
        h_dev_ = reinterpret_cast<zes_device_handle_t>(h_ze);

        uint32_t ne = 0;
        if (zesDeviceEnumEngineGroups(h_dev_, &ne, nullptr) == ZE_RESULT_SUCCESS && ne > 0) {
            std::vector<zes_engine_handle_t> engs(ne);
            if (zesDeviceEnumEngineGroups(h_dev_, &ne, engs.data()) == ZE_RESULT_SUCCESS) {
                for (auto e : engs) {
                    zes_engine_properties_t pr{}; pr.stype = ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES;
                    if (zesEngineGetProperties(e, &pr) == ZE_RESULT_SUCCESS && pr.type == ZES_ENGINE_GROUP_ALL) {
                        h_eng_ = e; break;
                    }
                }
                if (!h_eng_) h_eng_ = engs[0];
            }
        }
        uint32_t nm = 0;
        if (zesDeviceEnumMemoryModules(h_dev_, &nm, nullptr) == ZE_RESULT_SUCCESS && nm > 0) {
            std::vector<zes_mem_handle_t> mems(nm);
            if (zesDeviceEnumMemoryModules(h_dev_, &nm, mems.data()) == ZE_RESULT_SUCCESS) h_mem_ = mems[0];
        }
        sysman_ok_ = (h_eng_ != nullptr || h_mem_ != nullptr);
        SA_LOG_INFO("[Telemetry] Sysman active on " << dev.get_info<sycl::info::device::name>());
    } catch (...) {
        sysman_ok_ = false;
    }
    IDXGIFactory4* fac = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{}; ad->GetDesc1(&desc);
            if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && (desc.VendorId == 0x8086 || !dxgi_adapter3_)) {
                IDXGIAdapter3* a3 = nullptr;
                if (SUCCEEDED(ad->QueryInterface(IID_PPV_ARGS(&a3)))) {
                    if (dxgi_adapter3_) static_cast<IDXGIAdapter3*>(dxgi_adapter3_)->Release();
                    dxgi_adapter3_ = a3;
                    if (desc.VendorId == 0x8086) { ad->Release(); break; }
                }
            }
            ad->Release();
        }
        fac->Release();
    }
}

float GpuTelemetry::ReadVramMbNow() const {
    if (dxgi_adapter3_) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(static_cast<IDXGIAdapter3*>(dxgi_adapter3_)->QueryVideoMemoryInfo(
                0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
            return static_cast<float>(info.CurrentUsage) / (1024.0f * 1024.0f);
    }
    if (!h_mem_) return 0.0f;
    zes_mem_state_t st{}; st.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
    if (zesMemoryGetState(h_mem_, &st) == ZE_RESULT_SUCCESS && st.size > 0)
        return static_cast<float>(st.size - st.free) / (1024.0f * 1024.0f);
    return 0.0f;
}

void GpuTelemetry::Sample() {
    TelemetryData d;
    if (h_eng_) {
        zes_engine_stats_t st{};
        if (zesEngineGetActivity(h_eng_, &st) == ZE_RESULT_SUCCESS) {
            if (last_ts_ != 0 && st.timestamp > last_ts_) {
                float u = static_cast<float>(st.activeTime - last_stats_.activeTime) /
                          static_cast<float>(st.timestamp - last_ts_);
                d.gpu_utilization = std::clamp(u, 0.0f, 1.0f);
            }
            last_stats_ = st;
            last_ts_ = st.timestamp;
        }
    }
    d.memory_mb = ReadVramMbNow();
    d.gpu_latency_ms = gpu_ms_.load(std::memory_order_relaxed);
    d.e2e_latency_ms = e2e_ms_.load(std::memory_order_relaxed);
    d.frames_dropped = dropped_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> l(mu_);
    data_ = d;
}

TelemetryData GpuTelemetry::GetLatest() const {
    std::lock_guard<std::mutex> l(mu_);
    return data_;
}

void GpuTelemetry::PollLoop() {
    while (running_.load(std::memory_order_relaxed)) {
        try { Sample(); } catch (...) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }
}

} // namespace silence_arc::infra
