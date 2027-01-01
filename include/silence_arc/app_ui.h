#pragma once
#include "silence_arc/audio_engine.h"
#include "silence_arc/gpu_telemetry.h"
#include <string>
#include <vector>

namespace silence_arc::infra {

struct UIState {
    bool noise_suppression_enabled = true, df_enabled = true, monitor_self_enabled = false;
    bool speaker_denoise_enabled = false, start_minimized = false;
    bool pro_quality_enabled = true, hpf_enabled = true;
    bool request_refresh_devices = false, request_install_vmic = false;
    float suppression_limit_db = 40.0f, speaker_limit_db = 40.0f;
    float pf_beta = 0.015f, lsnr_gate_db = -14.0f;
    float input_gain_db = 6.0f, output_boost_db = 6.0f;
    float input_level = 0.0f, output_level = 0.0f, db_reduction = 0.0f, transparency = 1.0f;
    std::string backend_label = "CPU (tract)";
    TelemetryData telemetry{};
    int selected_input = -1, selected_output = -1, selected_monitor = -1;
    int selected_spk_in = -1, selected_spk_out = -1;
    std::vector<AudioDevice> input_devices, output_devices;
    VirtualMicInfo virtual_mic{};
};

class AppUI {
public:
    AppUI();
    ~AppUI();
    bool Init(const std::string& title = "SilenceArc", int w = 460, int h = 710);
    void Shutdown();
    bool ShouldClose() const;
    void BeginFrame();
    void Render();
    void EndFrame();
    void ShowWindow(bool show);
    void SetTransparency(float alpha);
    void UpdateSignalLevels(float in_rms, float out_rms, float reduction_db);
    void UpdateTelemetry(TelemetryData d) { state_.telemetry = d; }
    UIState& GetState() { return state_; }
    const UIState& GetState() const { return state_; }
private:
    bool CreateD3D();
    void CleanupD3D();
    void TrayIcon(bool add);
    UIState state_{};
    void *hwnd_ = nullptr, *device_ = nullptr, *ctx_ = nullptr, *swap_ = nullptr, *rtv_ = nullptr;
    void *font_title_ = nullptr, *font_sub_ = nullptr;
    float smooth_level_ = 0.0f;
    int w_ = 460, h_ = 710;
    bool init_ = false;
};
} // namespace silence_arc::infra
