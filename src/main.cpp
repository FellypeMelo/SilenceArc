#include "silence_arc/app_ui.h"
#include "silence_arc/audio_engine.h"
#include "silence_arc/domain/audio_metrics.h"
#include "silence_arc/gpu_telemetry.h"
#include "silence_arc/infrastructure/deep_filter_adapter.h"
#include "silence_arc/infrastructure/wav_loader.h"
#include "silence_arc/sycl_engine.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using namespace silence_arc::infra;
using json = nlohmann::json;
using silence_arc::domain::AudioMetrics;
using silence_arc::domain::INoiseSuppressor;
using silence_arc::infrastructure::DeepFilterAdapter;
using silence_arc::infrastructure::WavData;
using silence_arc::infrastructure::WavLoader;
using silence_arc::infrastructure::WavWriter;

namespace {
std::filesystem::path RepoRoot() { auto p = std::filesystem::current_path(); return p.filename() == "build" ? p.parent_path() : p; }
int FindByName(const std::vector<AudioDevice>& devs, const std::string& name) {
    for (size_t i = 0; i < devs.size(); ++i) if (devs[i].name == name) return static_cast<int>(i);
    return -1;
}
std::unique_ptr<INoiseSuppressor> MakeSup(SyclEngine*& gpu_out, std::string& label) {
    auto gpu = std::make_unique<SyclEngine>();
    if (gpu->Init()) {
        gpu_out = gpu.get();
        label = (gpu->backend_name() == "level_zero" ? "Arc B580" : gpu->backend_name()) +
                " · " + (gpu->is_fp16_active() ? "FP16" : "FP32") + (gpu->is_graph_active() ? " · Graph" : "");
        return gpu;
    }
    auto cpu = std::make_unique<DeepFilterAdapter>();
    cpu->Init((RepoRoot() / "DeepFilterNet" / "models" / "DeepFilterNet3_onnx.tar.gz").string());
    gpu_out = nullptr; label = "CPU (tract)"; return cpu;
}
void LoadCfg(const std::filesystem::path& p, UIState& st) {
    std::ifstream f(p); if (!f) return;
    try {
        auto j = json::parse(f);
        st.noise_suppression_enabled = j.value("enabled", st.noise_suppression_enabled);
        st.df_enabled = j.value("df", st.df_enabled);
        st.pro_quality_enabled = j.value("pro", st.pro_quality_enabled);
        st.hpf_enabled = j.value("hpf", st.hpf_enabled);
        st.pf_beta = j.value("pf_beta", st.pf_beta);
        st.lsnr_gate_db = j.value("lsnr_db", st.lsnr_gate_db);
        st.input_gain_db = j.value("in_gain_db", st.input_gain_db);
        st.output_boost_db = j.value("out_boost_db", st.output_boost_db);
        st.suppression_limit_db = j.value("limit_db", st.suppression_limit_db);
        st.speaker_limit_db = j.value("spk_limit_db", st.speaker_limit_db);
        st.start_minimized = j.value("start_min", st.start_minimized);
        st.transparency = j.value("alpha", st.transparency);
        if (auto i = FindByName(st.input_devices, j.value("in_dev", "")); i >= 0) st.selected_input = i;
        if (auto o = FindByName(st.output_devices, j.value("out_dev", "")); o >= 0) st.selected_output = o;
        if (auto m = FindByName(st.output_devices, j.value("mon_dev", "")); m >= 0) st.selected_monitor = m;
    } catch (...) {}
}
void SaveCfg(const std::filesystem::path& p, const UIState& st) {
    auto name_of = [](const std::vector<AudioDevice>& d, int idx) { return (idx >= 0 && idx < static_cast<int>(d.size())) ? d[idx].name : ""; };
    json j = {{"enabled", st.noise_suppression_enabled}, {"df", st.df_enabled}, {"pro", st.pro_quality_enabled},
              {"hpf", st.hpf_enabled}, {"pf_beta", st.pf_beta}, {"lsnr_db", st.lsnr_gate_db},
              {"in_gain_db", st.input_gain_db}, {"out_boost_db", st.output_boost_db},
              {"limit_db", st.suppression_limit_db},
              {"spk_limit_db", st.speaker_limit_db}, {"start_min", st.start_minimized}, {"alpha", st.transparency},
              {"in_dev", name_of(st.input_devices, st.selected_input)},
              {"out_dev", name_of(st.output_devices, st.selected_output)},
              {"mon_dev", name_of(st.output_devices, st.selected_monitor)}};
    std::ofstream f(p); if (f) f << j.dump(2);
}
} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--install-virtual-mic") == 0) return LaunchVirtualMicInstaller() ? 0 : 1;
    SyclEngine* gpu = nullptr; std::string label;
    auto sup = MakeSup(gpu, label);
    const size_t hop = sup->GetFrameLength();

    if (argc >= 2 && std::strcmp(argv[1], "--headless-check") == 0) {
        std::vector<float> in(hop, 0.1f), out(hop, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) sup->ProcessFrame(in.data(), out.data());
        double avg = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100.0;
        std::cout << "[HEADLESS] backend=" << (gpu && gpu->backend_name() == "level_zero" ? "Level-Zero V2" : label)
                  << (gpu && gpu->is_graph_active() ? " | Graph" : "") << " device=" << (gpu ? gpu->device_name() : "CPU")
                  << " avg_ms=" << avg << std::endl;
        return 0;
    }
    if (argc >= 4 && std::strcmp(argv[1], "--denoise-wav") == 0) {
        WavData w; if (!WavLoader::Load(argv[2], w)) return 1;
        std::vector<float> out(w.samples.size(), 0.0f); size_t fr = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i + hop <= w.samples.size(); i += hop, ++fr) sup->ProcessFrame(&w.samples[i], &out[i]);
        double avg = fr ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / fr : 0.0;
        float red = AudioMetrics::CalculateDbReduction(w.samples, out); w.samples = std::move(out);
        if (!WavWriter::Save(argv[3], w)) return 1;
        std::cout << "[DENOISE] backend=" << label << " frames=" << fr << " avg_ms=" << avg << " db_red=" << red << std::endl;
        return 0;
    }

    auto cfg_path = RepoRoot() / "config.json";
    AppUI ui; if (!ui.Init("SilenceArc", 460, 710)) return 1;
    ui.GetState().backend_label = gpu ? "Intel Arc" : "CPU";
    GpuTelemetry tel(gpu ? gpu->device() : nullptr);
    AudioEngine audio, spk_audio;
    std::unique_ptr<INoiseSuppressor> spk_sup; SyclEngine* spk_gpu = nullptr;

    auto refresh = [&]() {
        auto& st = ui.GetState();
        audio.EnumerateDevices(st.input_devices, st.output_devices);
        st.virtual_mic = FindVirtualMicSink(st.output_devices);
        if (st.selected_input < 0 && !st.input_devices.empty()) st.selected_input = 0;
        if (st.virtual_mic.sink_idx >= 0) st.selected_output = st.virtual_mic.sink_idx;
        else if (st.selected_output < 0 && !st.output_devices.empty()) st.selected_output = 0;
        if (st.selected_monitor < 0) st.selected_monitor = FindDefaultMonitorDevice(st.output_devices);
    };
    refresh(); LoadCfg(cfg_path, ui.GetState()); ui.SetTransparency(ui.GetState().transparency);

    audio.SetProcessFn([&](const float* in, float* out, size_t n) {
        auto t0 = std::chrono::steady_clock::now(); auto& st = ui.GetState();
        if (st.noise_suppression_enabled) {
            sup->SetAttenuationLimit(st.suppression_limit_db);
            sup->SetDeepFilteringEnabled(st.df_enabled);
            if (gpu) {
                gpu->SetPostFilterBeta(st.pro_quality_enabled ? st.pf_beta : 0.0f);
                gpu->SetLsnrGateThreshold(st.pro_quality_enabled ? st.lsnr_gate_db : -100.0f);
                gpu->SetHighPassEnabled(st.pro_quality_enabled && st.hpf_enabled);
                gpu->SetInputGainDb(st.input_gain_db);
                gpu->SetOutputBoostDb(st.output_boost_db);
            }
            sup->ProcessFrame(in, out);
        }
        else std::memcpy(out, in, n * 4);
        tel.SetLatencies(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count(), audio.e2e_latency_ms());
        tel.SetFramesDropped(audio.frames_dropped());
        std::vector<float> vi(in, in + n), vo(out, out + n);
        ui.UpdateSignalLevels(AudioMetrics::CalculateRMS(vi), AudioMetrics::CalculateRMS(vo), AudioMetrics::CalculateDbReduction(vi, vo));
    });

    int cur_in = -1, cur_out = -1, spk_in = -1, spk_out = -1;
    while (!ui.ShouldClose()) {
        ui.BeginFrame(); auto& st = ui.GetState();
        if (st.request_install_vmic) { st.request_install_vmic = false; LaunchVirtualMicInstaller(); }
        if (st.request_refresh_devices) { st.request_refresh_devices = false; refresh(); }
        int eff_out = st.monitor_self_enabled ? st.selected_monitor : st.selected_output;
        if ((st.selected_input != cur_in || eff_out != cur_out) && st.selected_input >= 0 && eff_out >= 0)
            if (audio.StartDevice(st.selected_input, eff_out)) { cur_in = st.selected_input; cur_out = eff_out; }
        if (st.speaker_denoise_enabled && st.selected_spk_in >= 0 && st.selected_spk_out >= 0) {
            if (!spk_sup) {
                std::string tmp; spk_sup = MakeSup(spk_gpu, tmp);
                spk_audio.SetProcessFn([&](const float* in, float* out, size_t) {
                    spk_sup->SetAttenuationLimit(ui.GetState().speaker_limit_db); spk_sup->ProcessFrame(in, out);
                });
            }
            if (st.selected_spk_in != spk_in || st.selected_spk_out != spk_out)
                if (spk_audio.StartDevice(st.selected_spk_in, st.selected_spk_out)) { spk_in = st.selected_spk_in; spk_out = st.selected_spk_out; }
        } else if (spk_audio.IsDeviceRunning()) { spk_audio.StopDevice(); spk_audio.StopWorker(); spk_sup.reset(); spk_in = spk_out = -1; }
        ui.UpdateTelemetry(tel.GetLatest()); ui.Render(); ui.EndFrame();
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    SaveCfg(cfg_path, ui.GetState());
    spk_audio.StopDevice(); spk_audio.StopWorker(); audio.StopDevice(); audio.StopWorker(); ui.Shutdown();
    return 0;
}
