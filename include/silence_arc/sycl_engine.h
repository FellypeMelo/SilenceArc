#pragma once
#include "silence_arc/domain/noise_suppressor.h"
#include <dnnl.hpp>
#include <oneapi/mkl/dft.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <complex>
#include <memory>
#include <optional>
#include <string>

namespace silence_arc::infra {
class Df3Net;

template <typename T>
struct UsmBuf {
    T* ptr = nullptr;
    sycl::queue* q = nullptr;
    UsmBuf() = default;
    ~UsmBuf() { if (ptr && q) sycl::free(ptr, *q); }
    UsmBuf(const UsmBuf&) = delete;
    UsmBuf& operator=(const UsmBuf&) = delete;
    void alloc(size_t n, sycl::queue& queue, bool host = false) {
        if (ptr && q) sycl::free(ptr, *q);
        q = &queue;
        ptr = host ? sycl::malloc_host<T>(n, queue) : sycl::malloc_device<T>(n, queue);
    }
};

class SyclEngine final : public domain::INoiseSuppressor {
public:
    static constexpr size_t kFft = 960, kHop = 480, kFreq = kFft / 2 + 1;
    static constexpr size_t kDfOrder = 5, kNbErb = 32, kNbDf = 96;

    SyclEngine();
    ~SyclEngine() override;

    bool Init(const std::string& weights_dir = "") override;
    size_t GetFrameLength() const override { return kHop; }
    float ProcessFrame(const float* input, float* output) override;
    void SetAttenuationLimit(float limit_db) override;
    void SetDeepFilteringEnabled(bool enabled) override { m_df_enabled = enabled; }
    void SetPostFilterBeta(float beta) { m_pf_beta = beta < 0.0f ? 0.0f : (beta > 0.1f ? 0.1f : beta); }
    void SetLsnrGateThreshold(float db) { m_lsnr_thresh = db; }
    void SetHighPassEnabled(bool enabled) { m_hpf_enabled = enabled; }
    void SetInputGainDb(float db);
    void SetOutputBoostDb(float db);
    void SetProQualityMode(bool enabled) {
        m_pf_beta = enabled ? 0.015f : 0.0f;
        m_lsnr_thresh = enabled ? -14.0f : -100.0f;
        m_hpf_enabled = enabled;
        m_silence_skip = enabled;
        if (!enabled) { m_in_gain = 1.0f; m_out_gain = 1.0f; }
    }
    void Reset();

    const std::string& device_name() const { return m_device_name; }
    const std::string& backend_name() const { return m_backend_name; }
    const sycl::device* device() const { return m_queue ? &m_device : nullptr; }
    bool is_graph_active() const { return m_graph_active; }
    bool is_fp16_active() const { return m_fp16_active; }
    bool is_initialized() const { return m_initialized; }
    Df3Net* net() { return m_net.get(); }
    void read_norm_state(float* erb_mean32, float* df_var96) const;

private:
    using DftDesc = oneapi::mkl::dft::descriptor<oneapi::mkl::dft::precision::SINGLE, oneapi::mkl::dft::domain::REAL>;
    void submit_pipeline();
    bool try_build_graph();
    void init_buffers(const std::string& weights_dir);

    bool m_initialized = false, m_graph_active = false, m_fp16_active = false, m_df_enabled = true;
    bool m_hpf_enabled = true, m_silence_skip = true;
    int m_silence_frames = 0;
    float m_dry_mix = 0.0f, m_pf_beta = 0.015f, m_lsnr_thresh = -14.0f;
    float m_in_gain = 1.0f, m_out_gain = 1.0f;
    float m_hpf_z1 = 0.0f, m_hpf_z2 = 0.0f;
    std::string m_device_name = "Not Initialized", m_backend_name = "none";
    sycl::device m_device;
    std::optional<sycl::queue> m_queue;
    std::unique_ptr<dnnl::engine> m_dnnl_eng;
    std::unique_ptr<dnnl::stream> m_dnnl_st;
    std::unique_ptr<Df3Net> m_net;
    std::unique_ptr<DftDesc> m_fft, m_ifft;
    std::optional<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> m_exec_graph;
    UsmBuf<float> m_h_in, m_h_out, m_h_params, m_window, m_analysis_prev, m_synth;
    UsmBuf<float> m_fft_in, m_recon, m_erb_fb, m_erb_inv_fb, m_erb_mean, m_df_var, m_gate_state;
    UsmBuf<std::complex<float>> m_freq, m_filt_freq, m_freq_hist;
};
} // namespace silence_arc::infra

extern "C" {
    bool sycl_init();
    void sycl_process(const float* input, float* output, size_t size);
    void sycl_get_device_name(char* buffer, size_t max_size);
    const char* sycl_get_backend_name();
    void sycl_set_df_enabled(bool enabled);
    void sycl_set_attenuation_limit(float limit_db);
    void sycl_reset();
}
