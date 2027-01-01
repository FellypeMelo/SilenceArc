#include "silence_arc/sycl_engine.h"
#include "silence_arc/df3_net.h"
#include "silence_arc/domain/attenuation_limit.h"
#include "silence_arc/log.h"
#include <dnnl_sycl.hpp>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>

namespace silence_arc::infra {
namespace sycl_exp = sycl::ext::oneapi::experimental;

namespace {
bool env_flag(const char* name) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    const char* v = std::getenv(name);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
    return v && v[0] != '\0' && v[0] != '0';
}

std::filesystem::path resolve_weights_dir(const std::string& hint) {
    if (!hint.empty() && std::filesystem::exists(hint + "/metadata.json")) return hint;
    auto p = std::filesystem::current_path();
    return (p.filename() == "build" ? p.parent_path() : p) / "models" / "df3_weights";
}

bool pick_device(sycl::device& out, std::string& backend_out) {
    auto plats = sycl::platform::get_platforms();
    auto match = [&](bool want_l0, bool want_arc) {
        for (auto& pl : plats) {
            bool is_l0 = (pl.get_backend() == sycl::backend::ext_oneapi_level_zero);
            if (is_l0 != want_l0) continue;
            for (auto& d : pl.get_devices()) {
                if (!d.is_gpu()) continue;
                if (want_arc && d.get_info<sycl::info::device::name>().find("Arc") == std::string::npos) continue;
                out = d; backend_out = is_l0 ? "level_zero" : "opencl"; return true;
            }
        }
        return false;
    };
    if (match(true, true) || match(true, false) || match(false, true) || match(false, false)) return true;
    try {
        out = sycl::device(sycl::default_selector_v);
        backend_out = (out.get_backend() == sycl::backend::ext_oneapi_level_zero) ? "level_zero" : "default";
        return true;
    } catch (...) { return false; }
}
} // namespace

SyclEngine::SyclEngine() = default;
SyclEngine::~SyclEngine() = default;

bool SyclEngine::Init(const std::string& weights_dir) {
    if (m_initialized) return true;
    try {
        if (!pick_device(m_device, m_backend_name)) return false;
        m_queue.emplace(m_device, sycl::property::queue::in_order());
        m_device_name = m_device.get_info<sycl::info::device::name>();
        const bool want_fp16 = env_flag("SILENCEARC_FP16") && m_device.has(sycl::aspect::fp16);
        m_dnnl_eng = std::make_unique<dnnl::engine>(dnnl::sycl_interop::make_engine(m_device, m_queue->get_context()));
        m_dnnl_st = std::make_unique<dnnl::stream>(dnnl::sycl_interop::make_stream(*m_dnnl_eng, *m_queue));

        auto wdir = resolve_weights_dir(weights_dir);
        m_net = std::make_unique<Df3Net>(*m_queue, *m_dnnl_eng, *m_dnnl_st);
        if (!m_net->load_weights(wdir.string(), want_fp16)) return false;
        m_fp16_active = m_net->is_fp16();
        init_buffers(wdir.string());
        Reset();
        m_graph_active = (!env_flag("SILENCEARC_NO_GRAPH") && try_build_graph());
        m_initialized = true;
        std::cout << "[INFO] SyclEngine: " << m_backend_name << " | " << m_device_name
                  << " | " << (m_fp16_active ? "FP16" : "FP32")
                  << " | graph=" << (m_graph_active ? "ON" : "OFF") << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] SyclEngine init failed: " << e.what() << std::endl;
        return false;
    }
}

void SyclEngine::init_buffers(const std::string& wdir) {
    auto& q = *m_queue;
    m_fft = std::make_unique<DftDesc>(static_cast<std::int64_t>(kFft));
    m_fft->set_value(oneapi::mkl::dft::config_param::PLACEMENT, oneapi::mkl::dft::config_value::NOT_INPLACE);
    m_fft->set_value(oneapi::mkl::dft::config_param::FORWARD_SCALE, 1.0 / (static_cast<double>(kFft) * kFft / (2.0 * kHop)));
    m_fft->commit(q);
    m_ifft = std::make_unique<DftDesc>(static_cast<std::int64_t>(kFft));
    m_ifft->set_value(oneapi::mkl::dft::config_param::PLACEMENT, oneapi::mkl::dft::config_value::NOT_INPLACE);
    m_ifft->commit(q);

    m_h_in.alloc(kHop, q, true); m_h_out.alloc(kHop, q, true); m_h_params.alloc(5, q, true);
    m_h_params.ptr[0] = m_df_enabled ? 1.0f : 0.0f; m_h_params.ptr[1] = m_dry_mix;
    m_h_params.ptr[2] = m_pf_beta; m_h_params.ptr[3] = m_lsnr_thresh;
    m_h_params.ptr[4] = m_silence_skip ? 1.0f : 0.0f;
    m_window.alloc(kFft, q); m_analysis_prev.alloc(kHop, q); m_synth.alloc(kHop, q);
    m_fft_in.alloc(kFft, q); m_recon.alloc(kFft, q);
    m_freq.alloc(kFreq, q); m_filt_freq.alloc(kFreq, q); m_freq_hist.alloc(kDfOrder * kFreq, q);
    m_erb_fb.alloc(kFreq * kNbErb, q); m_erb_inv_fb.alloc(kNbErb * kFreq, q);
    m_erb_mean.alloc(kNbErb, q); m_df_var.alloc(kNbDf, q); m_gate_state.alloc(2, q);

    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> win(kFft);
    for (size_t i = 0; i < kFft; ++i) {
        double s = std::sin(0.5 * kPi * (static_cast<double>(i) + 0.5) / (kFft / 2.0));
        win[i] = static_cast<float>(std::sin(0.5 * kPi * s * s));
    }
    q.memcpy(m_window.ptr, win.data(), kFft * 4).wait();
    auto load_bin = [&](const std::string& file, float* dst, size_t n) {
        std::ifstream bf(std::filesystem::path(wdir) / file, std::ios::binary);
        if (!bf) throw std::runtime_error("Missing filterbank: " + file);
        std::vector<float> tmp(n);
        bf.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(n * 4));
        q.memcpy(dst, tmp.data(), n * 4).wait();
    };
    load_bin("erb_fb.bin", m_erb_fb.ptr, kFreq * kNbErb);
    load_bin("mask_erb_inv_fb.bin", m_erb_inv_fb.ptr, kNbErb * kFreq);
}

void SyclEngine::Reset() {
    if (!m_queue) return;
    auto& q = *m_queue;
    if (m_net) m_net->reset();
    q.memset(m_analysis_prev.ptr, 0, kHop * 4);
    q.memset(m_synth.ptr, 0, kHop * 4);
    q.memset(m_freq_hist.ptr, 0, kDfOrder * kFreq * sizeof(std::complex<float>));
    m_hpf_z1 = m_hpf_z2 = 0.0f;
    m_silence_frames = 0;
    float erb_m[kNbErb], df_v[kNbDf];
    for (size_t i = 0; i < kNbErb; ++i) erb_m[i] = -60.0f + static_cast<float>(i) * (-30.0f) / 31.0f;
    for (size_t i = 0; i < kNbDf; ++i) df_v[i] = 0.001f + static_cast<float>(i) * (-0.0009f) / 95.0f;
    const float gate_init[2] = {1.0f, 0.0f};
    q.memcpy(m_erb_mean.ptr, erb_m, sizeof(erb_m));
    q.memcpy(m_gate_state.ptr, gate_init, sizeof(gate_init));
    q.memcpy(m_df_var.ptr, df_v, sizeof(df_v)).wait();
}

void SyclEngine::submit_pipeline() {
    auto& q = *m_queue;
    const float *h_in = m_h_in.ptr, *params = m_h_params.ptr, *win = m_window.ptr;
    const float *fb = m_erb_fb.ptr, *inv_fb = m_erb_inv_fb.ptr;
    float *h_out = m_h_out.ptr, *prev = m_analysis_prev.ptr, *synth = m_synth.ptr;
    float *fft_in = m_fft_in.ptr, *recon = m_recon.ptr, *erb_mean = m_erb_mean.ptr, *df_var = m_df_var.ptr;
    float *gate_state = m_gate_state.ptr;
    auto *freq = m_freq.ptr, *filt = m_filt_freq.ptr, *hist = m_freq_hist.ptr;
    float *net_erb_in = m_net->erb_input_ptr(), *net_df_in = m_net->df_input_ptr();
    const float *net_mask = m_net->erb_mask_ptr(), *net_coefs = m_net->df_coefs_ptr();
    const float *net_lsnr = m_net->lsnr_ptr();

    q.submit([&](sycl::handler& h) { // K1: STFT analysis window + race-free advance
        h.parallel_for(sycl::range<1>(kHop), [=](sycl::id<1> id) {
            size_t i = id[0]; float cur = h_in[i];
            fft_in[i] = prev[i] * win[i]; fft_in[i + kHop] = cur * win[i + kHop]; prev[i] = cur;
        });
    });
    oneapi::mkl::dft::compute_forward(*m_fft, fft_in, freq);
    q.submit([&](sycl::handler& h) { // K2: ERB FB + EMA + roll + DF unit-norm + roll
        h.parallel_for(sycl::range<1>(kNbDf), [=](sycl::id<1> id) {
            size_t i = id[0]; constexpr float kA = 0.99f;
            if (i < kNbErb) {
                float sum = 0.0f;
                for (size_t f = 0; f < kFreq; ++f) {
                    float re = freq[f].real(), im = freq[f].imag();
                    sum += (re * re + im * im) * fb[f * kNbErb + i];
                }
                float lp = sycl::log10(sum + 1e-10f) * 10.0f, m = lp * (1.0f - kA) + erb_mean[i] * kA;
                if (params[4] > 0.5f) m = m < -90.0f ? -90.0f : (m > 0.0f ? 0.0f : m);
                erb_mean[i] = m;
                net_erb_in[i] = net_erb_in[kNbErb + i]; net_erb_in[kNbErb + i] = net_erb_in[2 * kNbErb + i];
                net_erb_in[2 * kNbErb + i] = (lp - m) / 40.0f;
            }
            float re = freq[i].real(), im = freq[i].imag(), v = sycl::sqrt(re * re + im * im) * (1.0f - kA) + df_var[i] * kA;
            if (params[4] > 0.5f && v < 1e-4f) v = 1e-4f;
            df_var[i] = v; float is = 1.0f / sycl::sqrt(v + 1e-10f); size_t c1 = 3 * kNbDf;
            net_df_in[i] = net_df_in[kNbDf + i]; net_df_in[kNbDf + i] = net_df_in[2 * kNbDf + i]; net_df_in[2 * kNbDf + i] = re * is;
            net_df_in[c1 + i] = net_df_in[c1 + kNbDf + i]; net_df_in[c1 + kNbDf + i] = net_df_in[c1 + 2 * kNbDf + i]; net_df_in[c1 + 2 * kNbDf + i] = im * is;
        });
    });
    m_net->execute(); // Encoder + K3 roll_c0 + ERB/DF Decoders
    q.submit([&](sycl::handler& h) { // K4a: Smooth hangover LSNR gate (fast attack, 120ms hold, smooth release)
        h.single_task([=]() {
            const float thresh = params[3];
            if (thresh <= -90.0f || !net_lsnr) { gate_state[0] = 1.0f; gate_state[1] = 0.0f; return; }
            const float lsnr_db = net_lsnr[0] * 50.0f - 15.0f;
            float g = gate_state[0], hold = gate_state[1];
            if (lsnr_db >= thresh) {
                hold = 12.0f; // 120 ms hangover protects soft consonants & breaths
                g += 0.80f * (1.0f - g);
            } else if (hold > 0.0f) {
                hold -= 1.0f;
                g += 0.25f * (1.0f - g);
            } else {
                float t = (lsnr_db - (thresh - 8.0f)) / 8.0f;
                t = t <= 0.0f ? 0.0f : (t >= 1.0f ? 1.0f : t);
                float target = 0.01f + 0.99f * (t * t); // -40 dB smooth floor
                g += 0.14f * (target - g);
            }
            gate_state[0] = g; gate_state[1] = hold;
        });
    });
    q.submit([&](sycl::handler& h) { // K4: chronological DF FIR + aligned ERB mask + Post-Filter + smooth gate + dry mix
        h.parallel_for(sycl::range<1>(kFreq), [=](sycl::id<1> id) {
            size_t f = id[0];
            // Chronological history: hist[0..4] = [X(t-4), X(t-3), X(t-2), X(t-1), X(t)]
            for (size_t k = 0; k + 1 < kDfOrder; ++k) hist[k * kFreq + f] = hist[(k + 1) * kFreq + f];
            hist[(kDfOrder - 1) * kFreq + f] = freq[f];
            const std::complex<float> x_cur = hist[2 * kFreq + f]; // X(t-2), matches tract.rs

            float m = 0.0f;
            for (size_t e = 0; e < kNbErb; ++e) m += net_mask[e] * inv_fb[e * kFreq + f];
            m = m < 0.0f ? 0.0f : (m > 1.0f ? 1.0f : m);
            std::complex<float> out_c;
            if (params[0] > 0.5f && f < kNbDf) {
                out_c = {0.0f, 0.0f};
                for (size_t k = 0; k < kDfOrder; ++k) {
                    size_t ci = (f * kDfOrder + k) * 2;
                    out_c += std::complex<float>(net_coefs[ci], net_coefs[ci + 1]) * hist[k * kFreq + f];
                }
            } else out_c = x_cur * m;

            const float beta = params[2];
            if (beta > 0.0f) {
                constexpr float kEps = 1e-12f, kHalfPi = 1.57079632679f;
                float mi = sycl::sqrt(x_cur.real() * x_cur.real() + x_cur.imag() * x_cur.imag());
                float mo = sycl::sqrt(out_c.real() * out_c.real() + out_c.imag() * out_c.imag());
                float g = mo / (mi + kEps);
                g = g < kEps ? kEps : (g > 1.0f ? 1.0f : g);
                float gs = g * sycl::sin(kHalfPi * g);
                gs = gs < kEps ? kEps : gs;
                float r = g / gs;
                out_c *= (1.0f + beta) / (1.0f + beta * r * r);
            }
            if (params[3] > -90.0f) out_c *= gate_state[0];
            const float dry = params[1];
            if (dry > 0.0f) out_c = out_c * (1.0f - dry) + x_cur * dry;
            filt[f] = out_c;
        });
    });
    oneapi::mkl::dft::compute_backward(*m_ifft, filt, recon);
    q.submit([&](sycl::handler& h) { // K5: ISTFT OLA (dry/wet attenuation mix moved to K4 for phase alignment)
        h.parallel_for(sycl::range<1>(kHop), [=](sycl::id<1> id) {
            size_t i = id[0];
            h_out[i] = recon[i] * win[i] + synth[i];
            synth[i] = recon[i + kHop] * win[i + kHop];
        });
    });
}

bool SyclEngine::try_build_graph() {
    if (!m_device.has(sycl::aspect::ext_oneapi_graph)) return false;
    try {
        sycl_exp::command_graph g(m_queue->get_context(), m_device,
                                  {sycl_exp::property::graph::assume_buffer_outlives_graph{}});
        g.begin_recording(*m_queue); submit_pipeline(); g.end_recording(*m_queue);
        m_exec_graph.emplace(g.finalize());
        Reset();
        return true;
    } catch (const std::exception& e) {
        SA_LOG_INFO("[GRAPH] Unavailable, using eager Level-Zero queue: " << e.what());
        m_exec_graph.reset();
        return false;
    }
}

float SyclEngine::ProcessFrame(const float* input, float* output) {
    if (!m_initialized || !m_queue) return 0.0f;
    if (m_dry_mix >= 1.0f) { std::memcpy(output, input, kHop * 4); return 0.0f; }

    float energy = 0.0f;
    // 2nd-order Butterworth 95 Hz HPF @ 48 kHz (-12 dB/oct, Q=0.7071, flat >180 Hz)
    constexpr float kB0 = 0.99124566f, kB1 = -1.98249132f, kB2 = 0.99124566f;
    constexpr float kA1 = -1.98241468f, kA2 = 0.98256796f;
    for (size_t i = 0; i < kHop; ++i) {
        float x = input[i] * m_in_gain;
        if (m_hpf_enabled) {
            float y = kB0 * x + m_hpf_z1;
            m_hpf_z1 = kB1 * x - kA1 * y + m_hpf_z2;
            m_hpf_z2 = kB2 * x - kA2 * y;
            x = y;
        }
        m_h_in.ptr[i] = x;
        energy += x * x;
    }
    energy /= static_cast<float>(kHop);
    if (m_silence_skip && energy < 1e-10f) {
        if (++m_silence_frames > 5) { std::memset(output, 0, kHop * 4); return 0.0f; }
    } else {
        m_silence_frames = 0;
    }

    m_h_params.ptr[0] = m_df_enabled ? 1.0f : 0.0f;
    m_h_params.ptr[1] = m_dry_mix;
    m_h_params.ptr[2] = m_pf_beta;
    m_h_params.ptr[3] = m_lsnr_thresh;
    m_h_params.ptr[4] = m_silence_skip ? 1.0f : 0.0f;
    if (m_graph_active && m_exec_graph) m_queue->ext_oneapi_graph(*m_exec_graph).wait();
    else { submit_pipeline(); m_queue->wait(); }

    if (m_out_gain != 1.0f) {
        for (size_t i = 0; i < kHop; ++i) {
            float v = m_h_out.ptr[i] * m_out_gain;
            float av = std::fabs(v);
            if (av > 0.85f) v = std::copysign(0.85f + 0.13f * std::tanh((av - 0.85f) / 0.13f), v);
            output[i] = v;
        }
    } else {
        std::memcpy(output, m_h_out.ptr, kHop * 4);
    }
    return 0.0f;
}

void SyclEngine::SetAttenuationLimit(float limit_db) { m_dry_mix = domain::AttenLimitDryMix(limit_db); }
void SyclEngine::SetInputGainDb(float db) {
    db = db < -12.0f ? -12.0f : (db > 24.0f ? 24.0f : db);
    m_in_gain = std::pow(10.0f, db / 20.0f);
}
void SyclEngine::SetOutputBoostDb(float db) {
    db = db < 0.0f ? 0.0f : (db > 24.0f ? 24.0f : db);
    m_out_gain = std::pow(10.0f, db / 20.0f);
}

void SyclEngine::read_norm_state(float* erb_mean32, float* df_var96) const {
    if (!m_queue) return;
    auto& q = const_cast<sycl::queue&>(*m_queue);
    if (erb_mean32) q.memcpy(erb_mean32, m_erb_mean.ptr, kNbErb * 4).wait();
    if (df_var96) q.memcpy(df_var96, m_df_var.ptr, kNbDf * 4).wait();
}
} // namespace silence_arc::infra

namespace {
std::mutex g_mu;
std::unique_ptr<silence_arc::infra::SyclEngine> g_eng;
silence_arc::infra::SyclEngine& eng() {
    if (!g_eng) g_eng = std::make_unique<silence_arc::infra::SyclEngine>();
    return *g_eng;
}
} // namespace

extern "C" {
bool sycl_init() { std::lock_guard<std::mutex> l(g_mu); return eng().Init(); }
void sycl_process(const float* in, float* out, size_t n) {
    std::lock_guard<std::mutex> l(g_mu);
    if (g_eng && n == silence_arc::infra::SyclEngine::kHop) g_eng->ProcessFrame(in, out);
}
void sycl_get_device_name(char* buf, size_t max_sz) {
    std::lock_guard<std::mutex> l(g_mu);
    if (g_eng && buf && max_sz > 0) strncpy_s(buf, max_sz, g_eng->device_name().c_str(), _TRUNCATE);
}
const char* sycl_get_backend_name() { std::lock_guard<std::mutex> l(g_mu); return g_eng ? g_eng->backend_name().c_str() : "none"; }
void sycl_set_df_enabled(bool e) { std::lock_guard<std::mutex> l(g_mu); if (g_eng) g_eng->SetDeepFilteringEnabled(e); }
void sycl_set_attenuation_limit(float db) { std::lock_guard<std::mutex> l(g_mu); if (g_eng) g_eng->SetAttenuationLimit(db); }
void sycl_reset() { std::lock_guard<std::mutex> l(g_mu); if (g_eng) g_eng->Reset(); }
}
