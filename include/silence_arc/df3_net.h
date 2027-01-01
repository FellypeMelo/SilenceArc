#pragma once

#include <dnnl.hpp>
#include <sycl/sycl.hpp>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace silence_arc::infra {

enum class Act { None, Relu, Sigmoid };

struct NetLayer {
    dnnl::primitive prim;
    std::unordered_map<int, dnnl::memory> args;
    std::function<void()> custom;
};

class Df3Net {
public:
    Df3Net(sycl::queue& q, dnnl::engine& eng, dnnl::stream& st);

    bool load_weights(const std::string& weights_dir, bool use_fp16 = false);
    void execute();
    void reset();

    // Device-resident USM endpoints (always f32 externally for zero-copy DSP)
    float* erb_input_ptr() { return m_erb_in_ptr; }
    float* df_input_ptr() { return m_df_in_ptr; }
    const float* erb_mask_ptr() const { return m_erb_mask_ptr; }
    const float* df_coefs_ptr() const { return m_df_coefs_ptr; }
    const float* lsnr_ptr() const { return m_lsnr_ptr; }

    bool is_fp16() const { return m_fp16; }

    // Host convenience wrapper (used by unit tests only)
    void infer_host(const float* erb, const float* df, float* mask, float* coefs);

private:
    using Seq = std::vector<NetLayer>;
    using Md = dnnl::memory::desc;
    using Mem = dnnl::memory;
    using Dt = dnnl::memory::data_type;
    using Tag = dnnl::memory::format_tag;

    const std::vector<float>& W(const std::string& key) const;
    Mem upload_f32(const std::string& key, const Md& md, const std::vector<float>& data, Dt target_dt);
    Mem alloc_mem(const std::string& key, const Md& md);
    Mem view_as(const std::string& key, const Mem& src, const dnnl::memory::dims& dims, Tag tag);
    std::pair<std::vector<float>, std::vector<float>> fold_bn(
        const std::vector<float>& w, const std::string& bn_prefix, int out_ch);
    dnnl::primitive_attr make_attr(Act act, const Mem* add_src = nullptr);

    void add_conv(Seq& seq, const std::string& w_key, const std::string& bn_key,
                  Mem in, Mem& out, int out_ch, int kh, int kw,
                  int pl, int pr, int pt, int pb, int sh, int sw, int groups = 1,
                  Act act = Act::None, const Mem* add_src = nullptr,
                  const std::string& raw_bias_key = "");
    void add_deconv(Seq& seq, const std::string& w_key, Mem in, Mem& out,
                    int out_ch, int kh, int kw, int pl, int pr, int pt, int pb,
                    int sh, int sw, int groups = 1);
    void add_glinear(Seq& seq, const std::string& w_key, Mem in, Mem& out,
                     int groups, Act act = Act::None, const Mem* add_src = nullptr);
    void add_gru(Seq& seq, const std::string& name, Mem in, Mem& out,
                 int hidden, int num_layers = 1);
    void add_sq_gru(Seq& seq, const std::string& name, Mem in, Mem& out,
                    int hidden, int out_sz, int groups, int num_layers = 1);
    void add_permute(Seq& seq, const std::string& name, Mem in, Mem& out, int oc, bool to_fm);
    void add_cast(Seq& seq, const std::string& name, Mem in, Mem& out, Dt dst_dt);

    void build_encoder();
    void build_erb_decoder();
    void build_df_decoder();

    sycl::queue& m_q;
    dnnl::engine& m_eng;
    dnnl::stream& m_st;
    Dt m_dt = Dt::f32;
    bool m_fp16 = false;

    std::unordered_map<std::string, std::vector<float>> m_w;
    std::map<std::string, Mem> m_mems;
    std::map<std::string, Mem> m_gru_states;
    Seq m_enc, m_dec;

    float* m_erb_in_ptr = nullptr;
    float* m_df_in_ptr = nullptr;
    float* m_erb_mask_ptr = nullptr;
    float* m_df_coefs_ptr = nullptr;
    float* m_lsnr_ptr = nullptr;
    float* m_c0_cur_ptr = nullptr;
    float* m_c0_hist_ptr = nullptr;
};

} // namespace silence_arc::infra
