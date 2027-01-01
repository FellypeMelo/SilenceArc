#include "silence_arc/df3_net.h"
#include "silence_arc/log.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace silence_arc::infra {

using json = nlohmann::json;
using namespace dnnl;

namespace {
void fill_zero(sycl::queue& q, const memory& m) {
    size_t n = 1;
    for (auto v : m.get_desc().get_dims()) n *= static_cast<size_t>(v);
    q.memset(m.get_data_handle(), 0, n * (m.get_desc().get_data_type() == memory::data_type::f16 ? 2 : 4)).wait();
}

template <typename T>
void enqueue_permute(sycl::queue q, const void* in_v, void* out_v, int n, int c, int f, bool to_fmajor) {
    auto* ip = static_cast<const T*>(in_v);
    auto* op = static_cast<T*>(out_v);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<3>(n, c, f), [=](sycl::id<3> id) {
            const int base = id[0] * (c * f);
            const int fm = base + id[2] * c + id[1], ch = base + id[1] * f + id[2];
            if (to_fmajor) op[fm] = ip[ch]; else op[ch] = ip[fm];
        });
    });
}
} // namespace

Df3Net::Df3Net(sycl::queue& q, dnnl::engine& eng, dnnl::stream& st) : m_q(q), m_eng(eng), m_st(st) {}

const std::vector<float>& Df3Net::W(const std::string& key) const {
    auto it = m_w.find(key);
    if (it == m_w.end()) throw std::runtime_error("Missing weight: " + key);
    return it->second;
}

Df3Net::Mem Df3Net::alloc_mem(const std::string& key, const Md& md) {
    return m_mems[key] = Mem(md, m_eng);
}

Df3Net::Mem Df3Net::view_as(const std::string& key, const Mem& src, const memory::dims& dims, Tag tag) {
    return m_mems[key] = Mem(Md(dims, src.get_desc().get_data_type(), tag), m_eng, src.get_data_handle());
}

Df3Net::Mem Df3Net::upload_f32(const std::string& key, const Md& md, const std::vector<float>& data, Dt target_dt) {
    Mem dst = alloc_mem(key, md);
    if (target_dt == Dt::f32) {
        m_q.memcpy(dst.get_data_handle(), data.data(), data.size() * sizeof(float)).wait();
    } else {
        std::vector<sycl::half> h(data.size());
        for (size_t i = 0; i < data.size(); ++i) h[i] = static_cast<sycl::half>(data[i]);
        m_q.memcpy(dst.get_data_handle(), h.data(), h.size() * sizeof(sycl::half)).wait();
    }
    return dst;
}

std::pair<std::vector<float>, std::vector<float>> Df3Net::fold_bn(
    const std::vector<float>& w, const std::string& bn, int oc_total) {
    const auto &mean = W(bn + ".running_mean"), &var = W(bn + ".running_var");
    const auto &g = W(bn + ".weight"), &b = W(bn + ".bias");
    const size_t st = w.size() / static_cast<size_t>(oc_total);
    std::vector<float> fw(w.size()), fb(static_cast<size_t>(oc_total));
    for (int oc = 0; oc < oc_total; ++oc) {
        const float sc = g[oc] / std::sqrt(var[oc] + 1e-5f);
        fb[oc] = b[oc] - mean[oc] * sc;
        for (size_t i = 0; i < st; ++i) fw[oc * st + i] = w[oc * st + i] * sc;
    }
    return {std::move(fw), std::move(fb)};
}

primitive_attr Df3Net::make_attr(Act act, const Mem* add_src) {
    primitive_attr attr;
    if (act == Act::None && !add_src) return attr;
    post_ops ops;
    if (act == Act::Relu) ops.append_eltwise(algorithm::eltwise_relu, 0.0f, 0.0f);
    else if (act == Act::Sigmoid) ops.append_eltwise(algorithm::eltwise_logistic, 0.0f, 0.0f);
    if (add_src) ops.append_binary(algorithm::binary_add, add_src->get_desc());
    attr.set_post_ops(ops);
    return attr;
}

void Df3Net::add_cast(Seq& seq, const std::string& name, Mem in, Mem& out, Dt dst_dt) {
    if (in.get_desc().get_data_type() == dst_dt) { out = in; return; }
    auto dims = in.get_desc().get_dims();
    Md md(dims, dst_dt, dims.size() == 4 ? Tag::nchw : (dims.size() == 3 ? Tag::tnc : Tag::ab));
    out = alloc_mem(name + "_cast", md);
    seq.push_back({reorder(reorder::primitive_desc(m_eng, in.get_desc(), m_eng, md)),
                   {{DNNL_ARG_FROM, in}, {DNNL_ARG_TO, out}}, nullptr});
}

void Df3Net::add_conv(Seq& seq, const std::string& wk, const std::string& bk, Mem in, Mem& out,
                      int oc, int kh, int kw, int pl, int pr, int pt, int pb, int sh, int sw,
                      int groups, Act act, const Mem* add_src, const std::string& raw_bias_key) {
    auto sd = in.get_desc().get_dims();
    const int ic = static_cast<int>(sd[1]);
    const bool has_bn = !bk.empty();
    const bool has_bias = has_bn || !raw_bias_key.empty();
    auto folded = has_bn ? fold_bn(W(wk), bk, oc) : std::pair<std::vector<float>, std::vector<float>>{W(wk), {}};
    Md w_md = (groups > 1) ? Md({groups, oc / groups, ic / groups, kh, kw}, m_dt, Tag::goihw)
                           : Md({oc, ic, kh, kw}, m_dt, Tag::oihw);
    Mem w_mem = upload_f32(wk, w_md, folded.first, m_dt);
    Md dst_md({sd[0], oc, (sd[2] + pt + pb - kh) / sh + 1, (sd[3] + pl + pr - kw) / sw + 1}, m_dt, Tag::nchw);
    out = alloc_mem(wk + "_out", dst_md);
    auto attr = make_attr(act, add_src);
    std::unordered_map<int, Mem> args = {{DNNL_ARG_SRC, in}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, out}};
    if (add_src) args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(act == Act::None ? 0 : 1) | DNNL_ARG_SRC_1] = *add_src;
    if (has_bias) {
        Md b_md({oc}, m_dt, Tag::x);
        const auto& bvec = has_bn ? folded.second : W(raw_bias_key);
        args[DNNL_ARG_BIAS] = upload_f32(has_bn ? bk + "_fb" : raw_bias_key, b_md, bvec, m_dt);
        auto pd = convolution_forward::primitive_desc(m_eng, prop_kind::forward_inference, algorithm::convolution_direct,
                                                      in.get_desc(), w_md, b_md, dst_md, {sh, sw}, {pt, pl}, {pb, pr}, attr);
        seq.push_back({convolution_forward(pd), std::move(args), nullptr});
    } else {
        auto pd = convolution_forward::primitive_desc(m_eng, prop_kind::forward_inference, algorithm::convolution_direct,
                                                      in.get_desc(), w_md, dst_md, {sh, sw}, {pt, pl}, {pb, pr}, attr);
        seq.push_back({convolution_forward(pd), std::move(args), nullptr});
    }
}

void Df3Net::add_deconv(Seq& seq, const std::string& wk, Mem in, Mem& out, int oc,
                        int kh, int kw, int pl, int pr, int pt, int pb, int sh, int sw, int groups) {
    auto sd = in.get_desc().get_dims();
    const int ic = static_cast<int>(sd[1]);
    Md w_md = (groups > 1) ? Md({groups, ic / groups, oc / groups, kh, kw}, m_dt, Tag::goihw)
                           : Md({ic, oc, kh, kw}, m_dt, Tag::iohw);
    Mem w_mem = upload_f32(wk, w_md, W(wk), m_dt);
    Md dst_md({sd[0], oc, (sd[2] - 1) * sh + kh - pt - pb + (sh == 2 ? 1 : 0),
               (sd[3] - 1) * sw + kw - pl - pr + (sw == 2 ? 1 : 0)}, m_dt, Tag::nchw);
    out = alloc_mem(wk + "_out", dst_md);
    auto pd = deconvolution_forward::primitive_desc(m_eng, prop_kind::forward_inference, algorithm::deconvolution_direct,
                                                    in.get_desc(), w_md, dst_md, {sh, sw}, {pt, pl}, {pb, pr});
    seq.push_back({deconvolution_forward(pd), {{DNNL_ARG_SRC, in}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, out}}, nullptr});
}

void Df3Net::add_glinear(Seq& seq, const std::string& wk, Mem in, Mem& out, int groups, Act act, const Mem* add_src) {
    auto sd = in.get_desc().get_dims();
    const auto& wd = W(wk);
    const int in_pg = static_cast<int>(sd[1]) / groups;
    const int out_pg = static_cast<int>(wd.size()) / (groups * in_pg);
    std::vector<float> tr(wd.size());
    for (int g = 0; g < groups; ++g)
        for (int i = 0; i < in_pg; ++i)
            for (int o = 0; o < out_pg; ++o)
                tr[(g * out_pg + o) * in_pg + i] = wd[(g * in_pg + i) * out_pg + o];
    Md w_md({groups, out_pg, in_pg, 1, 1}, m_dt, Tag::goihw);
    Mem w_mem = upload_f32(wk, w_md, tr, m_dt);
    Md dst_md({sd[0], groups * out_pg, sd[2], 1}, m_dt, Tag::nchw);
    out = alloc_mem(wk + "_out", dst_md);
    auto attr = make_attr(act, add_src);
    std::unordered_map<int, Mem> args = {{DNNL_ARG_SRC, in}, {DNNL_ARG_WEIGHTS, w_mem}, {DNNL_ARG_DST, out}};
    if (add_src) args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(act == Act::None ? 0 : 1) | DNNL_ARG_SRC_1] = *add_src;
    auto pd = convolution_forward::primitive_desc(m_eng, prop_kind::forward_inference, algorithm::convolution_direct,
                                                  in.get_desc(), w_md, dst_md, {1, 1}, {0, 0}, {0, 0}, attr);
    seq.push_back({convolution_forward(pd), std::move(args), nullptr});
}

void Df3Net::add_gru(Seq& seq, const std::string& name, Mem in, Mem& out, int hsz, int nlayers) {
    // N=1, T=1: NCHW [1,C,1,1] == TNC [1,1,C] in memory -> zero-cost view.
    auto sd = in.get_desc().get_dims();
    const int b = static_cast<int>(sd[0]), isz = static_cast<int>(sd[1]);
    Mem src_tnc = view_as(name + "_stnc", in, {1, b, isz}, Tag::tnc);
    auto build = [&](Dt dt) {
        Mem g_in; add_cast(seq, name + "_in", src_tnc, g_in, dt);
        Md wl_md({nlayers, 1, isz, 3, hsz}, dt, Tag::ldigo), wi_md({nlayers, 1, hsz, 3, hsz}, dt, Tag::ldigo);
        Md b_md({nlayers, 1, 4, hsz}, dt, Tag::ldgo), dst_md({1, b, hsz}, dt, Tag::tnc), st_md({nlayers, 1, b, hsz}, dt, Tag::ldnc);
        Mem st = alloc_mem(name + "_st", st_md); fill_zero(m_q, st); m_gru_states[name] = st;
        Mem wl = alloc_mem(name + "_wl", wl_md), wi = alloc_mem(name + "_wi", wi_md), bm = alloc_mem(name + "_b", b_md);
        const size_t esz = (dt == Dt::f16) ? 2 : 4;
        auto pack_w = [&](const std::vector<float>& src, int rows) {
            std::vector<float> dst(rows * 3 * hsz);
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < hsz; ++j) {
                    dst[(i * 3 + 0) * hsz + j] = src[(1 * hsz + j) * rows + i];
                    dst[(i * 3 + 1) * hsz + j] = src[(0 * hsz + j) * rows + i];
                    dst[(i * 3 + 2) * hsz + j] = src[(2 * hsz + j) * rows + i];
                }
            return dst;
        };
        auto put = [&](Mem& dst, int l, const std::vector<float>& v) {
            char* base = static_cast<char*>(dst.get_data_handle()) + l * v.size() * esz;
            if (dt == Dt::f32) m_q.memcpy(base, v.data(), v.size() * 4).wait();
            else {
                std::vector<sycl::half> hv(v.size());
                for (size_t k = 0; k < v.size(); ++k) hv[k] = static_cast<sycl::half>(v[k]);
                m_q.memcpy(base, hv.data(), hv.size() * 2).wait();
            }
        };
        for (int l = 0; l < nlayers; ++l) {
            const std::string p = name + ".gru.", sf = "_l" + std::to_string(l);
            const auto &bih = W(p + "bias_ih" + sf), &bhh = W(p + "bias_hh" + sf);
            std::vector<float> rb(4 * hsz);
            for (int j = 0; j < hsz; ++j) {
                rb[j] = bih[hsz + j] + bhh[hsz + j]; rb[hsz + j] = bih[j] + bhh[j];
                rb[2 * hsz + j] = bih[2 * hsz + j];  rb[3 * hsz + j] = bhh[2 * hsz + j];
            }
            put(wl, l, pack_w(W(p + "weight_ih" + sf), isz));
            put(wi, l, pack_w(W(p + "weight_hh" + sf), hsz));
            put(bm, l, rb);
        }
        auto pd = lbr_gru_forward::primitive_desc(m_eng, prop_kind::forward_inference, rnn_direction::unidirectional_left2right,
                                                  g_in.get_desc(), st_md, wl_md, wi_md, b_md, dst_md, st_md);
        Mem gout = alloc_mem(name + "_go", dst_md);
        seq.push_back({lbr_gru_forward(pd), {{DNNL_ARG_SRC, g_in}, {DNNL_ARG_SRC_ITER, st},
            {DNNL_ARG_WEIGHTS_LAYER, wl}, {DNNL_ARG_WEIGHTS_ITER, wi}, {DNNL_ARG_BIAS, bm},
            {DNNL_ARG_DST, gout}, {DNNL_ARG_DST_ITER, st}}, nullptr});
        add_cast(seq, name + "_out", view_as(name + "_onchw", gout, {b, hsz, 1, 1}, Tag::nchw), out, m_dt);
    };
    try { build(m_fp16 ? Dt::f16 : Dt::f32); }
    catch (const dnnl::error&) {
        if (!m_fp16) throw;
        SA_LOG_INFO("[DF3] lbr_gru f16 unsupported, using f32 GRU.");
        build(Dt::f32);
    }
}

void Df3Net::add_sq_gru(Seq& seq, const std::string& name, Mem in, Mem& out, int hsz, int osz, int g, int nl) {
    Mem lin, gru;
    add_glinear(seq, name + ".linear_in.0.weight", in, lin, g, Act::Relu);
    add_gru(seq, name, lin, gru, hsz, nl);
    if (osz > 0) add_glinear(seq, name + ".linear_out.0.weight", gru, out, g, Act::Relu); else out = gru;
}

void Df3Net::add_permute(Seq& seq, const std::string& name, Mem in, Mem& out, int oc, bool to_fm) {
    auto d = in.get_desc().get_dims();
    const int n = static_cast<int>(d[0]), c = to_fm ? static_cast<int>(d[1]) : oc;
    const int f = to_fm ? static_cast<int>(d[3]) : static_cast<int>(d[1]) / oc;
    out = alloc_mem(name + "_out", to_fm ? Md({n, c * f, 1, 1}, m_dt, Tag::nchw) : Md({n, c, 1, f}, m_dt, Tag::nchw));
    sycl::queue q = m_q; bool fp16 = m_fp16;
    const void* ip = in.get_data_handle(); void* op = out.get_data_handle();
    seq.push_back({{}, {}, [q, ip, op, n, c, f, to_fm, fp16]() mutable {
        if (fp16) enqueue_permute<sycl::half>(q, ip, op, n, c, f, to_fm);
        else enqueue_permute<float>(q, ip, op, n, c, f, to_fm);
    }});
}

bool Df3Net::load_weights(const std::string& dir, bool use_fp16) {
    m_fp16 = use_fp16; m_dt = use_fp16 ? Dt::f16 : Dt::f32;
    std::ifstream f(dir + "/metadata.json");
    if (!f.is_open()) return false;
    try {
        json meta = json::parse(f);
        for (auto& [k, info] : meta.items()) {
            size_t n = 1; for (int s : info["shape"]) n *= static_cast<size_t>(s);
            std::ifstream bf(dir + "/" + info["file"].get<std::string>(), std::ios::binary);
            if (!bf) continue;
            std::vector<float> buf(n);
            bf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * 4));
            m_w[k] = std::move(buf);
        }
        build_encoder(); build_erb_decoder(); build_df_decoder();
        m_w.clear();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Df3Net load failed: " << e.what() << std::endl;
        return false;
    }
}

void Df3Net::build_encoder() {
    auto dw_pw = [&](const std::string& p, Mem& x, int sw, int g0, int bn_idx) {
        add_conv(m_enc, p + ".0.weight", "", x, x, 64, 1, 3, 1, 1, 0, 0, 1, sw, g0);
        add_conv(m_enc, p + ".1.weight", p + "." + std::to_string(bn_idx), x, x, 64, 1, 1, 0, 0, 0, 0, 1, 1, 1, Act::Relu);
    };
    Mem erb_f32 = alloc_mem("erb_in_f32", Md({1, 1, 3, 32}, Dt::f32, Tag::nchw)); fill_zero(m_q, erb_f32);
    m_erb_in_ptr = static_cast<float*>(erb_f32.get_data_handle());
    Mem e; add_cast(m_enc, "erb_in", erb_f32, e, m_dt);
    add_conv(m_enc, "enc.erb_conv0.1.weight", "enc.erb_conv0.2", e, e, 64, 3, 3, 1, 1, 0, 0, 1, 1, 1, Act::Relu);
    m_mems["e0"] = e;
    dw_pw("enc.erb_conv1", e, 2, 64, 2); m_mems["e1"] = e;
    dw_pw("enc.erb_conv2", e, 2, 64, 2); m_mems["e2"] = e;
    dw_pw("enc.erb_conv3", e, 1, 64, 2); m_mems["e3"] = e;

    Mem df_f32 = alloc_mem("df_in_f32", Md({1, 2, 3, 96}, Dt::f32, Tag::nchw)); fill_zero(m_q, df_f32);
    m_df_in_ptr = static_cast<float*>(df_f32.get_data_handle());
    Mem c, c0_f32; add_cast(m_enc, "df_in", df_f32, c, m_dt);
    add_conv(m_enc, "enc.df_conv0.1.weight", "", c, c, 64, 3, 3, 1, 1, 0, 0, 1, 1, 2);
    add_conv(m_enc, "enc.df_conv0.2.weight", "enc.df_conv0.3", c, c, 64, 1, 1, 0, 0, 0, 0, 1, 1, 1, Act::Relu);
    add_cast(m_enc, "c0_hist_src", c, c0_f32, Dt::f32);
    m_c0_cur_ptr = static_cast<float*>(c0_f32.get_data_handle());
    dw_pw("enc.df_conv1", c, 2, 64, 2);

    Mem c_fm, erb_fm, merged, emb;
    add_permute(m_enc, "enc_df_fm", c, c_fm, 0, true);
    add_permute(m_enc, "enc_erb_fm", e, erb_fm, 0, true);
    add_glinear(m_enc, "enc.df_fc_emb.0.weight", c_fm, merged, 32, Act::Relu, &erb_fm);
    add_sq_gru(m_enc, "enc.emb_gru", merged, emb, 256, 512, 16, 1);
    m_mems["emb"] = emb;
    Mem lsnr, lsnr_f32;
    add_conv(m_enc, "enc.lsnr_fc.0.weight", "", emb, lsnr, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, Act::Sigmoid, nullptr, "enc.lsnr_fc.0.bias");
    add_cast(m_enc, "lsnr_f32", lsnr, lsnr_f32, Dt::f32);
    m_lsnr_ptr = static_cast<float*>(lsnr_f32.get_data_handle());
}

void Df3Net::build_erb_decoder() {
    Mem cur, cur_r, mask_f32;
    add_sq_gru(m_dec, "erb_dec.emb_gru", m_mems.at("emb"), cur, 256, 512, 16, 2);
    add_permute(m_dec, "erb_dec_rs", cur, cur_r, 64, false);
    auto skip = [&](const std::string& name, const std::string& enc_k, Mem& prev) {
        Mem p;
        add_conv(m_dec, name + ".0.weight", name + ".1", m_mems.at(enc_k), p, 64, 1, 1, 0, 0, 0, 0, 1, 1, 64, Act::Relu, &prev);
        return p;
    };
    auto up = [&](const std::string& name, Mem& x, int sw) {
        if (sw == 1) add_conv(m_dec, name + ".0.weight", "", x, x, 64, 1, 3, 1, 1, 0, 0, 1, 1, 64);
        else add_deconv(m_dec, name + ".0.weight", x, x, 64, 1, 3, 1, 1, 0, 0, 1, sw, 64);
        add_conv(m_dec, name + ".1.weight", name + ".2", x, x, 64, 1, 1, 0, 0, 0, 0, 1, 1, 1, Act::Relu);
    };
    Mem p = skip("erb_dec.conv3p", "e3", cur_r); up("erb_dec.convt3", p, 1);
    p = skip("erb_dec.conv2p", "e2", p);         up("erb_dec.convt2", p, 2);
    p = skip("erb_dec.conv1p", "e1", p);         up("erb_dec.convt1", p, 2);
    p = skip("erb_dec.conv0p", "e0", p);
    add_conv(m_dec, "erb_dec.conv0_out.0.weight", "erb_dec.conv0_out.1", p, p, 1, 1, 3, 1, 1, 0, 0, 1, 1, 1, Act::Sigmoid);
    add_cast(m_dec, "erb_mask_f32", p, mask_f32, Dt::f32);
    m_erb_mask_ptr = static_cast<float*>(mask_f32.get_data_handle());
}

void Df3Net::build_df_decoder() {
    Mem emb = m_mems.at("emb"), gru_out, sum_out, c0_in, df_p, df_lin, df_pf, df_lf;
    add_sq_gru(m_dec, "df_dec.df_gru", emb, gru_out, 256, -1, 8, 2);
    add_glinear(m_dec, "df_dec.df_skip.weight", emb, sum_out, 16, Act::None, &gru_out);
    Mem c0_hist = alloc_mem("c0_history", Md({1, 64, 5, 96}, Dt::f32, Tag::nchw)); fill_zero(m_q, c0_hist);
    m_c0_hist_ptr = static_cast<float*>(c0_hist.get_data_handle());
    add_cast(m_dec, "c0_hist_in", c0_hist, c0_in, m_dt);
    add_conv(m_dec, "df_dec.df_convp.1.weight", "", c0_in, df_p, 10, 5, 1, 0, 0, 0, 0, 1, 1, 2);
    add_conv(m_dec, "df_dec.df_convp.2.weight", "df_dec.df_convp.3", df_p, df_p, 10, 1, 1, 0, 0, 0, 0, 1, 1, 1, Act::Relu);
    add_glinear(m_dec, "df_dec.df_out.0.weight", sum_out, df_lin, 16);
    add_cast(m_dec, "df_p_f32", df_p, df_pf, Dt::f32);
    add_cast(m_dec, "df_lin_f32", df_lin, df_lf, Dt::f32);
    m_df_coefs_ptr = static_cast<float*>(df_lf.get_data_handle());
    const float* pp = static_cast<const float*>(df_pf.get_data_handle());
    float* lp = m_df_coefs_ptr; sycl::queue q = m_q;
    m_dec.push_back({{}, {}, [q, pp, lp]() mutable {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(960), [=](sycl::id<1> id) {
                const int i = static_cast<int>(id[0]);
                lp[i] = sycl::tanh(lp[i]) + pp[(i % 10) * 96 + (i / 10)];
            });
        });
    }});
}

void Df3Net::execute() {
    for (auto& l : m_enc) l.custom ? l.custom() : l.prim.execute(m_st, l.args);
    float* hist = m_c0_hist_ptr; const float* cur = m_c0_cur_ptr;
    m_q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>(64, 96), [=](sycl::id<2> id) {
            const size_t base = id[0] * 5 * 96 + id[1];
            for (int t = 0; t < 4; ++t) hist[base + t * 96] = hist[base + (t + 1) * 96];
            hist[base + 4 * 96] = cur[id[0] * 96 + id[1]];
        });
    });
    for (auto& l : m_dec) l.custom ? l.custom() : l.prim.execute(m_st, l.args);
}

void Df3Net::reset() {
    for (auto& [k, m] : m_gru_states) fill_zero(m_q, m);
    for (const char* k : {"erb_in_f32", "df_in_f32", "c0_history"})
        if (auto it = m_mems.find(k); it != m_mems.end()) fill_zero(m_q, it->second);
}

void Df3Net::infer_host(const float* erb, const float* df, float* mask, float* coefs) {
    float eh[96], dh[576];
    m_q.memcpy(eh, m_erb_in_ptr, sizeof(eh)).wait();
    std::memmove(eh, eh + 32, 64 * 4); std::memcpy(eh + 64, erb, 32 * 4);
    m_q.memcpy(m_erb_in_ptr, eh, sizeof(eh));
    m_q.memcpy(dh, m_df_in_ptr, sizeof(dh)).wait();
    for (int ch = 0; ch < 2; ++ch) {
        std::memmove(dh + ch * 288, dh + ch * 288 + 96, 192 * 4);
        for (int i = 0; i < 96; ++i) dh[ch * 288 + 192 + i] = df[i * 2 + ch];
    }
    m_q.memcpy(m_df_in_ptr, dh, sizeof(dh));
    execute();
    m_q.memcpy(mask, m_erb_mask_ptr, 32 * 4);
    m_q.memcpy(coefs, m_df_coefs_ptr, 960 * 4).wait();
}

} // namespace silence_arc::infra
