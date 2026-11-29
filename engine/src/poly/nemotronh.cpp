// src/poly/nemotronh.cpp - the layers of Nemotron-H with routed experts (nemotron_h_moe).  The reference for the math
// is llama.cpp's nemotron_h graph (src/models/nemotron-h.cpp) and its Mamba-2 layer (src/models/mamba-base.cpp,
// build_mamba2_layer()).
//
// Written without a card or the model to run it on: no number of it has been measured, and its output has not
// been compared with llama.cpp's yet (--dump-layers prints the stages to compare).
#include "nemotronh.hpp"

#include "nemotronh_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kTaps = 4;                           // what conv4_bias_silu() is written for; checked at load
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(16) << 20;  // the attention's scores of the tokens it takes at a time
constexpr int kMaxExperts = 512;                   // route_rows()'s limit
// The routed experts take a call's tokens this many at a time: native_mmvq_ids() takes up to 65,535 matrices a
// launch, and their rows' scratch (eu_, ed_) grows with it.
constexpr int kMoeRows = 256;
constexpr int kGatingSigmoid = 2;                  // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID

// A value a file gives once for the model or once a layer.
int64_t of_layer(const MetaValue& v, int il) {
    if (v.type != MetaType::ARRAY) return (int64_t) v.u;
    if ((size_t) il >= v.items.size()) throw std::runtime_error("a per-layer value of the GGUF ends before its layers");
    return (int64_t) v.items[(size_t) il].u;
}

}  // namespace

void NemotronH::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_mamba_ = n_attn_ = 0;
    most_ff_ = most_used_ = 0;
}

void NemotronH::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };

    // Mamba-2
    d_conv_ = shape_i("ssm.conv_kernel");
    d_inner_ = shape_i("ssm.inner_size");
    d_state_ = shape_i("ssm.state_size");
    n_ssm_head_ = shape_i("ssm.time_step_rank");
    n_group_ = shape_i("ssm.group_count");
    need(d_conv_ == kTaps, "ssm.conv_kernel is not 4");
    need(d_state_ == nemotronh::kStateSize, "ssm.state_size is not 128");
    need(n_ssm_head_ > 0 && d_inner_ > 0 && d_inner_ % n_ssm_head_ == 0, "bad ssm.time_step_rank or ssm.inner_size");
    ssm_head_dim_ = d_inner_ / n_ssm_head_;
    need(ssm_head_dim_ <= 256, "a Mamba head of more than 256 rows");
    need(n_group_ > 0 && n_ssm_head_ % n_group_ == 0 && d_inner_ % n_group_ == 0, "bad ssm.group_count");
    need((d_inner_ / n_group_) % 32 == 0 && d_inner_ / n_group_ <= 8192, "a norm group that is not a multiple of 32");
    need(d_inner_ % 32 == 0, "ssm.inner_size is not a multiple of 32");
    conv_ch_ = d_inner_ + 2 * n_group_ * d_state_;
    d_in_proj_ = 2 * d_inner_ + 2 * n_group_ * d_state_ + n_ssm_head_;

    // attention: GQA with the same key heads in every attention layer, and no rotary embedding (llama.cpp's
    // nemotron_h graph turns nothing)
    n_head_ = shape_i("attention.head_count");
    head_dim_ = shape_i("attention.key_length");
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && head_dim_ <= 256 && head_dim_ % 2 == 0, "bad attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "the attention's keys and values differ in length");
    const MetaValue* kv = find("attention.head_count_kv");
    need(kv != nullptr, "no attention.head_count_kv");
    n_kv_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int h = (int) of_layer(*kv, il);
        need(h == 0 || n_head_ % h == 0, "a layer's key heads do not divide its query heads");
        need(h == 0 || n_kv_ == 0 || h == n_kv_, "the attention layers have different key heads");
        if (h) n_kv_ = h;
    }
    need(n_kv_ > 0, "no attention layer");

    // experts
    const MetaValue* latent = find("moe_latent_size");
    latent_ = latent && latent->u > 0 ? (int) latent->u : n_embd_;
    need(latent_ % 256 == 0, "moe_latent_size is not a multiple of 256");
    const MetaValue* gating = find("expert_gating_func");
    need(!gating || (int) gating->u == kGatingSigmoid, "expert_gating_func is not 2 (sigmoid)");
    const MetaValue* shared = find("expert_shared_count");
    need(!shared || (int) shared->u <= 1, "more than one shared expert");
    const MetaValue* norm = find("expert_weights_norm");
    w_norm_ = norm ? norm->u != 0 : false;   // llama.cpp's default for this architecture
    const MetaValue* scale = find("expert_weights_scale");
    w_scale_ = scale ? (float) scale->num() : 0.f;
    need(n_ff_shexp_ % 256 == 0, "the shared expert's width is not a multiple of 256");
    n_ff_ = 0;   // no dense FFN: the expert_feed_forward_length array is read a layer at a time
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;

    need(!sees(), "pictures");   // text only: the vision tower (mmproj) is not read
    if (opt_.kv_format != KvFmt::kFp16) throw std::runtime_error("nemotron_h_moe keeps its attention caches in fp16 only");
    // A guess needs a copy of every Mamba layer's state (168 MiB for Bolt): with no draft block a window rarely
    // has guesses, so two tokens (one copy) unless --window asks for more.
    if (opt_.window == 0) opt_.window = 2;

    // Every expert goes to VRAM (nemotronh.hpp): say so plainly before the load fails at a large allocation.
    if (!split_) {
        size_t bytes = 0;
        gg_->each([&](const TensorInfo& t) {
            if (t.name != "token_embd.weight") bytes += gg_->payload(t);   // the token table stays in the file
        });
        if (!gg_->find("output.weight")) bytes += gg_->payload(*gg_->find("token_embd.weight"));
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        std::fprintf(stderr, "strata-poly: nemotron_h_moe: every weight and expert in VRAM: %.1f GiB of %.1f GiB free\n",
                     double(bytes) / double(1ull << 30), double(free_b) / double(1ull << 30));
        if (bytes > free_b)
            throw std::runtime_error("this model needs " + std::to_string(bytes >> 20) + " MiB of VRAM for its weights " +
                                     "and the card has " + std::to_string(free_b >> 20) + " MiB free: strata-poly " +
                                     "runs nemotron_h_moe with every expert on the card (experts in RAM are not " +
                                     "supported for it yet)");
    }
}

void NemotronH::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    auto none = [&](const char* n) {
        if (tensor(il, n)) throw std::runtime_error("unsupported model: " + blk(il, n) + ", which this engine does not run");
    };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.fixed = true;   // no host value in any launch; the attention reads the position on the card when recorded
    if (tensor(il, "ssm_in.weight")) {
        B.kind = Kind::kMamba;
        B.ssm_in = mat("ssm_in.weight", n_embd_, d_in_proj_);
        B.ssm_out = mat("ssm_out.weight", d_inner_, n_embd_);
        B.conv_w = f32("ssm_conv1d.weight", d_conv_, conv_ch_);
        if (tensor(il, "ssm_conv1d.bias")) B.conv_b = f32("ssm_conv1d.bias", conv_ch_);
        B.dt_b = f32("ssm_dt.bias", n_ssm_head_);
        B.ssm_a = f32("ssm_a", 1, n_ssm_head_);   // -exp(A_log), as the converter writes it
        B.ssm_d = f32("ssm_d", 1, n_ssm_head_);
        B.ssm_norm = f32("ssm_norm.weight", d_inner_ / n_group_, n_group_);
        ++n_mamba_;
        return;
    }
    if (tensor(il, "attn_q.weight")) {
        B.kind = Kind::kAttn;
        none("attn_q.bias");
        none("attn_k.bias");
        none("attn_v.bias");
        none("attn_output.bias");
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        ++n_attn_;
        return;
    }
    if (!tensor(il, "ffn_gate_inp.weight"))
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) +
                                 " is neither Mamba, attention nor experts (a dense FFN layer?)");
    B.kind = Kind::kMoe;
    none("ffn_gate_exps.weight");   // the experts here are up -> squared ReLU -> down, without a gate
    const TensorInfo* gate = tensor(il, "ffn_gate_inp.weight");
    const TensorInfo* up = tensor(il, "ffn_up_exps.weight");
    const TensorInfo* down = tensor(il, "ffn_down_exps.weight");
    if (gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_)
        throw std::runtime_error(blk(il, "ffn_gate_inp.weight") + " is " + shape_of(*gate) + ", expected [" +
                                 std::to_string(n_embd_) + ", experts]");
    B.n_exp = (int) gate->shape[1];
    if (B.n_exp < 1 || B.n_exp > kMaxExperts || B.n_exp > n_expert_)
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) + " has " + std::to_string(B.n_exp) +
                                 " experts (1 to 512, at most expert_count)");
    if (!up || up->shape.size() != 3 || (int64_t) up->shape[0] != latent_ || (int64_t) up->shape[2] != B.n_exp)
        throw std::runtime_error(blk(il, "ffn_up_exps.weight") + " is " + (up ? shape_of(*up) : "missing") +
                                 ", expected [" + std::to_string(latent_) + ", width, " + std::to_string(B.n_exp) + "]");
    B.n_ff = (int) up->shape[1];
    const MetaValue* used = meta_in(*gg_, "expert_used_count");
    B.n_used = used ? (int) of_layer(*used, il) : n_used_;
    if (B.n_used < 1 || B.n_used > kMaxUsed || B.n_used > B.n_exp || B.n_ff % 256 != 0)
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) + " takes " +
                                 std::to_string(B.n_used) + " of " + std::to_string(B.n_exp) + " experts " +
                                 std::to_string(B.n_ff) + " wide");
    most_ff_ = std::max(most_ff_, B.n_ff);
    most_used_ = std::max(most_used_, B.n_used);

    B.router = upload(gate, blk(il, "ffn_gate_inp.weight"), n_embd_, B.n_exp, kF32);
    const TensorInfo* b = tensor(il, "exp_probs_b.bias");
    if (!b || b->type != kTypeF32 || (int64_t) b->elements() != B.n_exp)
        throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + (b ? shape_of(*b) : "missing") +
                                 ", expected F32 [" + std::to_string(B.n_exp) + "]");
    B.h_probs_b.assign((size_t) B.n_exp, 0.f);
    std::memcpy(B.h_probs_b.data(), home(*b).data(*b), (size_t) B.n_exp * sizeof(float));
    B.probs_b = upload(b, blk(il, "exp_probs_b.bias"), B.n_exp, 1, kF32);
    if (tensor(il, "ffn_latent_down.weight")) {
        B.lat_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.lat_up = mat("ffn_latent_up.weight", latent_, n_embd_);
    } else if (latent_ != n_embd_) {
        throw std::runtime_error("unsupported model: " + blk(il, "ffn_latent_down.weight") + " is missing");
    }
    B.exp_up = upload(up, blk(il, "ffn_up_exps.weight"), latent_, (int64_t) B.n_ff * B.n_exp, kAnyMat);
    B.exp_down = upload(down, blk(il, "ffn_down_exps.weight"), B.n_ff, (int64_t) latent_ * B.n_exp, kAnyMat);
    for (const Dev* d : {&B.exp_up, &B.exp_down})
        if (d->type != up->type || d->type != down->type || !kernels::native_mmvq_ids_supported((int) d->type) ||
            d->scale != 1.0f)
            throw std::runtime_error("unsupported model: layer " + std::to_string(il) +
                                     "'s routed experts are of a type the card's expert kernels do not take as it is");
    const size_t up_all = home(*up).payload(*up), down_all = home(*down).payload(*down);
    if (up_all % (size_t) B.n_exp || down_all % (size_t) B.n_exp)
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) + "'s experts are not of one size");
    B.up_bytes = up_all / (size_t) B.n_exp;
    B.down_bytes = down_all / (size_t) B.n_exp;
    B.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
    B.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    if (dense_) {   // the second pass: the experts are on the card, at known places
        std::vector<const void*> ups((size_t) B.n_exp), downs((size_t) B.n_exp);
        for (int e = 0; e < B.n_exp; ++e) {
            ups[(size_t) e] = (const uint8_t*) B.exp_up.p + (size_t) e * B.up_bytes;
            downs[(size_t) e] = (const uint8_t*) B.exp_down.p + (size_t) e * B.down_bytes;
        }
        B.up_tab = (const void**) dmalloc(ups.size() * sizeof(void*), "the experts' tables");
        B.down_tab = (const void**) dmalloc(downs.size() * sizeof(void*), "the experts' tables");
        h2d(B.up_tab, ups.data(), ups.size() * sizeof(void*));
        h2d(B.down_tab, downs.data(), downs.size() * sizeof(void*));
        ck(cudaStreamSynchronize(cs(st_)), "the experts' tables");   // the host vectors go out of scope
    }
}

size_t NemotronH::recurrent_floats() const {
    return (size_t) n_mamba_ * ((size_t) (kTaps - 1) * conv_ch_ + (size_t) n_ssm_head_ * ssm_head_dim_ * d_state_);
}

int NemotronH::widest() const { return std::max({d_inner_, n_head_ * head_dim_, latent_, most_ff_}); }

// Each Mamba layer's convolution and scan states in state_, one after the other; the attention layers' caches.
void NemotronH::alloc_caches() {
    const size_t row = (size_t) n_kv_ * head_dim_;
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.kind == Kind::kAttn) {
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
        } else if (B.kind == Kind::kMamba) {
            B.conv_state = st;
            st += (size_t) (kTaps - 1) * conv_ch_;
            B.ssm_state = st;
            st += (size_t) n_ssm_head_ * ssm_head_dim_ * d_state_;
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
}

// Per-token buffers hold buf_rows_ tokens, row after row; the routed experts' hold moe_rows_ tokens' picks.
void NemotronH::assign_scratch() {
    const size_t n = (size_t) buf_rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    zx_ = fbuf(n * d_in_proj_);
    xbc_ = fbuf(n * conv_ch_);
    y_ = fbuf(n * d_inner_);
    yn_ = fbuf(n * d_inner_);
    q_ = fbuf(heads);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_n_ = std::max((size_t) chunk_ * n_head_ * opt_.max_context,
                        attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
    score_ = fbuf(score_n_);
    awork_ = buf_rows_ >= kStageRows ? fbuf(heads + heads / 2 + 1 + 3 * n * n_head_) : nullptr;
    moe_rows_ = std::min(buf_rows_, kMoeRows);
    const size_t picks = (size_t) moe_rows_ * std::max(most_used_, 1), ff = (size_t) std::max(most_ff_, 256);
    lat_ = fbuf(n * latent_);
    latq_ = fbuf((n * kernels::native_q8_1_bytes(latent_) + 3) / 4);
    ids_ = (int32_t*) fbuf(picks);
    wts_ = fbuf(picks);
    eu_ = fbuf(picks * ff);
    euq_ = fbuf((picks * kernels::native_q8_1_bytes((int) ff) + 3) / 4);
    ed_ = fbuf(picks * latent_);
    mo_ = fbuf((size_t) moe_rows_ * latent_);
}

void NemotronH::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.kind != Kind::kMamba || !B.conv_state) return;
    // the layer's two states lie together in state_, the convolution's first
    const size_t floats = (size_t) (kTaps - 1) * conv_ch_ + (size_t) n_ssm_head_ * ssm_head_dim_ * d_state_;
    ck(cudaMemcpyAsync(dst + (size_t) (B.conv_state - state_) * sizeof(float), B.conv_state, floats * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// The attention layers' rows of the whole context: keys then values, layer after layer.
size_t NemotronH::card_row_bytes() const { return (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t); }

void NemotronH::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (B.kind != Kind::kAttn || n == 0 || !B.keys) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost),
               "save rows");
            dst += (size_t) n * row;
        }
    }
}

void NemotronH::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (B.kind != Kind::kAttn || n == 0 || !B.keys) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + (size_t) first * row, src + (size_t) (first - from) * row,
                          (size_t) n * row, cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * row;
        }
    }
}

// The Mamba-2 mixer (build_mamba2_layer()): z | x B C | dt from one projection; x B C through the convolution and
// its SiLU; the scan; y * silu(z), normed in groups; the output projection.
void NemotronH::mamba(Block& B, int il, int n) {
    lin(B.ssm_in, xn_, zx_, n, xq_);
    dbg("ssm_in", il, zx_, d_in_proj_);
    float* conv_snap = snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr;
    float* ssm_snap = snap_bits_ ? snap_at_ + (B.ssm_state - state_) : nullptr;
    nemotronh::conv4_bias_silu(zx_ + d_inner_, d_in_proj_, B.conv_state, fp(B.conv_w), B.conv_b.p ? fp(B.conv_b) : nullptr,
                               xbc_, conv_ch_, n, st_, conv_snap, rec_n_, snap_bits_);
    dbg("ssm_conv", il, xbc_, conv_ch_);
    nemotronh::ssm_scan(xbc_, conv_ch_, zx_ + 2 * d_inner_ + 2 * n_group_ * d_state_, d_in_proj_, fp(B.dt_b),
                        fp(B.ssm_a), fp(B.ssm_d), B.ssm_state, y_, n_ssm_head_, ssm_head_dim_, n_group_, n, st_,
                        ssm_snap, rec_n_, snap_bits_);
    dbg("ssm_y", il, y_, d_inner_);
    nemotronh::gated_group_norm(y_, zx_, d_in_proj_, fp(B.ssm_norm), yn_, d_inner_, d_inner_ / n_group_, n, rms_eps_,
                                st_);
    lin(B.ssm_out, yn_, ao_, n);
}

// The attention: no turn and no norm on the heads, the keys and values into the caches.
void NemotronH::attn(Block& B, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    lin(B.wq, xn_, q_, n, xq_);
    lin(B.wk, xn_, k_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    if (at) {
        store_f16_at(k_, B.keys, n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals, n_kv_ * head_dim_, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals, n_kv_ * head_dim_, pos, n, st_);
    }
    const float scale = 1.f / std::sqrt((float) head_dim_);
    if (n >= kStageRows) {
        attend_batch(blas_, q_, B.keys, B.vals, pos, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_);
    } else {
        attend(q_, B.keys, B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, at,
               at ? room(n) : 0, score_n_);
    }
    lin(B.wo, att_, ao_, n);
}

// The mixture (build_ffn_layer()): the router on the normed input, routed on the card; the routed experts in the
// latent, every one of them in VRAM, a call's tokens moe_rows_ at a time; their weighted sum back up (into ao_); the
// shared expert on the whole width (into fo_).
void NemotronH::moe(Block& B, int il, int n) {
    lin(B.router, xn_, rl_, n, xq_);
    const float* lat = xn_;
    if (B.lat_down.p) {
        lin(B.lat_down, xn_, lat_, n, xq_);
        lat = lat_;
    }
    const size_t lat_row = kernels::native_q8_1_bytes(latent_), ff_row = kernels::native_q8_1_bytes(B.n_ff);
    kernels::native_quantize_q8_1(lat, latq_, latent_ * n, 1, st_);
    float* out = B.lat_up.p ? mo_ : ao_;   // without a latent the experts' sum is the layer's output itself
    for (int t0 = 0; t0 < n; t0 += moe_rows_) {
        const int m = std::min(moe_rows_, n - t0), picks = m * B.n_used;
        route_rows(rl_ + (size_t) t0 * B.n_exp, B.n_exp, B.n_used, m, 1, 1.f, fp(B.probs_b), nullptr, w_norm_, w_scale_,
                   ids_, wts_, st_);
        kernels::MmvqIds up{};
        up.table = B.up_tab;
        up.ids = ids_;
        up.offset = 0;
        up.x = (const uint8_t*) latq_ + (size_t) t0 * lat_row;
        up.x_stride = lat_row;
        up.x_every = B.n_used;
        up.y = eu_;
        up.y_stride = (size_t) B.n_ff;
        if (!kernels::native_mmvq_ids((int) B.exp_up.type, up, picks, latent_, B.n_ff, st_))
            throw std::runtime_error("this build has no expert kernel for nemotron_h_moe's experts");
        nemotronh::relu_sq(eu_, (size_t) picks * B.n_ff, st_);
        kernels::native_quantize_q8_1(eu_, euq_, B.n_ff * picks, 1, st_);
        kernels::MmvqIds dn{};
        dn.table = B.down_tab;
        dn.ids = ids_;
        dn.offset = 0;
        dn.x = euq_;
        dn.x_stride = ff_row;
        dn.x_every = 1;
        dn.y = ed_;
        dn.y_stride = (size_t) latent_;
        if (!kernels::native_mmvq_ids((int) B.exp_down.type, dn, picks, B.n_ff, latent_, st_))
            throw std::runtime_error("this build has no expert kernel for nemotron_h_moe's experts");
        float* sum = out == mo_ ? mo_ : out + (size_t) t0 * latent_;
        ck(cudaMemsetAsync(sum, 0, (size_t) m * latent_ * sizeof(float), cs(st_)), "experts");
        moe_sum(ed_, wts_, sum, latent_, B.n_used, m, st_);
        if (out == mo_) lin(B.lat_up, mo_, ao_ + (size_t) t0 * n_embd_, m);
    }
    dbg("ffn_moe", il, ao_, n_embd_);
    // the shared expert, beside them
    lin(B.sh_up, xn_, h_, n, xq_);
    nemotronh::relu_sq(h_, (size_t) n * n_ff_shexp_, st_);
    lin(B.sh_down, h_, fo_, n);
    dbg("ffn_shexp", il, fo_, n_embd_);
}

// The recordings of an attention layer's head are numbered by the rows they are sized for.
int NemotronH::head_key(int il, int n) const { return blocks_[(size_t) il].kind == Kind::kAttn ? room_key(n) : 0; }

// A whole layer: every layer is dense to the engine (Layer::moe stays false), so the head is all of it.
void NemotronH::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_,
                                      sum_threads(n_embd_), st_);
    dbg("attn_norm", il, xn_, n_embd_);
    switch (B.kind) {
    case Kind::kMamba: mamba(B, il, n); break;
    case Kind::kAttn: attn(B, pos_, n); break;
    case Kind::kMoe:
        moe(B, il, n);
        axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
        break;
    }
    axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
    dbg("l_out", il, r_, n_embd_);
}

void NemotronH::layer_tail(Layer&, int, int) {}   // never called: no layer has routed experts of the engine's

void NemotronH::moe_shared(const Layer&, int, int) {}   // the same

void NemotronH::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// What ggml's MoE graph does for this model, on the host (the engine asks it only of layers it routes, which these
// are not; kept to the card's route_rows() for a test to compare): sigmoid gates, the n_used largest of gate + bias,
// and weights from the bare gates, made to sum to one and scaled.
void NemotronH::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const Block& B = blocks_[(size_t) il];
    float* pick = probs + B.n_exp;
    for (int e = 0; e < B.n_exp; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + B.h_probs_b[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < B.n_used; ++k) {
        int best = 0;
        for (int e = 1; e < B.n_exp; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < B.n_used; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

}  // namespace strata::poly
