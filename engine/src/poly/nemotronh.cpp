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
// launch, and their rows' scratch (eu_, ed_, about 0.3 MiB a token) grows with it.  A prompt batch's MMQ products
// fill their tiles better the more rows each expert has.
constexpr int kMoeRows = 512;
// VRAM own_experts() leaves beside the experts it puts on the card, where --vram-reserve-mib does not say: the
// recordings, cuBLAS's work memory and what the driver takes as the card runs (not measured for this model).
constexpr size_t kReserveBytes = size_t(1024) << 20;
// The staging buffer a prompt batch copies the experts in the file through, where --stage-mib does not say.
constexpr size_t kStageBytes = size_t(512) << 20;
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

    // The weights beside the routed experts all go to VRAM: say so plainly before the load fails at a large
    // allocation.  The routed experts take what is left (own_experts()).
    if (!split_) {
        size_t bytes = 0, experts = 0;
        gg_->each([&](const TensorInfo& t) {
            const bool routed = t.name.find("_exps.") != std::string::npos;
            if (t.name != "token_embd.weight") (routed ? experts : bytes) += gg_->payload(t);   // the table stays in the file
        });
        if (!gg_->find("output.weight")) bytes += gg_->payload(*gg_->find("token_embd.weight"));
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        std::fprintf(stderr, "strata-poly: nemotron_h_moe: %.1f GiB of weights beside the routed experts and %.1f GiB of "
                             "routed experts, %.1f GiB of VRAM free\n",
                     double(bytes) / double(1ull << 30), double(experts) / double(1ull << 30),
                     double(free_b) / double(1ull << 30));
        if (bytes > free_b)
            throw std::runtime_error("this model needs " + std::to_string(bytes >> 20) + " MiB of VRAM for its weights " +
                                     "beside the routed experts and the card has " + std::to_string(free_b >> 20) +
                                     " MiB free");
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
    // the routed experts stay where the file has them; own_experts() puts as many on the card as fit
    if (!down || down->shape.size() != 3 || (int64_t) down->shape[0] != B.n_ff ||
        (int64_t) down->shape[1] != latent_ || (int64_t) down->shape[2] != B.n_exp)
        throw std::runtime_error(blk(il, "ffn_down_exps.weight") + " is " + (down ? shape_of(*down) : "missing") +
                                 ", expected [" + std::to_string(B.n_ff) + ", " + std::to_string(latent_) + ", " +
                                 std::to_string(B.n_exp) + "]");
    if (up->type != down->type || !kernels::native_mmvq_ids_supported((int) up->type) || global_scale(*up) != 1.0f ||
        global_scale(*down) != 1.0f)
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) +
                                 "'s routed experts are of a type the card's expert kernels do not take as it is");
    std::string why;
    if (!nemotronh::cpu_types_ok((int) up->type, latent_, B.n_ff, why))
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) + ": " + why);
    B.exp_type = up->type;
    const size_t up_all = home(*up).payload(*up), down_all = home(*down).payload(*down);
    if (up_all % (size_t) B.n_exp || down_all % (size_t) B.n_exp)
        throw std::runtime_error("unsupported model: layer " + std::to_string(il) + "'s experts are not of one size");
    B.up_bytes = up_all / (size_t) B.n_exp;
    B.down_bytes = down_all / (size_t) B.n_exp;
    B.up_file = home(*up).data(*up);
    B.down_file = home(*down).data(*down);
    // a slot: the up matrix, then the down one, each at a multiple of 256 bytes (the products' blocks read whole)
    B.down_at = (B.up_bytes + 255) / 256 * 256;
    B.slot_stride = B.down_at + (B.down_bytes + 255) / 256 * 256;
    B.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
    B.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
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

// Per-token buffers hold buf_rows_ tokens, row after row; the routed experts' hold moe_rows_ tokens' picks.  A prompt
// batch's layout (buf_rows_ from kStageRows) also has what this class's MMQ products need: the quantized rows, and the
// work memory Mmq::work() says the largest of them takes, so that no product allocates.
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
    pick_ids_ = (int32_t*) fbuf(picks);
    wts_ = fbuf(picks);
    eu_ = fbuf(picks * ff);
    euq_ = fbuf((picks * kernels::native_q8_1_bytes((int) ff) + 3) / 4);
    ed_ = fbuf(picks * latent_);
    mo_ = fbuf((size_t) moe_rows_ * latent_);
    cpu_out_ = fbuf((size_t) moe_rows_ * latent_);
    mq_a_ = mq_b_ = nullptr;
    work_f_ = work_h_ = nullptr;
    if (buf_rows_ < kStageRows) return;
    // the products a prompt batch takes through MMQ: the dense matrices of a layer, and the routed experts by ids
    Mmq::Work need;
    int64_t widest_in = latent_;
    const auto take = [&](const Dev& d, int64_t rows, bool by_ids, int64_t ld) {
        if (!Mmq::fits((int) d.type, d.n_out, d.n_in)) return;
        const Mmq::Work w = Mmq::work((int) d.type, d.n_out, d.n_in, rows, by_ids, ld);
        need.floats = std::max(need.floats, w.floats);
        need.halves = std::max(need.halves, w.halves);
        widest_in = std::max<int64_t>(widest_in, d.n_in);
    };
    for (const Block& B : blocks_) {
        for (const Dev* d : {&B.ssm_in, &B.ssm_out, &B.wq, &B.wk, &B.wv, &B.wo, &B.lat_down, &B.lat_up, &B.sh_up,
                             &B.sh_down})
            if (d->n_in > 0) take(*d, (int64_t) n, false, d->n_out);
        if (B.kind == Kind::kMoe) {
            take(Dev{nullptr, B.exp_type, latent_, B.n_ff}, (int64_t) picks, true, B.n_ff);
            take(Dev{nullptr, B.exp_type, B.n_ff, latent_}, (int64_t) picks, true, latent_);
        }
    }
    mq_a_ = fbuf((Mmq::q8_bytes((int64_t) std::max(picks, n), widest_in) + 3) / 4);
    mq_b_ = fbuf((Mmq::q8_bytes((int64_t) picks, (int64_t) ff) + 3) / 4);
    work_f_ = need.floats ? fbuf(need.floats) : nullptr;
    work_h_ = need.halves ? fbuf((need.halves + 1) / 2) : nullptr;
    if (scratch_) {
        if (!mmq_own_) mmq_own_ = std::make_unique<Mmq>();
        mmq_own_->give(work_f_, need.floats, work_h_, need.halves, blas_);
    }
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
    plin(B.ssm_in, xn_, zx_, n, xq_);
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
    plin(B.ssm_out, yn_, ao_, n);
}

// The attention: no turn and no norm on the heads, the keys and values into the caches.
void NemotronH::attn(Block& B, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    plin(B.wq, xn_, q_, n, xq_);
    plin(B.wk, xn_, k_, n, xq_);
    plin(B.wv, xn_, v_, n, xq_);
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
    plin(B.wo, att_, ao_, n);
}

// The routed experts to VRAM, as many as it has room for beside the attention caches' growth to the whole context and
// a reserve: the most used first by the expert profile (setup's pack keeps one, and save_profile() adds this run's
// picks to it), and without one the same share of every layer.  Each layer's go into slots of their own, in their
// order; the others stay in the mapped file, computed on the CPU a few tokens at a time and staged for a prompt batch.
void NemotronH::own_experts() {
    struct Cand {
        int il, e;
        int64_t used;
        double rank;
    };
    std::vector<Cand> all;
    size_t total = 0, most_slot = 0, most_mat = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (B.kind != Kind::kMoe || !runs(il)) continue;
        B.slot_of.assign((size_t) B.n_exp, -1);
        for (int e = 0; e < B.n_exp; ++e) {
            const size_t i = (size_t) il * n_expert_ + (size_t) e;
            all.push_back({il, e, prior_.empty() || i >= prior_.size() ? 0 : prior_[i], (e + 0.5) / B.n_exp});
        }
        total += (size_t) B.n_exp * B.slot_stride;
        most_slot = std::max(most_slot, B.slot_stride);
        most_mat = std::max({most_mat, B.up_bytes, B.down_bytes});
    }
    if (all.empty()) return;
    zero_ = (uint8_t*) dmalloc(most_mat + kTail, "the experts' zero matrix");
    zero_vram(zero_, most_mat + kTail);
    size_t free_b = 0, total_b = 0;
    ck(cudaStreamSynchronize(cs(st_)), "own experts");
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t kv = card_row_bytes() * (size_t) opt_.max_context * (size_t) (opt_.batch + 1);
    const size_t reserve = opt_.vram_reserve_mib >= 0 ? (size_t) opt_.vram_reserve_mib << 20 : kReserveBytes;
    size_t budget = free_b > kv + reserve ? free_b - kv - reserve : 0;
    if (!opt_.gpu_experts) budget = 0;
    if (total > budget && rows_ >= kStageRows) {   // some stay in the file: a prompt batch stages them
        stage_bytes_ = std::max(opt_.stage_mib > 0 ? (size_t) opt_.stage_mib << 20 : kStageBytes, most_slot);
        budget = budget > stage_bytes_ ? budget - stage_bytes_ : 0;
    }
    std::stable_sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) {
        return a.used != b.used ? a.used > b.used : a.rank != b.rank ? a.rank < b.rank : a.il < b.il;
    });
    // STRATA_GPU_EXPERTS=N (Engine::expert_cap_): exactly the first N of that order, for tests that compare runs
    size_t held = 0;
    int taken = 0;
    for (const Cand& c : all) {
        Block& B = blocks_[(size_t) c.il];
        if (expert_cap_ >= 0 && taken >= expert_cap_) break;
        if (held + B.slot_stride > budget) continue;
        held += B.slot_stride;
        B.slot_of[(size_t) c.e] = 0;   // numbered below, in the experts' order
        ++taken;
    }
    int on_card = 0, experts = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (B.kind != Kind::kMoe || !runs(il)) continue;
        B.expert_of.clear();
        for (int e = 0; e < B.n_exp; ++e)
            if (B.slot_of[(size_t) e] >= 0) {
                B.slot_of[(size_t) e] = (int32_t) B.expert_of.size();
                B.expert_of.push_back(e);
            }
        B.n_slots = (int) B.expert_of.size();
        if (B.n_slots > 0) B.arena = (uint8_t*) dmalloc((size_t) B.n_slots * B.slot_stride + kTail, "the routed experts");
        for (int s = 0; s < B.n_slots; ++s) {
            const size_t e = (size_t) B.expert_of[(size_t) s];
            h2d(B.arena + (size_t) s * B.slot_stride, B.up_file + e * B.up_bytes, B.up_bytes);
            h2d(B.arena + (size_t) s * B.slot_stride + B.down_at, B.down_file + e * B.down_bytes, B.down_bytes);
        }
        std::vector<const void*> ups((size_t) B.n_exp), downs((size_t) B.n_exp);
        for (int e = 0; e < B.n_exp; ++e) {
            const int s = B.slot_of[(size_t) e];
            ups[(size_t) e] = s < 0 ? zero_ : B.arena + (size_t) s * B.slot_stride;
            downs[(size_t) e] = s < 0 ? zero_ : B.arena + (size_t) s * B.slot_stride + B.down_at;
        }
        B.up_tab = (const void**) dmalloc(ups.size() * sizeof(void*), "the experts' tables");
        B.down_tab = (const void**) dmalloc(downs.size() * sizeof(void*), "the experts' tables");
        h2d(B.up_tab, ups.data(), ups.size() * sizeof(void*));
        h2d(B.down_tab, downs.data(), downs.size() * sizeof(void*));
        ck(cudaStreamSynchronize(cs(st_)), "the experts' tables");   // the host vectors go out of scope
        // a layer with experts in the file waits for the CPU's: its launches are made each time, not replayed
        layers_[(size_t) il].fixed = B.all_on_card();
        on_card += B.n_slots;
        experts += B.n_exp;
    }
    if (stage_bytes_) stage_ = (uint8_t*) dmalloc(stage_bytes_ + kTail, "the experts' staging buffer");
    // the host's share of a call's experts, and a prompt batch's tables
    picks_most_ = moe_rows_ * std::max(most_used_, 1);
    tab_ints_ = (size_t) kMaxExperts + 1 + 2 * ((size_t) picks_most_ + (size_t) Mmq::kIdsTail);
    h_ids_p_ = (int32_t*) hmalloc((size_t) picks_most_ * sizeof(int32_t), "pinned memory");
    h_wts_p_ = (float*) hmalloc((size_t) picks_most_ * sizeof(float), "pinned memory");
    h_lat_p_ = (float*) hmalloc((size_t) moe_rows_ * latent_ * sizeof(float), "pinned memory");
    h_out_p_ = (float*) hmalloc((size_t) moe_rows_ * latent_ * sizeof(float), "pinned memory");
    h_tab_ = (int32_t*) hmalloc(tab_ints_ * sizeof(int32_t), "pinned memory");
    d_tab_ = (int32_t*) dmalloc(tab_ints_ * sizeof(int32_t), "scratch");
    std::vector<int32_t> ramp((size_t) picks_most_ + (size_t) Mmq::kIdsTail);
    for (size_t i = 0; i < ramp.size(); ++i) ramp[i] = (int32_t) i;
    iota_ids_ = (int32_t*) dmalloc(ramp.size() * sizeof(int32_t), "scratch");
    h2d(iota_ids_, ramp.data(), ramp.size() * sizeof(int32_t));
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
    ev_cpu_ = ev;
    ck(cudaStreamSynchronize(cs(st_)), "own experts");
    std::fprintf(stderr, "strata-poly: nemotron_h_moe: %d of %d routed experts in VRAM (%.1f of %.1f GiB)%s%s\n", on_card,
                 experts, double(held) / double(1ull << 30), double(total) / double(1ull << 30),
                 prior_.empty() ? ", no expert profile: the same share of each layer" : ", the most used first",
                 stage_bytes_ ? "; the others on the CPU, staged for a prompt batch" : "");
}

void NemotronH::plin(const Dev& w, const float* x, float* y, int n, const void* xq) {
    if (n >= kStageRows && mmq_own_ && mq_a_ && w.type != kTypeF32 && w.type != kTypeBF16 &&
        Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        Mmq::quantize(x, nullptr, mq_a_, (int) w.type, w.n_in, w.n_in, n, st_);
        mmq_own_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mq_a_, nullptr, nullptr, n, n, y, w.n_out, st_);
        if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);   // an NVFP4 matrix's global scale
        return;
    }
    lin(w, x, y, n, xq);
}

// A few tokens' picks through the card's expert products: native_mmvq_ids() takes a matrix a pick from the layer's
// table, where an expert in the file is the zero matrix (its products come out 0, and the CPU adds its own).
void NemotronH::moe_mmvq(Block& B, int, const float*, int t0, int m) {
    const int picks = m * B.n_used;
    const size_t lat_row = kernels::native_q8_1_bytes(latent_), ff_row = kernels::native_q8_1_bytes(B.n_ff);
    kernels::MmvqIds up{};
    up.table = B.up_tab;
    up.ids = pick_ids_;
    up.offset = 0;
    up.x = (const uint8_t*) latq_ + (size_t) t0 * lat_row;
    up.x_stride = lat_row;
    up.x_every = B.n_used;
    up.y = eu_;
    up.y_stride = (size_t) B.n_ff;
    if (!kernels::native_mmvq_ids((int) B.exp_type, up, picks, latent_, B.n_ff, st_))
        throw std::runtime_error("this build has no expert kernel for nemotron_h_moe's experts");
    nemotronh::relu_sq(eu_, (size_t) picks * B.n_ff, st_);
    kernels::native_quantize_q8_1(eu_, euq_, B.n_ff * picks, 1, st_);
    kernels::MmvqIds dn{};
    dn.table = B.down_tab;
    dn.ids = pick_ids_;
    dn.offset = 0;
    dn.x = euq_;
    dn.x_stride = ff_row;
    dn.x_every = 1;
    dn.y = ed_;
    dn.y_stride = (size_t) latent_;
    if (!kernels::native_mmvq_ids((int) B.exp_type, dn, picks, B.n_ff, latent_, st_))
        throw std::runtime_error("this build has no expert kernel for nemotron_h_moe's experts");
}

// A prompt batch's picks through MMQ, grouped by the matrix they take: first the card's slots, then the experts in
// the file, copied into the staging buffer as many at a time as it holds.  Each group's up products come out in the
// group's order, and its down products go to the picks' own rows of ed_.
void NemotronH::moe_mmq(Block& B, int il, const float* lat, int t0, int m) {
    const int k = B.n_used, picks = m * k;
    ck(cudaMemcpyAsync(h_ids_p_, pick_ids_, (size_t) picks * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)), "picks");
    ck(cudaStreamSynchronize(cs(st_)), "picks");
    if (!use_.empty())
        for (int j = 0; j < picks; ++j) ++use_[(size_t) il * n_expert_ + (size_t) h_ids_p_[j]];
    const float* x = lat + (size_t) t0 * latent_;
    std::vector<int32_t> mat((size_t) picks);
    const auto group = [&](const uint8_t* base, int n_mats) {
        std::vector<int32_t> count((size_t) n_mats + 1, 0);
        int rows = 0, most = 0;
        for (int j = 0; j < picks; ++j)
            if (mat[(size_t) j] >= 0) ++count[(size_t) mat[(size_t) j] + 1], ++rows;
        if (rows == 0) return;
        ck(cudaStreamSynchronize(cs(st_)), "experts");   // the last group's tables are read: h_tab_ is free again
        int32_t* bounds = h_tab_;
        int32_t* tok = bounds + n_mats + 1;
        int32_t* dst = tok + rows + Mmq::kIdsTail;
        bounds[0] = 0;
        for (int e = 0; e < n_mats; ++e) {
            most = std::max(most, count[(size_t) e + 1]);
            bounds[e + 1] = bounds[e] + count[(size_t) e + 1];
        }
        std::vector<int32_t> at(bounds, bounds + n_mats);
        for (int j = 0; j < picks; ++j)
            if (mat[(size_t) j] >= 0) {
                const int i = at[(size_t) mat[(size_t) j]]++;
                tok[i] = j / k;
                dst[i] = j;
            }
        for (int i = rows; i < rows + (int) Mmq::kIdsTail; ++i) tok[i] = dst[i] = 0;
        const size_t ints = (size_t) (n_mats + 1) + 2 * ((size_t) rows + Mmq::kIdsTail);
        ck(cudaMemcpyAsync(d_tab_, h_tab_, ints * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "experts");
        const int32_t* d_bounds = d_tab_;
        const int32_t* d_tok = d_bounds + n_mats + 1;
        const int32_t* d_dst = d_tok + rows + Mmq::kIdsTail;
        mmq_own_->mirror(d_bounds, bounds, (size_t) (n_mats + 1) * sizeof(int32_t));
        const int type = (int) B.exp_type;
        Mmq::quantize(x, d_tok, mq_a_, type, latent_, latent_, rows, st_);
        mmq_own_->mul(base, type, B.n_ff, latent_, B.slot_stride, n_mats, mq_a_, d_bounds, iota_ids_, rows, most, eu_,
                      B.n_ff, st_);
        nemotronh::relu_sq(eu_, (size_t) rows * B.n_ff, st_);
        Mmq::quantize(eu_, nullptr, mq_b_, type, B.n_ff, B.n_ff, rows, st_);
        mmq_own_->mul(base + B.down_at, type, latent_, B.n_ff, B.slot_stride, n_mats, mq_b_, d_bounds, d_dst, rows, most,
                      ed_, latent_, st_);
    };
    for (int j = 0; j < picks; ++j) mat[(size_t) j] = B.slot_of[(size_t) h_ids_p_[j]];
    if (B.n_slots > 0) group(B.arena, B.n_slots);
    if (B.all_on_card()) return;
    // the experts in the file this batch takes, in the order it first takes them
    std::vector<int32_t> off, stage_of((size_t) B.n_exp, -1);
    for (int j = 0; j < picks; ++j) {
        const int e = h_ids_p_[j];
        if (B.slot_of[(size_t) e] < 0 && stage_of[(size_t) e] == -1) {
            stage_of[(size_t) e] = -2;
            off.push_back(e);
        }
    }
    const int cap = (int) std::max<size_t>(1, stage_bytes_ / B.slot_stride);
    for (size_t g0 = 0; g0 < off.size(); g0 += (size_t) cap) {
        const size_t g1 = std::min(off.size(), g0 + (size_t) cap);
        ck(cudaStreamSynchronize(cs(st_)), "staging");   // the group before is done with the staging buffer
        for (size_t i = g0; i < g1; ++i) {
            const size_t e = (size_t) off[i], s = i - g0;
            stage_of[e] = (int32_t) s;
            h2d(stage_ + s * B.slot_stride, B.up_file + e * B.up_bytes, B.up_bytes);
            h2d(stage_ + s * B.slot_stride + B.down_at, B.down_file + e * B.down_bytes, B.down_bytes);
        }
        for (int j = 0; j < picks; ++j) {
            const size_t e = (size_t) h_ids_p_[j];
            mat[(size_t) j] = B.slot_of[e] < 0 && stage_of[e] >= 0 && (size_t) off[g0 + (size_t) stage_of[e]] == e
                                  ? stage_of[e] : -1;
        }
        group(stage_, (int) (g1 - g0));
        for (size_t i = g0; i < g1; ++i) stage_of[(size_t) off[i]] = -3;   // done: in no later group
        staged_ += (int64_t) (g1 - g0);
    }
}

// The picks of experts in the file, on the CPU, from the copies moe() made of the picks, their weights and the
// experts' input (ev_cpu_), while the card computes its own; their sum to the card and onto `sum`.
void NemotronH::cpu_part(Block& B, int il, const float*, int, int m, float* sum) {
    const int k = B.n_used, picks = m * k;
    ck(cudaEventSynchronize((cudaEvent_t) ev_cpu_), "the CPU's experts");
    std::vector<nemotronh::CpuPick> mine;
    mine.reserve((size_t) picks);
    for (int j = 0; j < picks; ++j) {
        const size_t e = (size_t) h_ids_p_[j];
        if (!use_.empty()) ++use_[(size_t) il * n_expert_ + e];
        if (B.slot_of[e] >= 0) continue;
        mine.push_back({B.up_file + e * B.up_bytes, B.down_file + e * B.down_bytes, h_wts_p_[j], j / k});
    }
    std::fill(h_out_p_, h_out_p_ + (size_t) m * latent_, 0.f);
    nemotronh::cpu_experts(workers_.get(), mine.data(), (int) mine.size(), (int) B.exp_type, latent_, B.n_ff, h_lat_p_, m,
                           h_out_p_, cpu_scratch_);
    cpu_picks_ += (int64_t) mine.size();
    ck(cudaMemcpyAsync(cpu_out_, h_out_p_, (size_t) m * latent_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "the CPU's experts");
    axpy(cpu_out_, 1.f, sum, m * latent_, true, st_);
}

// The mixture (build_ffn_layer()): the router on the normed input, routed on the card; the shared expert on the whole
// width (into fo_), first, so that it runs while the host waits for the CPU's experts; the routed experts in the
// latent, a call's tokens moe_rows_ at a time; their weighted sum back up (into ao_).
void NemotronH::moe(Block& B, int il, int n) {
    lin(B.router, xn_, rl_, n, xq_);
    const float* lat = xn_;
    if (B.lat_down.p) {
        plin(B.lat_down, xn_, lat_, n, xq_);
        lat = lat_;
    }
    plin(B.sh_up, xn_, h_, n, xq_);
    nemotronh::relu_sq(h_, (size_t) n * n_ff_shexp_, st_);
    plin(B.sh_down, h_, fo_, n);
    dbg("ffn_shexp", il, fo_, n_embd_);
    const bool batch = n >= kStageRows && !recording_ && mmq_own_ && mq_a_ &&
                       Mmq::fits((int) B.exp_type, B.n_ff, latent_) && Mmq::fits((int) B.exp_type, latent_, B.n_ff) &&
                       (B.all_on_card() || stage_);
    if (!batch) kernels::native_quantize_q8_1(lat, latq_, latent_ * n, 1, st_);
    float* out = B.lat_up.p ? mo_ : ao_;   // without a latent the experts' sum is the layer's output itself
    for (int t0 = 0; t0 < n; t0 += moe_rows_) {
        const int m = std::min(moe_rows_, n - t0), picks = m * B.n_used;
        route_rows(rl_ + (size_t) t0 * B.n_exp, B.n_exp, B.n_used, m, 1, 1.f, fp(B.probs_b), nullptr, w_norm_, w_scale_,
                   pick_ids_, wts_, st_);
        const bool cpu = !batch && !B.all_on_card();
        if (cpu) {   // what the CPU's share reads, copied out before the card's products are launched
            ck(cudaMemcpyAsync(h_ids_p_, pick_ids_, (size_t) picks * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "picks");
            ck(cudaMemcpyAsync(h_wts_p_, wts_, (size_t) picks * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "picks");
            ck(cudaMemcpyAsync(h_lat_p_, lat + (size_t) t0 * latent_, (size_t) m * latent_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "picks");
            ck(cudaEventRecord((cudaEvent_t) ev_cpu_, cs(st_)), "picks");
        }
        if (batch) moe_mmq(B, il, lat, t0, m);
        else moe_mmvq(B, il, lat, t0, m);
        float* sum = out == mo_ ? mo_ : out + (size_t) t0 * latent_;
        ck(cudaMemsetAsync(sum, 0, (size_t) m * latent_ * sizeof(float), cs(st_)), "experts");
        moe_sum(ed_, wts_, sum, latent_, B.n_used, m, st_);
        if (cpu) cpu_part(B, il, lat, t0, m, sum);
        if (out == mo_) plin(B.lat_up, mo_, ao_ + (size_t) t0 * n_embd_, m);
    }
    dbg("ffn_moe", il, ao_, n_embd_);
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
