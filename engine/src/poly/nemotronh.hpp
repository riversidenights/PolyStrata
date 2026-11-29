// src/poly/nemotronh.hpp - NVIDIA's Nemotron-H hybrid with routed experts (llama.cpp architecture
// "nemotron_h_moe"): Nemotron 3.5 Bolt 74B-A9B, the "Puzzle" form whose MoE layers each have their own experts.
//
// One residual stream, and each layer is one of three kinds, its input RMS-normed (attn_norm) and its output added
// back to the stream:
//   - a Mamba-2 mixer: one projection gives z, x|B|C and the time steps; x|B|C goes through a causal convolution of
//     four taps with a bias and a SiLU, then the selective scan (a state of 128 values a row of every head, one
//     decay a head, B and C shared by the heads of a group), then y * silu(z) is RMS-normed in groups and
//     projected back.  Bolt keeps both projections in NVFP4 with a global scale.
//   - attention: GQA without a rotary embedding or any norm on the heads (no position at all).
//   - a mixture of experts: the router reads the normed input (F32, a sigmoid, a selection bias, the picked
//     weights made to sum to one and scaled), and the routed experts work in a latent of moe_latent_size values a
//     token: the input goes down to it, each expert is up -> squared ReLU -> down there (no gate), and their
//     weighted sum comes back up.  Beside them a shared expert, up -> squared ReLU -> down on the whole width.
//     Each MoE layer has its own number of experts and their own width.
//
// The engine's shared expert pipeline (the expert cache, staging, CPU experts, MMQ) is written for one count and
// one width of gated experts on the model's width, which these layers are not.  So the layers are all dense to it, and
// this class keeps its routed experts itself (own_experts()): as many as VRAM has room for go to the card, the most
// used first by the expert profile, each layer's into slots of its own; the others stay in the mapped file.  A few
// tokens' experts are computed on the card where it has them and on the CPU where it does not (nemotronh_cpu.cpp), the
// two at once.  A prompt batch takes its experts through llama.cpp's MMQ kernels, the card's from their slots and the
// others copied through a staging buffer a group at a time.  No expert moves between the card and the RAM after load.
#pragma once

#include "engine.hpp"
#include "mmq.hpp"
#include "nemotronh_cpu.hpp"

#include <memory>
#include <vector>

namespace strata::poly {

class NemotronH final : public Engine {
public:
    /// Pictures: strata-vision's rows (its nemotron_omni tower) stand where the server put <image> between <img> and </img>.
    /// The rows are read as a token's would be (no position: no layer turns anything by it).
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;

private:
    enum class Kind { kMamba, kAttn, kMoe };

    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        Kind kind = Kind::kMamba;
        // Mamba-2
        Dev ssm_in, ssm_out, conv_w, conv_b, dt_b, ssm_a, ssm_d, ssm_norm;
        float* conv_state = nullptr;   ///< in state_: 3 past inputs a channel of x|B|C
        float* ssm_state = nullptr;    ///< in state_: n_ssm_head * head_dim * d_state
        // attention
        Dev wq, wk, wv, wo;
        uint16_t* keys = nullptr;   ///< max_context * n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
        // mixture of experts
        int n_exp = 0, n_used = 0, n_ff = 0;   ///< this layer's experts, the ones a token takes, their width
        Dev router, probs_b, lat_down, lat_up, sh_up, sh_down;
        std::vector<float> h_probs_b;    ///< the selection bias, for route() on the host
        uint32_t exp_type = 0;           ///< the routed experts' type (the up and down matrices have one)
        const uint8_t* up_file = nullptr;     ///< every expert's up matrix, back to back, in the mapped file
        const uint8_t* down_file = nullptr;
        size_t up_bytes = 0, down_bytes = 0;  ///< one expert's up and down matrices
        size_t slot_stride = 0, down_at = 0;  ///< a slot: up at 0, down at down_at; slots slot_stride apart
        uint8_t* arena = nullptr;        ///< the experts on the card, a slot each
        int n_slots = 0;
        std::vector<int32_t> slot_of;    ///< expert -> its slot, or -1 where it stays in the file
        std::vector<int32_t> expert_of;  ///< slot -> its expert
        const void** up_tab = nullptr;   ///< on the card: expert e's up matrix (native_mmvq_ids()'s table): its slot's,
        const void** down_tab = nullptr; ///< or zero_ (all zeros: a product of 0) for one in the file
        bool all_on_card() const { return n_slots == n_exp; }
    };

    void mamba(Block& B, int il, int n);
    void attn(Block& B, int64_t pos, int n);
    void own_experts() override;
    void moe(Block& B, int il, int n);
    void moe_mmq(Block& B, int il, const float* lat, int t0, int m);
    void moe_mmvq(Block& B, int il, const float* lat, int t0, int m);
    void cpu_part(Block& B, int il, const float* lat, int t0, int m, float* sum);
    /// lin() with a prompt batch's products through this class's MMQ where the card has a tile for the matrix
    void plin(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr);

    std::vector<Block> blocks_;   ///< one a layer of layers_
    // Mamba-2
    int d_conv_ = 0, d_inner_ = 0, d_state_ = 0, n_ssm_head_ = 0, n_group_ = 0, ssm_head_dim_ = 0;
    int conv_ch_ = 0, d_in_proj_ = 0;
    // attention
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    // experts
    int latent_ = 0;           ///< moe_latent_size: the routed experts' width of a token
    bool w_norm_ = true;       ///< the picked experts' weights are made to sum to one
    float w_scale_ = 0;        ///< and then scaled by this, when it is not 0
    int most_ff_ = 0, most_used_ = 0;
    int n_mamba_ = 0, n_attn_ = 0;
    int chunk_ = 1;            ///< tokens the attention takes at a time
    int moe_rows_ = 1;         ///< tokens the routed experts take at a time (their scratch)

    // the routed experts' VRAM beside the slots, and what a prompt batch's products need
    uint8_t* zero_ = nullptr;     ///< zeros, as large as the largest expert matrix: the table's place for one off the card
    uint8_t* stage_ = nullptr;    ///< experts in the file, copied in for a prompt batch's products a group at a time
    size_t stage_bytes_ = 0;
    std::unique_ptr<Mmq> mmq_own_;
    int32_t* iota_ids_ = nullptr; ///< 0, 1, 2, ... on the card: a product's rows in their own order
    int32_t* d_tab_ = nullptr;    ///< a group's bounds, rows' tokens and rows' places, on the card
    int32_t* h_tab_ = nullptr;    ///< and pinned, where they are written
    size_t tab_ints_ = 0;
    int picks_most_ = 0;          ///< rows (a token's pick each) the routed experts' scratch holds
    int32_t* h_ids_p_ = nullptr;  ///< pinned: a call's picks, their weights and the experts' input, for the CPU
    float *h_wts_p_ = nullptr, *h_lat_p_ = nullptr, *h_out_p_ = nullptr;
    float* cpu_out_ = nullptr;    ///< the CPU's experts' sum, on the card
    void* ev_cpu_ = nullptr;      ///< marks the copies the CPU reads
    nemotronh::CpuScratch cpu_scratch_;
    int64_t cpu_picks_ = 0, staged_ = 0;   ///< experts the CPU computed, and experts staged, since load

    // device scratch
    float *zx_ = nullptr, *xbc_ = nullptr, *y_ = nullptr, *yn_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *score_ = nullptr, *awork_ = nullptr;
    size_t score_n_ = 0;
    float *lat_ = nullptr, *eu_ = nullptr, *ed_ = nullptr, *mo_ = nullptr, *wts_ = nullptr;
    int32_t* pick_ids_ = nullptr;
    void *latq_ = nullptr, *euq_ = nullptr;
    void *mq_a_ = nullptr, *mq_b_ = nullptr;   ///< a prompt batch's quantized rows (Mmq::quantize())
    float *work_f_ = nullptr, *work_h_ = nullptr;   ///< the MMQ products' work memory (Mmq::give())
};

}  // namespace strata::poly
