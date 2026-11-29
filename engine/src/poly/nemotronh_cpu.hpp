// src/poly/nemotronh_cpu.hpp - Nemotron-H's routed experts on the CPU, from their GGUF bytes: the experts that are not
// in VRAM (nemotronh.cpp).  An expert is up -> squared ReLU -> down on the latent, with no gate, so the engine's
// cpu_experts() (gate and up, SwiGLU) does not take it.  The dot products and the activation quantizers are Strata's
// quant layer's (strata/quant), as cpu_experts() uses: ggml-cpu's arithmetic for the same rows.  No CUDA here, so a
// test builds it on any PC (nemotronh_cpu_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly {
class Workers;
}

namespace strata::poly::nemotronh {

/// One routed expert of one token: its two matrices in the GGUF, its router weight, and the token's row in x and out.
struct CpuPick {
    const uint8_t* up;     ///< n_ff rows of `latent` values
    const uint8_t* down;   ///< `latent` rows of n_ff values
    float weight;
    int row;
};

/// Whether the quant layer has a dot product for experts of `type` with these widths; err says why not.
bool cpu_types_ok(int type, int latent, int n_ff, std::string& err);

/// What cpu_experts() keeps between calls, so that a call allocates nothing once it has run at a size.
struct CpuScratch {
    std::vector<uint8_t> xq, hq;
    std::vector<float> hid, y;
};

/// out[row] += weight * down(relu(up(x[row]))^2) for every pick, `latent` values a row of x and out.  `rows` rows of x
/// are quantized for the products (the picks' rows are among them).  The products of a pick are the same whatever
/// else the call has.  With `workers` null the calling thread does it all.
void cpu_experts(Workers* workers, const CpuPick* picks, int n, int type, int latent, int n_ff, const float* x,
                 int rows, float* out, CpuScratch& s);

}  // namespace strata::poly::nemotronh
