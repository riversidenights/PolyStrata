// src/poly/nemotronh_kernels.hpp - the kernels of NVIDIA's Nemotron-H hybrid models (llama.cpp architecture
// "nemotron_h_moe": Nemotron 3.5 Bolt 74B-A9B) that the shared kernels (strata/poly/kernels.hpp) do not have: the
// Mamba-2 mixer's convolution with its bias, its selective scan, its gated group norm, and the squared ReLU of the
// experts.  CUDA and HIP; the reference for every formula is llama.cpp's build_mamba2_layer() (src/models/
// mamba-base.cpp) and ggml's ssm_conv and ssm_scan ops.  Every call enqueues on `stream`; pointers are the card's.
#pragma once

#include <cstddef>

namespace strata::poly::nemotronh {

/// The state's size a head's row of the scan holds: what nemo_ssm_scan() is written for, checked at load.
constexpr int kStateSize = 128;

/// A causal convolution of four taps over each of `channels` channels, plus its bias, and its SiLU: ggml's
/// ssm_conv, then the bias, then silu.  x: a token's `channels` inputs at x + row * x_stride.  out: `channels`
/// values a token, back to back.  state: the 3 past inputs of a channel, oldest first, advanced by `rows` tokens.
/// w: (4, channels), the oldest input's tap first.  b: `channels`.  With snap, the state as it is after the tokens
/// whose bit is set in `snaps` is also written there, the k-th such token's `stride` floats after the (k-1)-th's
/// (the engine's window snapshots).
void conv4_bias_silu(const float* x, int x_stride, float* state, const float* w, const float* b, float* out,
                     int channels, int rows, void* stream, float* snap = nullptr, size_t stride = 0,
                     unsigned snaps = 0);

/// The Mamba-2 selective scan of `rows` tokens, one after the other: ggml's ssm_scan with one decay a head.
/// xbc: a token's convolution output, `conv_ch` values: x (n_head * head_dim), then B (n_group * kStateSize), then C
/// (the same).  dt: a token's n_head raw time steps at dt + row * dt_stride.  For head h, group g = h / (n_head /
/// n_group), dt' = softplus(dt + dt_b[h]):
///   s[h][i][k] = s[h][i][k] * exp(dt' * a[h]) + B[g][k] * x[h][i] * dt'
///   y[h][i]    = sum_k s[h][i][k] * C[g][k] + d[h] * x[h][i]
/// state: n_head * head_dim * kStateSize, updated.  y: n_head * head_dim a token.  snap, stride, snaps: as
/// conv4_bias_silu()'s.  head_dim at most 256.
void ssm_scan(const float* xbc, int conv_ch, const float* dt, int dt_stride, const float* dt_b, const float* a,
              const float* d, float* state, float* y, int n_head, int head_dim, int n_group, int rows,
              void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// out = rms_norm_groups(y * silu(z)) * w for `rows` tokens of `width` values in groups of `group` (ggml's
/// swiglu_split(z, y), then build_norm(LLM_NORM_RMS) on the reshaped groups).  z: a token's at z + row * z_stride.
/// w: `width` values.  group a multiple of 32, at most 8192.
void gated_group_norm(const float* y, const float* z, int z_stride, const float* w, float* out, int width, int group,
                      int rows, float eps, void* stream);

/// x = max(x, 0)^2, in place: ggml's LLM_FFN_RELU_SQR.
void relu_sq(float* x, size_t n, void* stream);

}  // namespace strata::poly::nemotronh
