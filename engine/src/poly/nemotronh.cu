// src/poly/nemotronh.cu - see nemotronh_kernels.hpp.  The reference for every formula is llama.cpp's
// build_mamba2_layer() (src/models/mamba-base.cpp) and ggml's ssm_conv and ssm_scan ops (ggml-cpu/ops.cpp).
#include "nemotronh_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly::nemotronh {
namespace {

constexpr int WARP = 32;
// From this many tokens the convolution takes them all at once, a thread a channel of a token; under it a thread
// walks a channel's tokens (and that walk is the one that leaves snapshots)
constexpr int kConvRows = 16;
// the scan: a head's row of state is split between this many lanes of a warp, kStateSize / kLanes values each
constexpr int kLanes = 4;
constexpr int kPer = kStateSize / kLanes;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline unsigned blocks(size_t n, unsigned per) { return (unsigned) ((n + per - 1) / per); }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// ggml_compute_softplus_f32: the time step's softplus, linear past 20
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return snap && row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride
                                                   : nullptr;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

// A thread is a channel and walks the tokens, the state in registers.
__global__ void conv4_bias_silu_kernel(const float* __restrict__ x, int x_stride, float* __restrict__ state,
                                       const float* __restrict__ w, const float* __restrict__ b,
                                       float* __restrict__ out, int channels, int rows, float* __restrict__ snap,
                                       size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* wc = w + 4 * size_t(c);
    const float bias = b ? b[c] : 0.0f;
    float* st = state + size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int row = 0; row < rows; ++row) {
        const float v = x[size_t(row) * x_stride + c];
        const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3] + bias;
        s0 = s1;
        s1 = s2;
        s2 = v;
        out[size_t(row) * channels + c] = silu(y);
        if (float* m = snap_of(snap, stride, snaps, row)) {
            m += size_t(c) * 3;
            m[0] = s0;
            m[1] = s1;
            m[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// A thread a channel of a token: the inputs before the call's first token from the state.  The same sum in the
// same order as the walk.
__global__ void conv4_bias_silu_rows_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ state,
                                            const float* __restrict__ w, const float* __restrict__ b,
                                            float* __restrict__ out, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int row = blockIdx.y;
    const float* wc = w + 4 * size_t(c);
    const float* st = state + size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[size_t(r) * x_stride + c] : st[3 + r]; };
    const float y = in(row - 3) * wc[0] + in(row - 2) * wc[1] + in(row - 1) * wc[2] + in(row) * wc[3] +
                    (b ? b[c] : 0.0f);
    out[size_t(row) * channels + c] = silu(y);
}

// The state after the call: its last three inputs, the state's own where the call has fewer.
__global__ void conv4_state_kernel(const float* __restrict__ x, int x_stride, float* __restrict__ state, int channels,
                                   int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[size_t(r) * x_stride + c] : st[3 + r]; };
    const float a = in(rows - 3), bb = in(rows - 2), d = in(rows - 1);
    st[0] = a;
    st[1] = bb;
    st[2] = d;
}

// A block a head, kLanes threads a row of the head's state (head_dim * kLanes threads), each with kPer of the row's
// values in registers for the whole call.  A token's B and C of the head's group, and its time step, go through
// shared memory.
__global__ void ssm_scan_kernel(const float* __restrict__ xbc, int conv_ch, const float* __restrict__ dt, int dt_stride,
                                const float* __restrict__ dt_b, const float* __restrict__ a,
                                const float* __restrict__ d, float* __restrict__ state, float* __restrict__ y,
                                int n_head, int head_dim, int n_group, int rows, float* __restrict__ snap,
                                size_t stride, unsigned snaps) {
    __shared__ float sB[kStateSize], sC[kStateSize];
    __shared__ float sStep[2];   // dt' and exp(dt' * a)
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int i = t / kLanes, part = t % kLanes;
    const int d_inner = n_head * head_dim;
    const int g = h / (n_head / n_group);
    const size_t head_at = size_t(h) * head_dim * kStateSize;
    float* row_state = state + head_at + size_t(i) * kStateSize + part * kPer;
    float s[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) s[k] = row_state[k];
    const float dh = d[h], ah = a[h], bh = dt_b[h];
    for (int r = 0; r < rows; ++r) {
        const float* in = xbc + size_t(r) * conv_ch;
        __syncthreads();   // the token before is done with sB, sC and sStep
        for (int k = t; k < kStateSize; k += blockDim.x) {
            sB[k] = in[d_inner + g * kStateSize + k];
            sC[k] = in[d_inner + n_group * kStateSize + g * kStateSize + k];
        }
        if (t == 0) {
            const float step = softplus(dt[size_t(r) * dt_stride + h] + bh);
            sStep[0] = step;
            sStep[1] = expf(step * ah);
        }
        __syncthreads();
        const float xi = in[h * head_dim + i];
        const float x_dt = xi * sStep[0], decay = sStep[1];
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            s[k] = s[k] * decay + sB[part * kPer + k] * x_dt;
            acc += s[k] * sC[part * kPer + k];
        }
#pragma unroll
        for (int o = kLanes / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o, kLanes);
        if (part == 0) y[size_t(r) * d_inner + h * head_dim + i] = acc + dh * xi;
        if (float* m = snap_of(snap, stride, snaps, r)) {
            m += head_at + size_t(i) * kStateSize + part * kPer;
#pragma unroll
            for (int k = 0; k < kPer; ++k) m[k] = s[k];
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) row_state[k] = s[k];
}

// A block a group of a token: the group's gated values, their mean square, and the normed values.
__global__ void gated_group_norm_kernel(const float* __restrict__ y, const float* __restrict__ z, int z_stride,
                                        const float* __restrict__ w, float* __restrict__ out, int width, int group,
                                        float eps) {
    __shared__ float part[32];
    const int gi = blockIdx.x, row = blockIdx.y;
    const size_t at = size_t(row) * width + size_t(gi) * group;
    const float* yr = y + at;
    const float* zr = z + size_t(row) * z_stride + size_t(gi) * group;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < group; j += blockDim.x) {
        const float v = yr[j] * silu(zr[j]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, warps = blockDim.x / WARP;
    if (lane == 0) part[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = lane < warps ? part[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) part[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(part[0] / (float) group + eps);
    const float* wg = w + size_t(gi) * group;
    for (int j = threadIdx.x; j < group; j += blockDim.x) out[at + j] = yr[j] * silu(zr[j]) * scale * wg[j];
}

__global__ void relu_sq_kernel(float* __restrict__ x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(x[i], 0.0f);
    x[i] = v * v;
}

}  // namespace

void conv4_bias_silu(const float* x, int x_stride, float* state, const float* w, const float* b, float* out,
                     int channels, int rows, void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (rows > 65535) throw std::invalid_argument("conv4_bias_silu: more than 65535 tokens in a call");
    if (rows >= kConvRows && (!snap || !snaps)) {
        // every token reads the state as it was before the call; it is written once, after them
        conv4_bias_silu_rows_kernel<<<dim3(blocks((size_t) channels, 256), rows), 256, 0, cs(stream)>>>(
            x, x_stride, state, w, b, out, channels);
        conv4_state_kernel<<<blocks((size_t) channels, 256), 256, 0, cs(stream)>>>(x, x_stride, state, channels, rows);
        check("conv4_bias_silu");
        return;
    }
    conv4_bias_silu_kernel<<<blocks((size_t) channels, 256), 256, 0, cs(stream)>>>(x, x_stride, state, w, b, out,
                                                                                   channels, rows, snap, stride,
                                                                                   snaps);
    check("conv4_bias_silu");
}

void ssm_scan(const float* xbc, int conv_ch, const float* dt, int dt_stride, const float* dt_b, const float* a,
              const float* d, float* state, float* y, int n_head, int head_dim, int n_group, int rows, void* stream,
              float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (head_dim < 1 || head_dim * kLanes > 1024 || n_group < 1 || n_head % n_group != 0)
        throw std::invalid_argument("ssm_scan: a head of 1 to 256 rows, and heads a whole number of groups");
    ssm_scan_kernel<<<n_head, head_dim * kLanes, 0, cs(stream)>>>(xbc, conv_ch, dt, dt_stride, dt_b, a, d, state, y,
                                                                  n_head, head_dim, n_group, rows, snap, stride,
                                                                  snaps);
    check("ssm_scan");
}

void gated_group_norm(const float* y, const float* z, int z_stride, const float* w, float* out, int width, int group,
                      int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (group < 32 || group % 32 != 0 || group > 8192 || width % group != 0)
        throw std::invalid_argument("gated_group_norm: groups of a multiple of 32 values that divide the width");
    for (int r = 0; r < rows; r += 65535) {
        const int m = std::min(65535, rows - r);
        gated_group_norm_kernel<<<dim3(width / group, m), 256, 0, cs(stream)>>>(
            y + size_t(r) * width, z + size_t(r) * z_stride, z_stride, w, out + size_t(r) * width, width, group, eps);
    }
    check("gated_group_norm");
}

void relu_sq(float* x, size_t n, void* stream) {
    if (n == 0) return;
    relu_sq_kernel<<<blocks(n, 256), 256, 0, cs(stream)>>>(x, n);
    check("relu_sq");
}

}  // namespace strata::poly::nemotronh
