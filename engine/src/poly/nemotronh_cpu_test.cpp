// src/poly/nemotronh_cpu_test.cpp - nemotronh::cpu_experts() against the same experts in floats.
//
//   poly_nemotronh_cpu_test                                   Q8_0 experts made here (CTest)
//   poly_nemotronh_cpu_test FILE UP DOWN TYPE LATENT N_FF     one expert's two matrices read from a GGUF at byte
//                                                             offsets UP and DOWN (Nemotron 3.5 Bolt's IQ2_XXS)
//
// The CPU products quantize their activations (Q8_K for the I-quants, Q8_0 for Q8_0), so they are within a few
// hundredths of the float products, not equal to them: each output is checked against the float sum, relative to
// the output's largest value.
#include "nemotronh_cpu.hpp"

#include "cpu_experts.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace Q = strata::quant;
using strata::poly::Workers;
using namespace strata::poly::nemotronh;

namespace {

// down(relu(up x)^2) in floats, from the matrices' own bytes
std::vector<float> reference(const uint8_t* up, const uint8_t* down, int type, int latent, int n_ff, const float* x) {
    const size_t up_row = Q::row_bytes(type, latent), down_row = Q::row_bytes(type, n_ff);
    std::vector<float> w(std::max(latent, n_ff)), h(n_ff), y(latent);
    for (int q = 0; q < n_ff; ++q) {
        Q::dequant_row((Q::Type) type, up + (size_t) q * up_row, w.data(), latent);
        double s = 0;
        for (int i = 0; i < latent; ++i) s += (double) w[i] * x[i];
        const double v = std::max(s, 0.0);
        h[q] = (float) (v * v);
    }
    for (int q = 0; q < latent; ++q) {
        Q::dequant_row((Q::Type) type, down + (size_t) q * down_row, w.data(), n_ff);
        double s = 0;
        for (int i = 0; i < n_ff; ++i) s += (double) w[i] * h[i];
        y[q] = (float) s;
    }
    return y;
}

int check(const std::vector<uint8_t>& up, const std::vector<uint8_t>& down, int type, int latent, int n_ff,
          float tol) {
    std::string err;
    if (!cpu_types_ok(type, latent, n_ff, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int rows = 3;
    std::vector<float> x((size_t) rows * latent);
    for (float& v : x) v = nd(rng);
    // two picks of the expert on rows 0 and 2, weights 0.75 and -0.5, one on row 2 again: row 1 is left alone
    const CpuPick picks[] = {{up.data(), down.data(), 0.75f, 0}, {up.data(), down.data(), -0.5f, 2},
                             {up.data(), down.data(), 0.25f, 2}};
    std::vector<float> out((size_t) rows * latent, 1.f);
    CpuScratch s;
    Workers w(4);
    cpu_experts(&w, picks, 3, type, latent, n_ff, x.data(), rows, out.data(), s);
    std::vector<float> one = out;   // the same call alone on the calling thread gives the same bits
    std::vector<float> again((size_t) rows * latent, 1.f);
    cpu_experts(nullptr, picks, 3, type, latent, n_ff, x.data(), rows, again.data(), s);
    int bad = 0;
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i] != again[i]) ++bad;
    if (bad) {
        std::printf("FAIL: %d values differ between the threads and one thread\n", bad);
        return 1;
    }
    const float want_w[rows] = {0.75f, 0.f, -0.25f};
    for (int r = 0; r < rows; ++r) {
        const std::vector<float> ref = reference(up.data(), down.data(), type, latent, n_ff, x.data() + (size_t) r * latent);
        double most = 0, worst = 0;
        for (int i = 0; i < latent; ++i) most = std::max(most, (double) std::fabs(ref[i] * want_w[r]));
        for (int i = 0; i < latent; ++i) {
            const double want = 1.0 + (double) want_w[r] * ref[i];
            worst = std::max(worst, std::fabs(out[(size_t) r * latent + i] - want));
        }
        const double rel = most > 0 ? worst / most : worst;
        std::printf("row %d: largest output %.4g, worst error %.4g (%.2f%% of it)\n", r, most, worst, 100 * rel);
        if (r == 1 ? worst != 0 : rel > tol) {
            std::printf("FAIL\n");
            return 1;
        }
    }
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 7) {
        FILE* f = std::fopen(argv[1], "rb");
        if (!f) return std::printf("cannot open %s\n", argv[1]), 2;
        const long long up_at = std::atoll(argv[2]), down_at = std::atoll(argv[3]);
        const int type = std::atoi(argv[4]), latent = std::atoi(argv[5]), n_ff = std::atoi(argv[6]);
        std::vector<uint8_t> up(Q::row_bytes(type, latent) * (size_t) n_ff), down(Q::row_bytes(type, n_ff) * (size_t) latent);
        bool ok = std::fseek(f, (long) up_at, SEEK_SET) == 0 && std::fread(up.data(), 1, up.size(), f) == up.size() &&
                  std::fseek(f, (long) down_at, SEEK_SET) == 0 && std::fread(down.data(), 1, down.size(), f) == down.size();
        std::fclose(f);
        if (!ok) return std::printf("cannot read the expert\n"), 2;
        return check(up, down, type, latent, n_ff, 0.08f);
    }
    // Q8_0 experts of random values, quantized here
    const int latent = 256, n_ff = 512, type = (int) Q::Type::Q8_0;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 0.05f);
    auto make = [&](int rows, int cols) {
        std::vector<float> f((size_t) rows * cols);
        for (float& v : f) v = nd(rng);
        std::vector<uint8_t> q(Q::row_bytes(type, cols) * (size_t) rows);
        Q::quantize_q8_0_ref(f.data(), q.data(), (int64_t) f.size());
        return q;
    };
    const std::vector<uint8_t> up = make(n_ff, latent), down = make(latent, n_ff);
    return check(up, down, type, latent, n_ff, 0.02f);
}
