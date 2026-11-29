// src/poly/nemotronh_cpu.cpp - see nemotronh_cpu.hpp.
#include "nemotronh_cpu.hpp"

#include "cpu_experts.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace strata::poly::nemotronh {
namespace {

namespace Q = strata::quant;

constexpr int kRowsTask = 64;   // weight rows a task takes: a few tasks a thread for a 1,024-row down product

struct Rows {
    Q::DotFn dot = nullptr;
    Q::ActQuantFn act = nullptr;
    int act_type = 0;
};

Rows rows_of(int type) {
    Rows r;
    const Q::TypeInfo* t = Q::type_info(type);
    if (!t || !t->has_dot) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (!dot || !act) return r;
    r.dot = dot->fn;
    r.act = act->fn;
    r.act_type = (int) t->act;
    return r;
}

void each(Workers* w, int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (w) w->run(n, fn);
    else
        for (int i = 0; i < n; ++i) fn(i);
}

}  // namespace

bool cpu_types_ok(int type, int latent, int n_ff, std::string& err) {
    const Rows r = rows_of(type);
    const Q::TypeInfo* t = Q::type_info(type);
    if (!r.dot || !t) {
        err = "the CPU has no dot product for the experts' type " + std::to_string(type);
        return false;
    }
    const Q::TypeInfo* a = Q::type_info(r.act_type);
    if (latent % t->blck || n_ff % t->blck || !a || latent % a->blck || n_ff % a->blck) {
        err = "the experts' widths are not whole blocks of their type";
        return false;
    }
    return true;
}

void cpu_experts(Workers* workers, const CpuPick* picks, int n, int type, int latent, int n_ff, const float* x,
                 int rows, float* out, CpuScratch& s) {
    if (n <= 0) return;
    const Rows r = rows_of(type);
    if (!r.dot) throw std::runtime_error("nemotron_h_moe: no CPU dot product for the experts' type");
    const size_t up_row = Q::row_bytes(type, latent), down_row = Q::row_bytes(type, n_ff);
    const size_t x_row = Q::row_bytes(r.act_type, latent), h_row = Q::row_bytes(r.act_type, n_ff);
    s.xq.resize((size_t) rows * x_row);
    s.hid.resize((size_t) n * n_ff);
    s.hq.resize((size_t) n * h_row);
    s.y.resize((size_t) n * latent);
    each(workers, rows, [&](int t) { r.act(x + (size_t) t * latent, s.xq.data() + (size_t) t * x_row, latent); });
    // up and its squared ReLU, kRowsTask rows a task
    const int up_tasks = (n_ff + kRowsTask - 1) / kRowsTask;
    each(workers, n * up_tasks, [&](int t) {
        const int p = t / up_tasks, q0 = (t % up_tasks) * kRowsTask, q1 = std::min(n_ff, q0 + kRowsTask);
        const CpuPick& k = picks[p];
        const uint8_t* a = s.xq.data() + (size_t) k.row * x_row;
        float* h = s.hid.data() + (size_t) p * n_ff;
        for (int q = q0; q < q1; ++q) {
            float v = 0.f;
            r.dot(latent, &v, k.up + (size_t) q * up_row, a);
            v = std::max(v, 0.f);
            h[q] = v * v;
        }
    });
    each(workers, n, [&](int p) {
        r.act(s.hid.data() + (size_t) p * n_ff, s.hq.data() + (size_t) p * h_row, n_ff);
    });
    const int down_tasks = (latent + kRowsTask - 1) / kRowsTask;
    each(workers, n * down_tasks, [&](int t) {
        const int p = t / down_tasks, q0 = (t % down_tasks) * kRowsTask, q1 = std::min(latent, q0 + kRowsTask);
        const uint8_t* a = s.hq.data() + (size_t) p * h_row;
        float* y = s.y.data() + (size_t) p * latent;
        for (int q = q0; q < q1; ++q) r.dot(n_ff, y + q, picks[p].down + (size_t) q * down_row, a);
    });
    // the weighted sums, a pick at a time in the order they came: the same order whatever the threads did
    for (int p = 0; p < n; ++p) {
        float* o = out + (size_t) picks[p].row * latent;
        const float* y = s.y.data() + (size_t) p * latent;
        for (int i = 0; i < latent; ++i) o[i] += picks[p].weight * y[i];
    }
}

}  // namespace strata::poly::nemotronh
