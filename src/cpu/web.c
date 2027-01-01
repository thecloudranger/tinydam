// tinydam: the C side of the WebAssembly build (web/build.sh). It gives the symbols src/cpu/q8.c gives natively,
// always with the arithmetic of TinyASR's plain WebAssembly build (src/cpu/wnum.h) and the maths library TinyASR
// gets there (src/cpu/rlibm.h), so this build computes what native tinydam computes with TINYDAM_KERNEL=wasm.
// There is no GPU and no microphone here: the Metal symbols are stubs the web exports never reach.
//
// On other targets this file is empty.

#if defined(__wasm__)

#include <float.h>
#include <stddef.h>
#include <stdint.h>

#include "rlibm.h"
#include "spk.h"
#include "wnum.h"

static void need(int ok) {
    if (!ok) {
        __builtin_trap();
    }
}

#if defined(DAM_WEB_MT)
// the threaded build: the page's helper threads run C tasks (never Blood code) through env.parallel_for
__attribute__((import_module("env"), import_name("parallel_for"))) void dam_web_host_parallel_for(int32_t n, int32_t task,
                                                                                                  int32_t ctx);
static int32_t web_threads = 1;

__attribute__((export_name("tinydam_set_threads"))) void tinydam_set_threads(int32_t n) {
    web_threads = n < 1 ? 1 : n;
}

// what a helper (or this thread) runs: part i of the step whose task function and context the step names
__attribute__((export_name("tinydam_web_task"))) void tinydam_web_task(int32_t task, int32_t ctx, int32_t i) {
    ((void (*)(void *, int32_t))(uintptr_t)task)((void *)(uintptr_t)ctx, i);
}

// n parts of a step: on the helpers too when the step is big enough (work: its multiply-adds or values)
static int par(uint64_t work, uint64_t min_work) {
    return web_threads > 1 && work >= min_work;
}
#define PARALLEL(n, fn, ctx) dam_web_host_parallel_for((int32_t)(n), (int32_t)(uintptr_t)(fn), (int32_t)(uintptr_t)(ctx))
#else
static int par(uint64_t work, uint64_t min_work) {
    (void)work, (void)min_work;
    return 0;
}
#define PARALLEL(n, fn, ctx) \
    for (int32_t i_ = 0; i_ < (int32_t)(n); i_++) (fn)((ctx), i_)
#endif
// parts for an element-wise step: about 4 per thread
static int32_t parts(void) {
#if defined(DAM_WEB_MT)
    return 4 * web_threads;
#else
    return 1;
#endif
}

int32_t dam_q8_caps(void) {
    return 0;
}

// the page's clock (seconds), as TinyASR's build imports it
__attribute__((import_module("env"), import_name("now"))) double dam_web_host_now(void);

double dam_q8_now(void) {
    return dam_web_host_now();
}

int32_t dam_q8_path(void) {
    return 2;
}

void dam_q8_force(int32_t p) {
    (void)p;
}

// byte of weight (output o of a panel, k index kk) and whether it is the high nibble (int4), as in q8.c
static size_t place(int int4, uint64_t o, uint64_t kk, int *hi) {
    if (int4) {
        *hi = (int)((kk / 4) % 2);
        return (size_t)((kk / 8) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4);
    }
    *hi = 0;
    return (size_t)((kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4);
}

void dam_q8_pack(const int8_t *codes, size_t nc, uint64_t n, uint64_t k, int32_t int4, uint8_t *w, size_t nw) {
    uint64_t pb = int4 ? k * 4 : k * 8;
    need(nc >= n * k && nw >= ((n + 7) / 8) * pb && (k % 16) == 0);
    for (uint64_t j = 0; j < n; j++) {
        uint8_t *panel = w + (j / 8) * pb;
        uint64_t o = j % 8;
        for (uint64_t kk = 0; kk < k; kk++) {
            int8_t v = codes[j * k + kk];
            int hi = 0;
            size_t b = place(int4, o, kk, &hi);
            if (int4) {
                uint8_t nib = (uint8_t)v & 15;
                panel[b] |= hi ? (uint8_t)(nib << 4) : nib;
            } else {
                panel[b] = (uint8_t)v;
            }
        }
    }
}



// 16-bit activations are an ARM path of TinyASR only (QuantF layers stay in f32 on wasm)
void dam_q8_quant16(const float *a, size_t na, uint64_t m, uint64_t k, uint64_t g, int8_t *q, size_t nq, float *s, size_t ns) {
    (void)a, (void)na, (void)m, (void)k, (void)g, (void)q, (void)nq, (void)s, (void)ns;
    __builtin_trap();
}

// ------------------------------------------------------------------------------------------- SIMD128 GEMM

#if !defined(__wasm_simd128__)
#error "the WebAssembly build needs SIMD128"
#endif
#include <wasm_simd128.h>

// R rows (R <= 4) x one panel of 8 outputs, as w_gemm_rows computes it: the integer sums of a group are exact in
// any order, so they are taken as 16-bit products (two added, then widened); the float steps are those of w_gemm_rows.
static inline __attribute__((always_inline)) void gemm_tile(const int R, int int4, const int8_t *a, const float *sa,
                                                             const uint8_t *w, const float *sw, uint64_t k, uint64_t ng,
                                                             uint64_t g, const float *bias, float *out, uint64_t stride) {
    v128_t f[4][2];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; r++) {
        f[r][0] = wasm_f32x4_splat(0.0f);
        f[r][1] = wasm_f32x4_splat(0.0f);
    }
    const v128_t hi4 = wasm_i8x16_splat((int8_t)0xf0);
    for (uint64_t c = 0; c < ng; c++) {
        v128_t acc[4][4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; r++) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) {
                acc[r][i] = wasm_i32x4_splat(0);
            }
        }
        for (uint64_t kk = c * g; kk < (c + 1) * g; kk += 8) {
            // weights of k .. k + 4 (wa0: outputs 0-3, wb0: 4-7) and k + 4 .. k + 8 (wa1, wb1)
            v128_t wa0, wb0, wa1, wb1;
            if (!int4) {
                const uint8_t *p = w + (kk / 4) * 32;
                wa0 = wasm_v128_load(p);
                wb0 = wasm_v128_load(p + 16);
                wa1 = wasm_v128_load(p + 32);
                wb1 = wasm_v128_load(p + 48);
            } else {
                v128_t ra = wasm_v128_load(w + (kk / 8) * 32), rb = wasm_v128_load(w + (kk / 8) * 32 + 16);
                wa0 = wasm_i8x16_shl(ra, 4);
                wb0 = wasm_i8x16_shl(rb, 4);
                wa1 = wasm_v128_and(ra, hi4);
                wb1 = wasm_v128_and(rb, hi4);
            }
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; r++) {
                // two products in 16 bits stay below 2^15 (|codes| <= 127, weights 16 x int4 >= -128)
                v128_t x0 = wasm_v128_load32_splat(a + r * k + kk), x1 = wasm_v128_load32_splat(a + r * k + kk + 4);
                v128_t p0 = wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(x0, wa0), wasm_i16x8_extmul_low_i8x16(x1, wa1));
                v128_t p1 = wasm_i16x8_add(wasm_i16x8_extmul_high_i8x16(x0, wa0), wasm_i16x8_extmul_high_i8x16(x1, wa1));
                v128_t p2 = wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(x0, wb0), wasm_i16x8_extmul_low_i8x16(x1, wb1));
                v128_t p3 = wasm_i16x8_add(wasm_i16x8_extmul_high_i8x16(x0, wb0), wasm_i16x8_extmul_high_i8x16(x1, wb1));
                acc[r][0] = wasm_i32x4_add(acc[r][0], wasm_i32x4_extadd_pairwise_i16x8(p0));
                acc[r][1] = wasm_i32x4_add(acc[r][1], wasm_i32x4_extadd_pairwise_i16x8(p1));
                acc[r][2] = wasm_i32x4_add(acc[r][2], wasm_i32x4_extadd_pairwise_i16x8(p2));
                acc[r][3] = wasm_i32x4_add(acc[r][3], wasm_i32x4_extadd_pairwise_i16x8(p3));
            }
        }
        v128_t s0 = wasm_v128_load(sw + c * 8), s1 = wasm_v128_load(sw + c * 8 + 4);
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; r++) {
            // lanes (o, o) pairs -> one sum per output
            v128_t d0 = wasm_i32x4_add(wasm_i32x4_shuffle(acc[r][0], acc[r][1], 0, 2, 4, 6),
                                       wasm_i32x4_shuffle(acc[r][0], acc[r][1], 1, 3, 5, 7));
            v128_t d1 = wasm_i32x4_add(wasm_i32x4_shuffle(acc[r][2], acc[r][3], 0, 2, 4, 6),
                                       wasm_i32x4_shuffle(acc[r][2], acc[r][3], 1, 3, 5, 7));
            v128_t vs = wasm_f32x4_splat(sa[r * ng + c]);
            f[r][0] = wasm_f32x4_add(f[r][0], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d0), wasm_f32x4_mul(vs, s0)));
            f[r][1] = wasm_f32x4_add(f[r][1], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d1), wasm_f32x4_mul(vs, s1)));
        }
    }
    v128_t b0 = wasm_v128_load(bias), b1 = wasm_v128_load(bias + 4);
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; r++) {
        wasm_v128_store(out + r * stride, wasm_f32x4_add(f[r][0], b0));
        wasm_v128_store(out + r * stride + 4, wasm_f32x4_add(f[r][1], b1));
    }
}

static void gemm_rows(int R, int int4, const int8_t *a, const float *sa, const uint8_t *w, const float *sw, uint64_t k,
                      uint64_t ng, uint64_t g, const float *bias, float *out, uint64_t stride) {
    while (R >= 4) {
        gemm_tile(4, int4, a, sa, w, sw, k, ng, g, bias, out, stride);
        a += 4 * k, sa += 4 * ng, out += 4 * stride, R -= 4;
    }
    if (R >= 2) {
        gemm_tile(2, int4, a, sa, w, sw, k, ng, g, bias, out, stride);
        a += 2 * k, sa += 2 * ng, out += 2 * stride, R -= 2;
    }
    if (R == 1) {
        gemm_tile(1, int4, a, sa, w, sw, k, ng, g, bias, out, stride);
    }
}

// ------------------------------------------------------------------------------------------- SIMD128 activations

// w_exp on 4 lanes, the same steps
static inline v128_t exp_v(v128_t v) {
    v128_t t = wasm_f32x4_pmax(wasm_f32x4_pmin(wasm_f32x4_mul(v, wasm_f32x4_splat(w_f32_of_bits(0x3fb8aa3b))), wasm_f32x4_splat(126.0f)),
                               wasm_f32x4_splat(-126.0f));
    v128_t i = wasm_f32x4_floor(t);
    v128_t fr = wasm_f32x4_sub(t, i);
    v128_t p = wasm_f32x4_splat(0.001333355f);
    p = wasm_f32x4_add(wasm_f32x4_mul(p, fr), wasm_f32x4_splat(0.009618129f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, fr), wasm_f32x4_splat(0.05550411f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, fr), wasm_f32x4_splat(0.2402265f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, fr), wasm_f32x4_splat(0.6931472f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, fr), wasm_f32x4_splat(1.0f));
    v128_t e = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(i), wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(e, p);
}

// the largest |x| of n values (a multiple of 8), NaN skipped: the same value as w_absmax (a maximum, in any order)
static float absmax_v(const float *x, uint64_t n) {
    v128_t m0 = wasm_f32x4_splat(0.0f), m1 = m0;
    for (uint64_t i = 0; i < n; i += 8) {
        m0 = wasm_f32x4_pmax(m0, wasm_f32x4_abs(wasm_v128_load(x + i)));
        m1 = wasm_f32x4_pmax(m1, wasm_f32x4_abs(wasm_v128_load(x + i + 4)));
    }
    float l[8];
    wasm_v128_store(l, m0);
    wasm_v128_store(l + 4, m1);
    float r = 0.0f;
    for (int i = 0; i < 8; i++) {
        r = w_pmax(r, l[i]);
    }
    return r;
}

// w_quant8 on 16 values at a time: x * inv + copysign(0.5), truncated (saturating), saturated to int8
static void quant8_v(const float *x, float inv, int8_t *out, uint64_t n) {
    const v128_t vi = wasm_f32x4_splat(inv), half = wasm_f32x4_splat(0.5f), sign = wasm_i32x4_splat((int32_t)0x80000000u);
    for (uint64_t i = 0; i < n; i += 16) {
        v128_t r[4];
        for (int j = 0; j < 4; j++) {
            v128_t v = wasm_f32x4_mul(wasm_v128_load(x + i + 4 * j), vi);
            r[j] = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(v, wasm_v128_or(half, wasm_v128_and(v, sign))));
        }
        v128_t lo = wasm_i16x8_narrow_i32x4(r[0], r[1]), hi = wasm_i16x8_narrow_i32x4(r[2], r[3]);
        wasm_v128_store(out + i, wasm_i8x16_narrow_i16x8(lo, hi));
    }
}

typedef struct {
    const float *a;
    uint64_t m, k, g, step;
    int8_t *q;
    float *s;
} quant_job;

static void quant_range(const float *a, uint64_t r0, uint64_t r1, uint64_t k, uint64_t g, int8_t *q, float *s) {
    uint64_t ng = k / g;
    for (uint64_t r = r0; r < r1; r++) {
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = a + r * k + c * g;
            float max = absmax_v(x, g);
            float inv = max > 0.0f ? 127.0f / max : 0.0f;
            quant8_v(x, inv, q + r * k + c * g, g);
            s[r * ng + c] = max / 127.0f;
        }
    }
}

static void quant_task(void *ctx, int32_t i) {
    const quant_job *j = ctx;
    uint64_t a = (uint64_t)i * j->step, b = a + j->step < j->m ? a + j->step : j->m;
    if (a < b) {
        quant_range(j->a, a, b, j->k, j->g, j->q, j->s);
    }
}

void dam_q8_quant(const float *a, size_t na, uint64_t m, uint64_t k, uint64_t g, int8_t *q, size_t nq, float *s, size_t ns) {
    need(g % 16 == 0 && k % g == 0 && na >= m * k && nq >= m * k && ns >= m * (k / g));
    if (m > 1 && par(m * k * 8, 1u << 19)) {
        // a row at a time
        uint64_t step = (m + (uint64_t)parts() - 1) / (uint64_t)parts();
        quant_job j = {a, m, k, g, step, q, s};
        PARALLEL((m + step - 1) / step, quant_task, &j);
        return;
    }
    quant_range(a, 0, m, k, g, q, s);
}

// the arguments of one product, for its parts (on this thread or on helper threads)
typedef struct {
    const int8_t *q;
    const float *sa;
    uint64_t rows;
    const uint8_t *w;
    const float *sw;
    uint64_t n, k, g, ng, pb;
    int32_t int4;
    const float *bias;
    float *out;
    uint64_t c0, stride;
    // the parts: row blocks of 32 x groups of panels
    uint64_t jp0, jp1, ngroups;
} gemm_job;

// rows [rb, re) x panels [ja, jb): every output value is computed whole here, so any split gives the same bits
static void gemm_part(const gemm_job *j, uint64_t rb, uint64_t re, uint64_t ja, uint64_t jb) {
    float part[8 * 8];
    for (uint64_t jp = ja; jp < jb; jp++) {
        uint64_t j0 = jp * 8;
        uint64_t cols = j->n - j0 < 8 ? j->n - j0 : 8;
        const uint8_t *wpn = j->w + jp * j->pb;
        const float *swp = j->sw + jp * j->ng * 8;
        uint64_t r = rb;
        while (r < re) {
            uint64_t left = re - r;
            int R = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
            float *dst = cols == 8 ? j->out + r * j->stride + j0 - j->c0 : part;
            uint64_t st = cols == 8 ? j->stride : 8;
            gemm_rows(R, j->int4, j->q + r * j->k, j->sa + r * j->ng, wpn, swp, j->k, j->ng, j->g, j->bias + j0, dst, st);
            if (cols < 8) {
                for (int i = 0; i < R; i++) {
                    __builtin_memcpy(j->out + (r + i) * j->stride + j0 - j->c0, part + i * 8, cols * sizeof(float));
                }
            }
            r += R;
        }
    }
}

// part i: row block i / ngroups, panel group i % ngroups
static void gemm_task(void *ctx, int32_t i) {
    const gemm_job *j = ctx;
    uint64_t rb = (uint64_t)i / j->ngroups * 32, gi = (uint64_t)i % j->ngroups;
    uint64_t re = rb + 32 < j->rows ? rb + 32 : j->rows;
    uint64_t np = j->jp1 - j->jp0;
    uint64_t ja = j->jp0 + np * gi / j->ngroups, jb = j->jp0 + np * (gi + 1) / j->ngroups;
    gemm_part(j, rb, re, ja, jb);
}


void dam_q8_gemm(const int8_t *q, size_t nq, const float *sa, size_t nsa, uint64_t rows, const uint8_t *w, size_t nw,
                 const float *sw, size_t nsw, uint64_t n, uint64_t k, uint64_t g, int32_t int4, uint64_t jp0,
                 uint64_t jp1, const float *bias, size_t nb, float *out, size_t nout, uint64_t c0, uint64_t stride) {
    uint64_t ng = k / g;
    uint64_t np = (n + 7) / 8;
    uint64_t pb = int4 ? k * 4 : k * 8;
    need(g % 16 == 0 && k % g == 0 && jp0 <= jp1 && jp1 <= np && nq >= rows * k && nsa >= rows * ng);
    need(nw >= np * pb && nsw >= np * ng * 8 && nb >= np * 8 && c0 <= jp0 * 8);
    if (rows == 0 || jp0 == jp1) {
        return;
    }
    need(nout >= (rows - 1) * stride + (jp1 * 8 < n ? jp1 * 8 : n) - c0);
    gemm_job j = {q, sa, rows, w, sw, n, k, g, ng, pb, int4, bias, out, c0, stride, jp0, jp1, 1};
    uint64_t nrb = (rows + 31) / 32;
#if defined(DAM_WEB_MT)
    uint64_t t = (uint64_t)web_threads;
    if (par(rows * (jp1 - jp0) * 8 * k, 1u << 19)) {
        // enough row blocks: one part each; else the panels too are split, about 4 parts per thread
        if (nrb < 4 * t) {
            uint64_t want = (4 * t + nrb - 1) / nrb;
            j.ngroups = want < jp1 - jp0 ? want : jp1 - jp0;
        }
        PARALLEL(nrb * j.ngroups, gemm_task, &j);
        return;
    }
#endif
    for (uint64_t i = 0; i < nrb; i++) {
        gemm_task(&j, (int32_t)i);
    }
}

void dam_q8_keys(const float *src, size_t nsrc, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint64_t g,
                 uint8_t *w, size_t nw, float *s, size_t ns) {
    uint64_t ng = dh / g;
    uint64_t np = (tk + 7) / 8;
    need(g % 16 == 0 && dh % g == 0 && g <= 64 && tk > 0 && nsrc >= (tk - 1) * stride + col0 + dh);
    need(nw >= np * dh * 8 && ns >= np * ng * 8);
    w_keys(src, stride, col0, tk, dh, g, w, s);
}

void dam_q8_values(const float *v, size_t nv, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint8_t *w,
                   size_t nw, float *s, size_t ns) {
    uint64_t kp = (tk + 63) / 64 * 64;
    uint64_t np = (dh + 7) / 8;
    need(tk > 0 && dh > 0 && nv >= (tk - 1) * stride + col0 + dh && nw >= np * kp * 8 && ns >= np * (kp / 64) * 8);
    w_values(v, stride, col0, tk, dh, w, s);
}

typedef struct {
    float *x;
    uint64_t from, n, step;
    float a, b, shift, c;
} swoosh_job;

static void swoosh_range(float *x, uint64_t lo, uint64_t hi, float a, float b, float shift, float c) {
    const v128_t va = wasm_f32x4_splat(a), vb = wasm_f32x4_splat(b), vsh = wasm_f32x4_splat(shift);
    const v128_t vnc = wasm_f32x4_splat(-c), z = wasm_f32x4_splat(0.0f), two = wasm_f32x4_splat(2.0f);
    const v128_t p2 = wasm_f32x4_splat(0.2f), third = wasm_f32x4_splat((float)(1.0 / 3.0)), one = wasm_f32x4_splat(1.0f);
    const v128_t m008 = wasm_f32x4_splat(-0.08f);
    for (uint64_t i = lo; i < hi; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        v128_t y = wasm_f32x4_sub(wasm_f32x4_mul(vb, v), vsh);
        v128_t ay = wasm_v128_bitselect(wasm_f32x4_neg(y), y, wasm_f32x4_lt(y, z));
        v128_t e = exp_v(wasm_f32x4_neg(ay));
        v128_t u = wasm_f32x4_div(e, wasm_f32x4_add(two, e));
        v128_t u2 = wasm_f32x4_mul(u, u);
        v128_t poly = wasm_f32x4_add(wasm_f32x4_mul(u2, wasm_f32x4_add(wasm_f32x4_mul(u2, p2), third)), one);
        v128_t ln1p = wasm_f32x4_mul(wasm_f32x4_mul(two, u), poly);
        v128_t sp = wasm_f32x4_add(wasm_f32x4_pmax(y, z), ln1p);
        wasm_v128_store(x + i, wasm_f32x4_add(wasm_f32x4_mul(m008, v), wasm_f32x4_add(wasm_f32x4_mul(va, sp), vnc)));
    }
}

static void swoosh_task(void *ctx, int32_t i) {
    const swoosh_job *j = ctx;
    uint64_t lo = j->from + (uint64_t)i * j->step, hi = lo + j->step < j->from + j->n ? lo + j->step : j->from + j->n;
    if (lo < hi) {
        swoosh_range(j->x, lo, hi, j->a, j->b, j->shift, j->c);
    }
}

void dam_q8_swoosh(float *x, size_t nx, uint64_t from, uint64_t n, float a, float b, float shift, float c) {
    need(n % 4 == 0 && from + n <= nx);
    if (par(n * 32, 1u << 19)) {
        // element by element: any split gives the same values
        uint64_t step = (n / (uint64_t)parts() + 3) / 4 * 4;
        swoosh_job j = {x, from, n, step, a, b, shift, c};
        PARALLEL((n + step - 1) / step, swoosh_task, &j);
        return;
    }
    swoosh_range(x, from, from + n, a, b, shift, c);
}

float dam_q8_softmax_exp(float *x, size_t nx, uint64_t from, uint64_t n, float max) {
    need(n % 8 == 0 && from + n <= nx);
    const v128_t vm = wasm_f32x4_splat(max);
    v128_t s0 = wasm_f32x4_splat(0.0f), s1 = s0;
    for (uint64_t i = from; i < from + n; i += 8) {
        v128_t e0 = exp_v(wasm_f32x4_sub(wasm_v128_load(x + i), vm));
        v128_t e1 = exp_v(wasm_f32x4_sub(wasm_v128_load(x + i + 4), vm));
        wasm_v128_store(x + i, e0);
        wasm_v128_store(x + i + 4, e1);
        s0 = wasm_f32x4_add(s0, e0);
        s1 = wasm_f32x4_add(s1, e1);
    }
    float t[4];
    wasm_v128_store(t, wasm_f32x4_add(s0, s1));
    return w_hsum(t);
}

typedef struct {
    float *y;
    const float *a, *b;
    float s;
    uint64_t n, step;
} axpy_job;

// y[i] = y[i] + a[i] * b[i] (a product, then a sum), or with a == NULL y[i] = y[i] + s * b[i]
static void axpy_range(float *y, const float *a, float s, const float *b, uint64_t lo, uint64_t hi) {
    const v128_t vs = wasm_f32x4_splat(s);
    uint64_t i = lo;
    if (a) {
        for (; i + 4 <= hi; i += 4) {
            wasm_v128_store(y + i, wasm_f32x4_add(wasm_v128_load(y + i), wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i))));
        }
        for (; i < hi; i++) {
            y[i] = y[i] + a[i] * b[i];
        }
    } else {
        for (; i + 4 <= hi; i += 4) {
            wasm_v128_store(y + i, wasm_f32x4_add(wasm_v128_load(y + i), wasm_f32x4_mul(vs, wasm_v128_load(b + i))));
        }
        for (; i < hi; i++) {
            y[i] = y[i] + s * b[i];
        }
    }
}

static void axpy_task(void *ctx, int32_t i) {
    const axpy_job *j = ctx;
    uint64_t lo = (uint64_t)i * j->step, hi = lo + j->step < j->n ? lo + j->step : j->n;
    if (lo < hi) {
        axpy_range(j->y, j->a, j->s, j->b, lo, hi);
    }
}

static void axpy(float *y, const float *a, float s, const float *b, uint64_t n) {
    if (par(n * 8, 1u << 19)) {
        uint64_t step = (n / (uint64_t)parts() + 3) / 4 * 4;
        axpy_job j = {y, a, b, s, n, step};
        PARALLEL((n + step - 1) / step, axpy_task, &j);
        return;
    }
    axpy_range(y, a, s, b, 0, n);
}

void dam_q8_mul_add(float *y, size_t ny, uint64_t yo, const float *a, size_t na, uint64_t ao, const float *b,
                    size_t nb, uint64_t bo, uint64_t n) {
    need(yo + n <= ny && ao + n <= na && bo + n <= nb);
    axpy(y + yo, a + ao, 0.0f, b + bo, n);
}

void dam_q8_scale_add(float *y, size_t ny, uint64_t yo, float s, const float *b, size_t nb, uint64_t bo, uint64_t n) {
    need(yo + n <= ny && bo + n <= nb);
    axpy(y + yo, NULL, s, b + bo, n);
}

float dam_q8_max(const float *x, size_t nx, uint64_t from, uint64_t to) {
    need(from <= to && to <= nx);
    float m = -FLT_MAX;
    for (uint64_t i = from; i < to; i++) {
        if (x[i] > m) {
            m = x[i];
        }
    }
    return m;
}

void dam_q8_scale(float *x, size_t nx, uint64_t from, uint64_t to, float s) {
    need(from <= to && to <= nx);
    const v128_t vs = wasm_f32x4_splat(s);
    uint64_t i = from;
    for (; i + 4 <= to; i += 4) {
        wasm_v128_store(x + i, wasm_f32x4_mul(wasm_v128_load(x + i), vs));
    }
    for (; i < to; i++) {
        x[i] = x[i] * s;
    }
}

typedef struct {
    const float *x, *pw, *init;
    float *out;
    uint64_t k, n, j0, cols, r0, r1, step;
} panel_job;

static void panel_range(const float *x, uint64_t k, const float *pw, const float *init, float *out, uint64_t n, uint64_t j0,
                        uint64_t cols, uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++) {
        // w_panel: from init, acc = x * w + acc (a product, then a sum)
        v128_t a0 = wasm_v128_load(init), a1 = wasm_v128_load(init + 4), a2 = wasm_v128_load(init + 8), a3 = wasm_v128_load(init + 12);
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            v128_t xv = wasm_f32x4_splat(xa[p]);
            const float *o = pw + p * 16;
            a0 = wasm_f32x4_add(wasm_f32x4_mul(xv, wasm_v128_load(o)), a0);
            a1 = wasm_f32x4_add(wasm_f32x4_mul(xv, wasm_v128_load(o + 4)), a1);
            a2 = wasm_f32x4_add(wasm_f32x4_mul(xv, wasm_v128_load(o + 8)), a2);
            a3 = wasm_f32x4_add(wasm_f32x4_mul(xv, wasm_v128_load(o + 12)), a3);
        }
        float t[16];
        wasm_v128_store(t, a0);
        wasm_v128_store(t + 4, a1);
        wasm_v128_store(t + 8, a2);
        wasm_v128_store(t + 12, a3);
        __builtin_memcpy(out + r * n + j0, t, cols * sizeof(float));
    }
}

static void panel_task(void *ctx, int32_t i) {
    const panel_job *j = ctx;
    uint64_t a = j->r0 + (uint64_t)i * j->step, b = a + j->step < j->r1 ? a + j->step : j->r1;
    if (a < b) {
        panel_range(j->x, j->k, j->pw, j->init, j->out, j->n, j->j0, j->cols, a, b);
    }
}

void dam_q8_panel(const float *x, size_t nx, uint64_t k, const float *w, size_t nw, uint64_t base, const float *init,
                  size_t ni, float *out, size_t nout, uint64_t n, uint64_t j0, uint64_t cols, uint64_t r0, uint64_t r1) {
    need(ni >= 16 && cols <= 16 && r1 * k <= nx && base + k * 16 <= nw && (r1 == 0 || (r1 - 1) * n + j0 + cols <= nout));
    if (r1 > r0 && par((r1 - r0) * k * 16, 1u << 19)) {
        // a row at a time: any split of the rows gives the same values
        uint64_t step = (r1 - r0 + (uint64_t)parts() - 1) / (uint64_t)parts();
        panel_job j = {x, w + base, init, out, k, n, j0, cols, r0, r1, step};
        PARALLEL((r1 - r0 + step - 1) / step, panel_task, &j);
        return;
    }
    panel_range(x, k, w + base, init, out, n, j0, cols, r0, r1);
}

void dam_q8_panel_q8(const float *x, size_t nx, uint64_t k, const float *w, size_t nw, uint64_t base, const float *s,
                     size_t ns, uint64_t j0, const float *init, size_t ni, float *out, size_t nout, uint64_t n,
                     uint64_t cols, uint64_t r0, uint64_t r1) {
    need(ni >= 16 && cols <= 16 && j0 + 16 <= ns && r1 * k <= nx && base + k * 16 <= nw && (r1 == 0 || (r1 - 1) * n + j0 + cols <= nout));
    const float *pw = w + base;
    for (uint64_t r = r0; r < r1; r++) {
        // w_panel_q8: from 0, acc = acc + x * q, then init + acc * scale
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = a0, a2 = a0, a3 = a0;
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            v128_t xv = wasm_f32x4_splat(xa[p]);
            const float *o = pw + p * 16;
            a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(xv, wasm_v128_load(o)));
            a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(xv, wasm_v128_load(o + 4)));
            a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(xv, wasm_v128_load(o + 8)));
            a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(xv, wasm_v128_load(o + 12)));
        }
        float t[16];
        wasm_v128_store(t, wasm_f32x4_add(wasm_v128_load(init), wasm_f32x4_mul(a0, wasm_v128_load(s + j0))));
        wasm_v128_store(t + 4, wasm_f32x4_add(wasm_v128_load(init + 4), wasm_f32x4_mul(a1, wasm_v128_load(s + j0 + 4))));
        wasm_v128_store(t + 8, wasm_f32x4_add(wasm_v128_load(init + 8), wasm_f32x4_mul(a2, wasm_v128_load(s + j0 + 8))));
        wasm_v128_store(t + 12, wasm_f32x4_add(wasm_v128_load(init + 12), wasm_f32x4_mul(a3, wasm_v128_load(s + j0 + 12))));
        __builtin_memcpy(out + r * n + j0, t, cols * sizeof(float));
    }
}

// --------------------------------------------------------------------------------------------- speaker stage

// CAM++'s products, convolutions and BatchNorm + ReLU (src/cpu/spk.h): 4 rows x one 16-wide panel at a time, each
// row read in place (a convolution's im2col row tap by tap), from the bias, acc = x * w + acc (a product, then a
// sum); in the threaded build split into blocks of rows and groups of panels, every output computed whole in one
// part.
typedef struct {
    s_rows g;
    const float *w, *bias, *res;
    float *out;
    uint64_t n, nb, np, rb, pg, ng, rows;
    int act;
} gemm_spk;

static inline void spk_store(const gemm_spk *j, uint64_t r, uint64_t j0, uint64_t cols, v128_t a0, v128_t a1,
                             v128_t a2, v128_t a3) {
    float t[16];
    wasm_v128_store(t, a0);
    wasm_v128_store(t + 4, a1);
    wasm_v128_store(t + 8, a2);
    wasm_v128_store(t + 12, a3);
    float *dst = j->out + r * j->n + j0;
    for (uint64_t c = 0; c < cols; c++) {
        dst[c] = s_end(t[c], j->res, r * j->n + j0 + c, j->act);
    }
}

#define SPK_STEP(a, xv)                                  \
    a##0 = wasm_f32x4_add(wasm_f32x4_mul(xv, w0), a##0); \
    a##1 = wasm_f32x4_add(wasm_f32x4_mul(xv, w1), a##1); \
    a##2 = wasm_f32x4_add(wasm_f32x4_mul(xv, w2), a##2); \
    a##3 = wasm_f32x4_add(wasm_f32x4_mul(xv, w3), a##3);

static void spk_part(const gemm_spk *j, uint64_t r0, uint64_t r1, uint64_t jp0, uint64_t jp1) {
    const s_rows *g = &j->g;
    const uint64_t c = g->c, taps = g->taps;
    for (uint64_t jp = jp0; jp < jp1; jp++) {
        float init[16];
        s_init(j->bias, j->nb, j->n, jp, init);
        const v128_t i0 = wasm_v128_load(init), i1 = wasm_v128_load(init + 4), i2 = wasm_v128_load(init + 8),
                     i3 = wasm_v128_load(init + 12);
        const float *pw = j->w + jp * g->k * 16;
        const uint64_t j0 = jp * 16, cols = j->n - j0 < 16 ? j->n - j0 : 16;
        uint64_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            v128_t a0 = i0, a1 = i1, a2 = i2, a3 = i3, b0 = i0, b1 = i1, b2 = i2, b3 = i3;
            v128_t c0 = i0, c1 = i1, c2 = i2, c3 = i3, d0 = i0, d1 = i1, d2 = i2, d3 = i3;
            for (uint64_t p = 0; p < taps; p++) {
                const float *xa = s_src(g, r, p), *xb = s_src(g, r + 1, p), *xc = s_src(g, r + 2, p),
                            *xd = s_src(g, r + 3, p);
                const float *o = pw + p * c * 16;
                for (uint64_t ci = 0; ci < c; ci++, o += 16) {
                    const v128_t w0 = wasm_v128_load(o), w1 = wasm_v128_load(o + 4), w2 = wasm_v128_load(o + 8),
                                 w3 = wasm_v128_load(o + 12);
                    const v128_t va = wasm_v128_load32_splat(xa + ci), vb = wasm_v128_load32_splat(xb + ci),
                                 vc = wasm_v128_load32_splat(xc + ci), vd = wasm_v128_load32_splat(xd + ci);
                    SPK_STEP(a, va)
                    SPK_STEP(b, vb)
                    SPK_STEP(c, vc)
                    SPK_STEP(d, vd)
                }
            }
            spk_store(j, r, j0, cols, a0, a1, a2, a3);
            spk_store(j, r + 1, j0, cols, b0, b1, b2, b3);
            spk_store(j, r + 2, j0, cols, c0, c1, c2, c3);
            spk_store(j, r + 3, j0, cols, d0, d1, d2, d3);
        }
        for (; r < r1; r++) {
            v128_t a0 = i0, a1 = i1, a2 = i2, a3 = i3;
            for (uint64_t p = 0; p < taps; p++) {
                const float *xa = s_src(g, r, p);
                const float *o = pw + p * c * 16;
                for (uint64_t ci = 0; ci < c; ci++, o += 16) {
                    const v128_t w0 = wasm_v128_load(o), w1 = wasm_v128_load(o + 4), w2 = wasm_v128_load(o + 8),
                                 w3 = wasm_v128_load(o + 12);
                    const v128_t va = wasm_v128_load32_splat(xa + ci);
                    SPK_STEP(a, va)
                }
            }
            spk_store(j, r, j0, cols, a0, a1, a2, a3);
        }
    }
}

// part i: row block i / ng, panel group i % ng
static void spk_task(void *ctx, int32_t i) {
    const gemm_spk *j = ctx;
    uint64_t b = (uint64_t)i / j->ng, g = (uint64_t)i % j->ng;
    uint64_t r0 = b * j->rb, r1 = r0 + j->rb < j->rows ? r0 + j->rb : j->rows;
    uint64_t p0 = g * j->pg, p1 = p0 + j->pg < j->np ? p0 + j->pg : j->np;
    if (r0 < r1 && p0 < p1) {
        spk_part(j, r0, r1, p0, p1);
    }
}

static void spk_run(const s_rows *g, uint64_t rows, const float *w, size_t nw, uint64_t n, const float *bias, size_t nb,
                    const float *res, size_t nr, int32_t act, float *out, size_t nout) {
    uint64_t np = (n + 15) / 16;
    need(nw >= np * g->k * 16 && (nb == 0 || nb >= n) && (nr == 0 || nr >= rows * n) && nout >= rows * n &&
         (act == 0 || act == 1));
    gemm_spk j = {*g, w, bias, nr ? res : NULL, out, n, nb, np, rows, np, 1, rows, act};
    if (rows == 0) {
        return;
    }
    if (!par(rows * g->k * n, 1u << 19)) {
        spk_part(&j, 0, rows, 0, np);
        return;
    }
    // about `parts` pieces: blocks of a multiple of 4 rows, and with few blocks groups of panels too
    uint64_t T = (uint64_t)parts();
    uint64_t rb = ((rows + T - 1) / T + 3) / 4 * 4;
    uint64_t nrb = (rows + rb - 1) / rb;
    uint64_t ng = nrb >= T ? 1 : (T + nrb - 1) / nrb;
    if (ng > np) {
        ng = np;
    }
    uint64_t pg = (np + ng - 1) / ng;
    ng = (np + pg - 1) / pg;
    j.rb = rb, j.pg = pg, j.ng = ng;
    PARALLEL(nrb * ng, spk_task, &j);
}

void dam_q8_linear(const float *x, size_t nx, uint64_t m, uint64_t k, const float *w, size_t nw, uint64_t n,
                   const float *bias, size_t nb, int32_t act, float *out, size_t nout) {
    need(nx >= m * k);
    s_rows g = {0, x, k, k, 1, 0, 0, 0, 0, 0, 0};
    spk_run(&g, m, w, nw, n, bias, nb, NULL, 0, act, out, nout);
}

void dam_q8_conv2d(const float *x, size_t nx, uint64_t f, uint64_t t, uint64_t c, uint64_t sf, uint64_t taps,
                   const float *w, size_t nw, uint64_t n, const float *bias, size_t nb, const float *res, size_t nr,
                   int32_t act, float *out, size_t nout) {
    need((taps == 9 || taps == 1) && sf >= 1 && f >= 1 && c <= 1024 && nx >= f * t * c);
    s_rows g = {1, x, taps * c, c, taps, f, t, sf, 0, 0, 0};
    spk_run(&g, ((f - 1) / sf + 1) * t, w, nw, n, bias, nb, res, nr, act, out, nout);
}

void dam_q8_conv1d(const float *x, size_t nx, uint64_t t, uint64_t c, uint64_t taps, uint64_t d, uint64_t pad,
                   uint64_t st, const float *w, size_t nw, uint64_t n, const float *bias, size_t nb, int32_t act,
                   float *out, size_t nout) {
    need(st >= 1 && taps >= 1 && c <= 1024 && t + 2 * pad > d * (taps - 1) && nx >= t * c);
    s_rows g = {2, x, taps * c, c, taps, 0, t, 0, d, pad, st};
    spk_run(&g, (t + 2 * pad - d * (taps - 1) - 1) / st + 1, w, nw, n, bias, nb, NULL, 0, act, out, nout);
}

void dam_q8_bn_relu(const float *x, size_t nx, uint64_t rows, uint64_t stride, uint64_t c, const float *s, size_t ns,
                    const float *b, size_t nb, float *out, size_t nout) {
    need(c <= stride && (rows == 0 || nx >= (rows - 1) * stride + c) && ns >= c && nb >= c && nout >= rows * c);
    s_bn_relu(x, stride, c, s, b, out, 0, rows);
}

// --------------------------------------------------------------------------------------------- libm

typedef struct {
    double s, c;
} dam_sincos;

float dam_libm_logf(float x) {
    return rl_logf(x);
}
float dam_libm_atanf(float x) {
    return rl_atanf(x);
}
float dam_libm_cosf(float x) {
    return rl_cosf(x);
}
float dam_libm_sinf(float x) {
    return rl_sinf(x);
}
double dam_libm_log(double x) {
    return rl_log(x);
}
double dam_libm_cos(double x) {
    return rl_cos(x);
}
double dam_libm_pow(double x, double y) {
    return rl_pow(x, y);
}
dam_sincos dam_libm_sincos(double x) {
    dam_sincos r = {rl_sin(x), rl_cos(x)};
    return r;
}

// --------------------------------------------------------------------------------------------- no GPU

int32_t dam_mtl_open(int32_t profile) {
    (void)profile;
    return -1;
}
int32_t dam_mtl_kernel(const uint8_t *name, size_t n) {
    (void)name, (void)n;
    return -1;
}
uint64_t dam_mtl_buffer(uint64_t bytes) {
    (void)bytes;
    __builtin_trap();
}
uint64_t dam_mtl_upload(const float *x, uint64_t n) {
    (void)x, (void)n;
    __builtin_trap();
}
void dam_mtl_free(uint64_t h) {
    (void)h;
}
void dam_mtl_write(uint64_t h, uint64_t off, const float *x, uint64_t n) {
    (void)h, (void)off, (void)x, (void)n;
    __builtin_trap();
}
void dam_mtl_read(uint64_t h, uint64_t off, float *x, uint64_t n) {
    (void)h, (void)off, (void)x, (void)n;
    __builtin_trap();
}
void dam_mtl_run(int32_t k, const uint64_t *bufs, uint64_t nb, const uint32_t *params, uint64_t np, uint32_t gx,
                 uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    (void)k, (void)bufs, (void)nb, (void)params, (void)np, (void)gx, (void)gy, (void)gz, (void)tx, (void)ty, (void)tz;
    __builtin_trap();
}
void dam_mtl_commit(void) {
}
void dam_mtl_lane(int32_t i) {
    (void)i;
}
double dam_mtl_wait(void) {
    return 0.0;
}
double dam_mtl_gpu_time(void) {
    return 0.0;
}
void dam_mtl_report(void) {
}

#endif
