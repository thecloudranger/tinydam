// tinydam: the arithmetic of TinyASR's WebAssembly build (tinyasr.wasm: SIMD128, no relaxed SIMD), in portable C.
// Native tinydam uses it under TINYDAM_KERNEL=wasm (so its output can be checked against tinyasr.wasm on the Mac),
// and the WebAssembly build of tinydam (src/cpu/q8_wasm.c) is built on it. Where TinyASR on 64-bit ARM fuses a
// multiply and an add, its wasm build rounds the product and then the sum; its horizontal sums add lanes (0 + 2) +
// (1 + 3); activations round half away from zero by adding +-0.5 and truncating; SwooshL / SwooshR take ln(1 + e)
// from a short series in e / (2 + e); softmax runs 8 values at a time (kernels.rs `mod wasm`).
//
// Every function here computes one value at a time in the order the wasm kernels do, so any vector version of it
// gives the same bits.

#ifndef TINYDAM_WNUM_H
#define TINYDAM_WNUM_H

#include <stddef.h>
#include <stdint.h>

#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

static inline float w_f32_of_bits(uint32_t b) {
    union { uint32_t u; float f; } v = {b};
    return v.f;
}

static inline uint32_t w_bits_of_f32(float f) {
    union { float f; uint32_t u; } v = {f};
    return v.u;
}

// f32x4.pmax / pmin: b < a ? a : b style (a NaN in b keeps a)
static inline float w_pmax(float a, float b) {
    return a < b ? b : a;
}
static inline float w_pmin(float a, float b) {
    return b < a ? b : a;
}

// kernels.rs wasm `hsum`: (l0 + l2) + (l1 + l3)
static inline float w_hsum(const float l[4]) {
    return (l[0] + l[2]) + (l[1] + l[3]);
}

// largest |x| of n values (16 at a time, then 8), NaN skipped (wasm `absmax`)
static inline float w_absmax(const float *x, uint64_t n) {
    float m[16] = {0};
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int l = 0; l < 16; l++) {
            float v = x[i + l] < 0.0f ? -x[i + l] : x[i + l];
            m[l] = w_pmax(m[l], v);
        }
    }
    if (n - i >= 8) {
        for (int l = 0; l < 8; l++) {
            float v = x[i + l] < 0.0f ? -x[i + l] : x[i + l];
            m[l] = w_pmax(m[l], v);
        }
    }
    float r = 0.0f;
    for (int l = 0; l < 16; l++) {
        r = w_pmax(r, m[l]);
    }
    return r;
}

// v + copysign(0.5, v), truncated (saturating), then saturated to int8 (wasm `quant8`)
static inline int8_t w_round8(float v) {
    float h = (w_bits_of_f32(v) >> 31) ? -0.5f : 0.5f;
    float t = v + h;
    int32_t r;
    if (t != t) {
        r = 0;
    } else if (t >= 2147483648.0f) {
        r = INT32_MAX;
    } else if (t <= -2147483648.0f) {
        r = INT32_MIN;
    } else {
        r = (int32_t)t;
    }
    if (r > 127) {
        r = 127;
    }
    if (r < -128) {
        r = -128;
    }
    return (int8_t)r;
}

static inline void w_quant8(const float *x, float inv, int8_t *out, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        out[i] = w_round8(x[i] * inv);
    }
}

// exp of t = v log2 e clamped to [-126, 126]: Horner with a product and a sum per step (wasm `exp4`)
static inline float w_exp(float v) {
    float t = w_pmax(w_pmin(v * w_f32_of_bits(0x3fb8aa3b), 126.0f), -126.0f);
    float i = __builtin_floorf(t);
    float fr = t - i;
    float p = 0.001333355f;
    p = p * fr + 0.009618129f;
    p = p * fr + 0.05550411f;
    p = p * fr + 0.2402265f;
    p = p * fr + 0.6931472f;
    p = p * fr + 1.0f;
    int32_t e = (int32_t)i + 127;
    return w_f32_of_bits((uint32_t)e << 23) * p;
}

// a * softplus(b v - shift) - 0.08 v - c (wasm `swoosh_affine4`)
static inline float w_swoosh(float v, float a, float b, float shift, float c) {
    float y = b * v - shift;
    float ay = y < 0.0f ? -y : y;
    float e = w_exp(-ay);
    float u = e / (2.0f + e);
    float u2 = u * u;
    float poly = u2 * (u2 * 0.2f + (float)(1.0 / 3.0)) + 1.0f;
    float ln1p = (2.0f * u) * poly;
    float sp = w_pmax(y, 0.0f) + ln1p;
    return -0.08f * v + (a * sp + -c);
}

// ------------------------------------------------------------------------------------------------ kernels

// weight (o, kk) of a panel in tinydam's panel layout (q8.c `place`), as the kernels see it (int4: 16 x the code)
static inline int8_t w_weight_at(const uint8_t *w, int int4, uint64_t o, uint64_t kk) {
    if (!int4) {
        return (int8_t)w[(kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4];
    }
    uint8_t b = w[(kk / 8) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4];
    return (int8_t)(((kk / 4) % 2) ? (b & 0xf0) : (uint8_t)(b << 4));
}

// rows of a (k each) -> int8 rows and one scale per row and group (kernels.rs `pack_rows`, wasm rounding)
static inline void w_quant_rows(const float *a, uint64_t m, uint64_t k, uint64_t g, int8_t *q, float *s) {
    uint64_t ng = k / g;
    for (uint64_t r = 0; r < m; r++) {
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = a + r * k + c * g;
            float max = w_absmax(x, g);
            float inv = max > 0.0f ? 127.0f / max : 0.0f;
            w_quant8(x, inv, q + r * k + c * g, g);
            s[r * ng + c] = max / 127.0f;
        }
    }
}

// R rows x one panel of 8 outputs: per group the exact integer sum, acc = acc + float(sum) * (ascale * wscale),
// then + bias (kernels.rs wasm `tile` on plain SIMD128)
static inline void w_gemm_rows(int R, int int4, const int8_t *a, const float *sa, const uint8_t *w, const float *sw,
                               uint64_t k, uint64_t ng, uint64_t g, const float *bias, float *out, uint64_t stride) {
    for (int r = 0; r < R; r++) {
        for (uint64_t o = 0; o < 8; o++) {
            float f = 0.0f;
            for (uint64_t c = 0; c < ng; c++) {
                int32_t d = 0;
                for (uint64_t kk = c * g; kk < (c + 1) * g; kk++) {
                    d += (int32_t)a[r * k + kk] * (int32_t)w_weight_at(w, int4, o, kk);
                }
                f = f + (float)d * (sa[r * ng + c] * sw[c * 8 + o]);
            }
            out[r * stride + o] = f + bias[o];
        }
    }
}

// keys for Q K^T: key j's dh values quantized per group of g (wasm rounding), placed as q8.c `dam_q8_keys`
static inline void w_keys(const float *src, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint64_t g,
                          uint8_t *w, float *s) {
    uint64_t ng = dh / g;
    uint64_t pb = dh * 8;
    int8_t qrow[64];
    for (uint64_t j = 0; j < tk; j++) {
        uint64_t jp = j / 8, o = j % 8;
        const float *x0 = src + j * stride + col0;
        uint8_t *panel = w + jp * pb;
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = x0 + c * g;
            float max = w_absmax(x, g);
            float inv = max > 0.0f ? 127.0f / max : 0.0f;
            s[(jp * ng + c) * 8 + o] = max / 127.0f;
            w_quant8(x, inv, qrow, g);
            for (uint64_t l = 0; l < g; l++) {
                uint64_t kk = c * g + l;
                panel[(kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4] = (uint8_t)qrow[l];
            }
        }
    }
}

// values for W V: column o over the tk steps padded to a multiple of 64, per 64 steps (wasm rounding)
static inline void w_values(const float *v, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint8_t *w,
                            float *s) {
    const uint64_t G = 64;
    uint64_t kp = (tk + G - 1) / G * G;
    uint64_t ng = kp / G;
    uint64_t np = (dh + 7) / 8;
    uint64_t pb = kp * 8;
    float tile[64];
    int8_t qbuf[64];
    for (uint64_t jp = 0; jp < np; jp++) {
        uint64_t j0 = jp * 8;
        uint64_t cols = dh - j0 < 8 ? dh - j0 : 8;
        uint8_t *panel = w + jp * pb;
        for (uint64_t c = 0; c < ng; c++) {
            uint64_t t0 = c * G;
            uint64_t t1 = t0 + G < tk ? t0 + G : tk;
            for (uint64_t o = 0; o < cols; o++) {
                for (uint64_t l = 0; l < G; l++) {
                    tile[l] = t0 + l < t1 ? v[(t0 + l) * stride + col0 + j0 + o] : 0.0f;
                }
                float max = w_absmax(tile, G);
                float inv = max > 0.0f ? 127.0f / max : 0.0f;
                s[(jp * ng + c) * 8 + o] = max / 127.0f;
                w_quant8(tile, inv, qbuf, G);
                for (uint64_t l = 0; l < G; l++) {
                    uint64_t kk = t0 + l;
                    panel[(kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4] = (uint8_t)qbuf[l];
                }
            }
        }
    }
}

// x[i] = exp(x[i] - max) for n values (a multiple of 8); their sum as two 4-lane accumulators add up (wasm
// `softmax_inplace`, its vector part)
static inline float w_softmax_exp(float *p, uint64_t n, float max) {
    float s0[4] = {0}, s1[4] = {0};
    for (uint64_t i = 0; i < n; i += 8) {
        for (int l = 0; l < 4; l++) {
            float e0 = w_exp(p[i + l] - max);
            float e1 = w_exp(p[i + 4 + l] - max);
            p[i + l] = e0;
            p[i + 4 + l] = e1;
            s0[l] = s0[l] + e0;
            s1[l] = s1[l] + e1;
        }
    }
    float t[4];
    for (int l = 0; l < 4; l++) {
        t[l] = s0[l] + s1[l];
    }
    return w_hsum(t);
}

// rows r0..r1 of x times one 16-wide panel: acc from init, acc = x * w + acc (product, then sum) over p
static inline void w_panel(const float *x, uint64_t k, const float *pw, const float *init, float *out, uint64_t n,
                           uint64_t j0, uint64_t cols, uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++) {
        float a[16];
        for (int c = 0; c < 16; c++) {
            a[c] = init[c];
        }
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            float xv = xa[p];
            const float *o = pw + p * 16;
            for (int c = 0; c < 16; c++) {
                a[c] = xv * o[c] + a[c];
            }
        }
        for (uint64_t c = 0; c < cols; c++) {
            out[r * n + j0 + c] = a[c];
        }
    }
}

// QuantF with few rows (kernels.rs `kernel_q8` off ARM): acc from 0, acc += x * q, then init + acc * scale
static inline void w_panel_q8(const float *x, uint64_t k, const float *pw, const float *s, const float *init,
                              float *out, uint64_t n, uint64_t j0, uint64_t cols, uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++) {
        float a[16] = {0};
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            float xv = xa[p];
            const float *o = pw + p * 16;
            for (int c = 0; c < 16; c++) {
                a[c] = a[c] + xv * o[c];
            }
        }
        for (uint64_t c = 0; c < cols; c++) {
            out[r * n + j0 + c] = init[c] + a[c] * s[j0 + c];
        }
    }
}

#endif
