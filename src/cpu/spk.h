// tinydam: the speaker stage's kernels under the wasm arithmetic (native TINYDAM_KERNEL=wasm, and the WebAssembly
// build). CAM++ (src/speakers/campp.blood) then runs its convolutions, layers and BatchNorm + ReLU steps here
// instead of in the Blood panels with fused multiply-adds.
//
// A product output is one chain from its bias (or 0), acc = x * w + acc over k in order, a product and then a sum
// (as w_panel); a convolution is the same chain over the im2col row it would have (taps x channels, zeros outside
// the input), read in place. Then, when asked, + res (one sum) and ReLU (v < 0 -> 0). So any split of the rows or
// panels, and any vector version, gives the same bits.
//
// q8.c runs these on one thread; web.c has SIMD128 versions (threaded in the threaded build) with the same values.

#ifndef TINYDAM_SPK_H
#define TINYDAM_SPK_H

#include <stddef.h>
#include <stdint.h>

#include "wnum.h"

// where the rows of a product come from: a plain matrix (m x k), a 2D convolution's im2col rows (3x3 with padding 1
// or 1x1, frequency stride sf, over x [f][t][c]: row a * t + tt, tap kh * 3 + kw reads (a * sf + kh - 1,
// tt + kw - 1)), or a 1D convolution's (taps, dilation d, padding pad, stride st, over x [t][c]: row o, tap p reads
// frame o * st + p * d - pad)
typedef struct {
    int kind;  // 0 matrix, 1 conv2d, 2 conv1d
    const float *x;
    uint64_t k;          // values per row: taps * c
    uint64_t c, taps;    // channels per tap, taps per row (matrix: c = k, taps = 1)
    uint64_t f, t, sf;   // conv2d
    uint64_t d, pad, st; // conv1d (t: input frames)
} s_rows;

// c zeros, for taps outside the input (the largest c is 1024)
static const float s_zeros[1024];

// the c values of tap p of row r
static inline const float *s_src(const s_rows *g, uint64_t r, uint64_t p) {
    if (g->kind == 0) {
        return g->x + r * g->k;
    }
    if (g->kind == 1) {
        uint64_t a = r / g->t, tt = r % g->t;
        if (g->taps == 1) {
            return g->x + (a * g->sf * g->t + tt) * g->c;
        }
        int64_t fi = (int64_t)(a * g->sf + p / 3) - 1, ti = (int64_t)(tt + p % 3) - 1;
        if (fi < 0 || fi >= (int64_t)g->f || ti < 0 || ti >= (int64_t)g->t) {
            return s_zeros;
        }
        return g->x + ((uint64_t)fi * g->t + (uint64_t)ti) * g->c;
    }
    int64_t ti = (int64_t)(r * g->st + p * g->d) - (int64_t)g->pad;
    if (ti < 0 || ti >= (int64_t)g->t) {
        return s_zeros;
    }
    return g->x + (uint64_t)ti * g->c;
}

// the 16 starting values of panel jp: the bias, 0 past n or without one
static inline void s_init(const float *bias, size_t nb, uint64_t n, uint64_t jp, float init[16]) {
    for (uint64_t c = 0; c < 16; c++) {
        uint64_t j = jp * 16 + c;
        init[c] = (nb > 0 && j < n) ? bias[j] : 0.0f;
    }
}

// the end of an output: + res (when given), then ReLU (act 1)
static inline float s_end(float v, const float *res, uint64_t at, int act) {
    if (res != NULL) {
        v = v + res[at];
    }
    if (act == 1 && v < 0.0f) {
        v = 0.0f;
    }
    return v;
}

// rows r0..r1 times panels jp0..jp1 of w (dam.linear panels: k x 16 each) into out (rows x n, row stride n)
static inline void s_gemm_part(const s_rows *g, const float *w, uint64_t n, const float *bias, size_t nb,
                               const float *res, int act, float *out, uint64_t r0, uint64_t r1, uint64_t jp0,
                               uint64_t jp1) {
    for (uint64_t jp = jp0; jp < jp1; jp++) {
        float init[16];
        s_init(bias, nb, n, jp, init);
        const float *pw = w + jp * g->k * 16;
        uint64_t j0 = jp * 16, cols = n - j0 < 16 ? n - j0 : 16;
        for (uint64_t r = r0; r < r1; r++) {
            float a[16];
            for (int c = 0; c < 16; c++) {
                a[c] = init[c];
            }
            for (uint64_t p = 0; p < g->taps; p++) {
                const float *xs = s_src(g, r, p);
                for (uint64_t ci = 0; ci < g->c; ci++) {
                    float xv = xs[ci];
                    const float *o = pw + (p * g->c + ci) * 16;
                    for (int c = 0; c < 16; c++) {
                        a[c] = xv * o[c] + a[c];
                    }
                }
            }
            for (uint64_t c = 0; c < cols; c++) {
                out[r * n + j0 + c] = s_end(a[c], res, r * n + j0 + c, act);
            }
        }
    }
}

// rows r0..r1 of out[r][ch] = ReLU(x[r * stride + ch] * s[ch] + b[ch]), ch < c (a product, then a sum)
static inline void s_bn_relu(const float *x, uint64_t stride, uint64_t c, const float *s, const float *b, float *out,
                             uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++) {
        for (uint64_t ch = 0; ch < c; ch++) {
            float v = x[r * stride + ch] * s[ch] + b[ch];
            out[r * c + ch] = v > 0.0f ? v : 0.0f;
        }
    }
}

#endif
