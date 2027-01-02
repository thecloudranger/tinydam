// tinydam: the integer products of the CPU path (src/q8.blood calls these). They compute what TinyASR's integer
// path computes on an ARM CPU with the dot-product extension (kernels.rs `Quant` in its `sdot` layout, `pack_rows`,
// `pack_rows16`, `gemm_attn_qk`, `gemm_attn_wv`), so the two give the same bits:
//
// - weights: int8 codes, or int4 codes stored as 16 x the code with the scale divided by 16, one f32 scale per
//   group of a row, packed in panels of 8 outputs; inside a panel, for every 4 k (int8) two 16-byte vectors of
//   4 outputs x those 4 k, or for every 8 k (int4) two vectors whose low nibbles hold the 4 k at k and the high
//   nibbles the 4 k at k + 4;
// - activations: int8 per row and per group, scale absmax / 127, codes rounded half away from zero (or, at 16 bits,
//   two int8 rows hi and lo with x ~ (255 hi + lo) absmax / 32512);
// - per group the int32 sum of code products, then acc = fma(float(sum), wscale * ascale, acc); the bias is added
//   at the end.
//
// Every function works on one thread; src/q8.blood splits the work over Blood's task pool. The `sdot` kernels need
// ARMv8.2 dotprod (every Apple silicon Mac has it); without it (or with TINYDAM_KERNEL=scalar) plain C loops compute
// the same values. TinyASR picks `sdot` over i8mm's `smmla` on Apple CPUs (same peak int8 rate, no row pairing),
// and the M1 has no i8mm, so there is no `smmla` kernel here.

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#include <unistd.h>
#endif
#include <time.h>

#include "rlibm.h"
#include "spk.h"
#include "wnum.h"

static void need(int ok) {
    if (!ok) {
        abort();
    }
}

#if defined(__APPLE__)
static int has_feature(const char *name) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, NULL, 0) == 0 && v != 0;
}

// bit 0: dotprod, bit 1: i8mm
int32_t dam_q8_caps(void) {
    return (has_feature("hw.optional.arm.FEAT_DotProd") ? 1 : 0) | (has_feature("hw.optional.arm.FEAT_I8MM") ? 2 : 0);
}
#else
// Linux and Android: the kernel's hardware capability bits (HWCAP_ASIMDDP, HWCAP2_I8MM)
int32_t dam_q8_caps(void) {
    unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    return ((hw & (1UL << 20)) ? 1 : 0) | ((hw2 & (1UL << 13)) ? 2 : 0);
}
#endif

// 1: the sdot kernels, 0: portable C, 2: the arithmetic of TinyASR's WebAssembly build (src/cpu/wnum.h); decided
// once (TINYDAM_KERNEL=scalar forces the portable loops, TINYDAM_KERNEL=wasm the wasm arithmetic)
static int path = -1;

static void dam_q8_force_path(int32_t p) {
    path = p == 2 ? 2 : (p == 1 && (dam_q8_caps() & 1)) ? 1 : 0;
}

static int kernel_path(void) {
    if (path < 0) {
        const char *e = getenv("TINYDAM_KERNEL");
        int p = (dam_q8_caps() & 1) ? 1 : 0;
        if (e != NULL && strcmp(e, "scalar") == 0) {
            p = 0;
        }
        if (e != NULL && strcmp(e, "wasm") == 0) {
            p = 2;
        }
        path = p;
    }
    return path;
}

double dam_q8_now(void) {
#if defined(__APPLE__)
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
#endif
}

// BLOOD_THREADS for the task pool (main: live without a GPU). On macOS the pool starts at its first use, so setting
// the variable is enough; on Linux and Android it starts with the process, so the program starts again with the
// variable set (the same arguments, from /proc/self/cmdline). If that fails the program goes on as it was.
void dam_q8_threads(uint32_t n) {
    char b[16];
    snprintf(b, sizeof b, "%u", n);
    setenv("BLOOD_THREADS", b, 1);
#if !defined(__APPLE__)
    FILE *f = fopen("/proc/self/cmdline", "rb");
    if (!f) return;
    static char cmd[1 << 16];
    size_t len = fread(cmd, 1, sizeof cmd - 1, f);
    fclose(f);
    if (len == 0 || len == sizeof cmd - 1) return;
    cmd[len] = 0;
    static char *argv[1024];
    size_t argc = 0;
    for (size_t i = 0; i < len && argc + 1 < sizeof argv / sizeof argv[0]; i += strlen(cmd + i) + 1) argv[argc++] = cmd + i;
    argv[argc] = NULL;
    execv("/proc/self/exe", argv);
#endif
}

int32_t dam_q8_path(void) {
    return kernel_path();
}

// tests: use the sdot kernels (1, if the CPU has them) or the portable loops (0) from now on
void dam_q8_force(int32_t p) {
    (void)kernel_path();
    dam_q8_force_path(p);
}

// --------------------------------------------------------------------------------------------- packing

// byte of weight (output o of a panel, k index kk) and whether it is the high nibble (int4)
static size_t place(int int4, uint64_t o, uint64_t kk, int *hi) {
    if (int4) {
        *hi = (int)((kk / 4) % 2);
        return (size_t)((kk / 8) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4);
    }
    *hi = 0;
    return (size_t)((kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4);
}

// codes (n x k, row-major; int4: values in -8..7) -> panels (ceil(n / 8) x k * 8 bytes, int4: k * 4); w zeroed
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

// --------------------------------------------------------------------------------------------- activations

// largest |x| of n values (n a multiple of 16), NaN skipped (kernels.rs `absmax`)
static float absmax(const float *x, uint64_t n) {
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = m0, m2 = m0, m3 = m0;
    for (uint64_t i = 0; i + 16 <= n; i += 16) {
        m0 = vmaxnmq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxnmq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
        m2 = vmaxnmq_f32(m2, vabsq_f32(vld1q_f32(x + i + 8)));
        m3 = vmaxnmq_f32(m3, vabsq_f32(vld1q_f32(x + i + 12)));
    }
    return vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
}

// n values (a multiple of 8) times inv, rounded half away from zero, saturated to int8 (kernels.rs `quant8`)
static void quant8(const float *x, float inv, int8_t *out, uint64_t n) {
    float32x4_t v = vdupq_n_f32(inv);
    for (uint64_t i = 0; i + 8 <= n; i += 8) {
        int32x4_t a = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i), v));
        int32x4_t b = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), v));
        vst1_s8(out + i, vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))));
    }
}

// rows of a (k each) -> int8 rows (m x k) and one scale per row and group (m x k / g) (kernels.rs `pack_rows`)
void dam_q8_quant(const float *a, size_t na, uint64_t m, uint64_t k, uint64_t g, int8_t *q, size_t nq, float *s, size_t ns) {
    uint64_t ng = k / g;
    need(g % 16 == 0 && k % g == 0 && na >= m * k && nq >= m * k && ns >= m * ng);
    if (kernel_path() == 2) {
        w_quant_rows(a, m, k, g, q, s);
        return;
    }
    for (uint64_t r = 0; r < m; r++) {
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = a + r * k + c * g;
            float max = absmax(x, g);
            float inv = max > 0.0f ? 127.0f / max : 0.0f;
            quant8(x, inv, q + r * k + c * g, g);
            s[r * ng + c] = max / 127.0f;
        }
    }
}

#define W16 32512.0f

// 8 values times inv as v ~ 255 hi + lo, both in -127..=127 (kernels.rs `quant16`)
static void quant16(const float *x, float inv, int8_t *hi, int8_t *lo) {
    float32x4_t iv = vdupq_n_f32(inv), b = vdupq_n_f32(255.0f), ib = vdupq_n_f32(1.0f / 255.0f);
    int32x4_t lim = vdupq_n_s32(127);
    int32x4_t h[2], l[2];
    for (int i = 0; i < 2; i++) {
        float32x4_t v = vmulq_f32(vld1q_f32(x + 4 * i), iv);
        int32x4_t hv = vcvtaq_s32_f32(vmulq_f32(v, ib));
        int32x4_t lv = vcvtaq_s32_f32(vfmsq_f32(v, vcvtq_f32_s32(hv), b));
        h[i] = hv;
        l[i] = vmaxq_s32(vminq_s32(lv, lim), vnegq_s32(lim));
    }
    vst1_s8(hi, vqmovn_s16(vcombine_s16(vqmovn_s32(h[0]), vqmovn_s32(h[1]))));
    vst1_s8(lo, vqmovn_s16(vcombine_s16(vqmovn_s32(l[0]), vqmovn_s32(l[1]))));
}

// rows of a at 16 bits: row r -> int8 rows 2r (hi) and 2r + 1 (lo), scales 255 max / 32512 and max / 32512
// (kernels.rs `pack_rows16`)
void dam_q8_quant16(const float *a, size_t na, uint64_t m, uint64_t k, uint64_t g, int8_t *q, size_t nq, float *s, size_t ns) {
    uint64_t ng = k / g;
    need(g % 16 == 0 && k % g == 0 && na >= m * k && nq >= 2 * m * k && ns >= 2 * m * ng);
    for (uint64_t r = 0; r < m; r++) {
        int8_t *hi = q + 2 * r * k;
        int8_t *lo = hi + k;
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = a + r * k + c * g;
            float max = absmax(x, g);
            float inv = max > 0.0f ? W16 / max : 0.0f;
            for (uint64_t st = 0; st < g / 8; st++) {
                uint64_t o = c * g + st * 8;
                quant16(x + st * 8, inv, hi + o, lo + o);
            }
            s[2 * r * ng + c] = 255.0f * max / W16;
            s[(2 * r + 1) * ng + c] = max / W16;
        }
    }
}

// --------------------------------------------------------------------------------------------- products

// One step of 16 k for R rows: 4 k-steps (lanes), each against the weights of outputs 0..4 (A) and 4..8 (B).
#define LANES(R, A0, B0, A1, B1, A2, B2, A3, B3)                                                                     \
    for (int r = 0; r < (R); r++) {                                                                                  \
        s0[r] = vdotq_laneq_s32(s0[r], A0, av[r], 0);                                                                \
        s1[r] = vdotq_laneq_s32(s1[r], B0, av[r], 0);                                                                \
        s0[r] = vdotq_laneq_s32(s0[r], A1, av[r], 1);                                                                \
        s1[r] = vdotq_laneq_s32(s1[r], B1, av[r], 1);                                                                \
        s0[r] = vdotq_laneq_s32(s0[r], A2, av[r], 2);                                                                \
        s1[r] = vdotq_laneq_s32(s1[r], B2, av[r], 2);                                                                \
        s0[r] = vdotq_laneq_s32(s0[r], A3, av[r], 3);                                                                \
        s1[r] = vdotq_laneq_s32(s1[r], B3, av[r], 3);                                                                \
    }

// R rows x one panel of 8 outputs: row r's 8 results + bias at out + r * stride
#define DEF_DOT(NAME, R, INT4)                                                                                        \
    __attribute__((target("dotprod"))) static void NAME(const int8_t *a, const float *sa, const uint8_t *w,         \
                                                        const float *sw, uint64_t k, uint64_t ng, uint64_t g,       \
                                                        const float *bias, float *out, uint64_t stride) {           \
        float32x4_t f0[R], f1[R];                                                                                    \
        for (int r = 0; r < (R); r++) {                                                                              \
            f0[r] = vdupq_n_f32(0.0f);                                                                               \
            f1[r] = vdupq_n_f32(0.0f);                                                                               \
        }                                                                                                            \
        const int8_t *wp = (const int8_t *)w;                                                                        \
        const int8x16_t mask = vdupq_n_s8((int8_t)0xf0);                                                             \
        (void)mask;                                                                                                  \
        uint64_t steps = g / 16, ao = 0;                                                                             \
        for (uint64_t c = 0; c < ng; c++) {                                                                          \
            int32x4_t s0[R], s1[R];                                                                                  \
            for (int r = 0; r < (R); r++) {                                                                          \
                s0[r] = vdupq_n_s32(0);                                                                              \
                s1[r] = vdupq_n_s32(0);                                                                              \
            }                                                                                                        \
            for (uint64_t st = 0; st < steps; st++) {                                                                \
                int8x16_t av[R];                                                                                     \
                for (int r = 0; r < (R); r++) {                                                                      \
                    av[r] = vld1q_s8(a + r * k + ao);                                                                \
                }                                                                                                    \
                if (INT4) {                                                                                          \
                    int8x16_t v0 = vld1q_s8(wp), v1 = vld1q_s8(wp + 16), v2 = vld1q_s8(wp + 32),                     \
                              v3 = vld1q_s8(wp + 48);                                                                \
                    LANES(R, vshlq_n_s8(v0, 4), vshlq_n_s8(v1, 4), vandq_s8(v0, mask), vandq_s8(v1, mask),           \
                          vshlq_n_s8(v2, 4), vshlq_n_s8(v3, 4), vandq_s8(v2, mask), vandq_s8(v3, mask))              \
                    wp += 64;                                                                                        \
                } else {                                                                                             \
                    int8x16_t v0 = vld1q_s8(wp), v1 = vld1q_s8(wp + 16), v2 = vld1q_s8(wp + 32),                     \
                              v3 = vld1q_s8(wp + 48), v4 = vld1q_s8(wp + 64), v5 = vld1q_s8(wp + 80),                \
                              v6 = vld1q_s8(wp + 96), v7 = vld1q_s8(wp + 112);                                       \
                    LANES(R, v0, v1, v2, v3, v4, v5, v6, v7)                                                         \
                    wp += 128;                                                                                       \
                }                                                                                                    \
                ao += 16;                                                                                            \
            }                                                                                                        \
            float32x4_t w0 = vld1q_f32(sw + c * 8), w1 = vld1q_f32(sw + c * 8 + 4);                                  \
            for (int r = 0; r < (R); r++) {                                                                          \
                float x = sa[r * ng + c];                                                                            \
                f0[r] = vfmaq_f32(f0[r], vcvtq_f32_s32(s0[r]), vmulq_n_f32(w0, x));                                  \
                f1[r] = vfmaq_f32(f1[r], vcvtq_f32_s32(s1[r]), vmulq_n_f32(w1, x));                                  \
            }                                                                                                        \
        }                                                                                                            \
        float32x4_t b0 = vld1q_f32(bias), b1 = vld1q_f32(bias + 4);                                                  \
        for (int r = 0; r < (R); r++) {                                                                              \
            vst1q_f32(out + r * stride, vaddq_f32(f0[r], b0));                                                       \
            vst1q_f32(out + r * stride + 4, vaddq_f32(f1[r], b1));                                                   \
        }                                                                                                            \
    }

DEF_DOT(dot8_i8, 8, 0)
DEF_DOT(dot4_i8, 4, 0)
DEF_DOT(dot2_i8, 2, 0)
DEF_DOT(dot1_i8, 1, 0)
DEF_DOT(dot8_i4, 8, 1)
DEF_DOT(dot4_i4, 4, 1)
DEF_DOT(dot2_i4, 2, 1)
DEF_DOT(dot1_i4, 1, 1)

// the same values without dotprod: weight (o, kk) of a panel as the kernels see it (int4: 16 x the code)
static int8_t weight_at(const uint8_t *w, int int4, uint64_t o, uint64_t kk) {
    int hi = 0;
    size_t b = place(int4, o, kk, &hi);
    if (!int4) {
        return (int8_t)w[b];
    }
    return (int8_t)(hi ? (w[b] & 0xf0) : (uint8_t)(w[b] << 4));
}

static void plain(int R, int int4, const int8_t *a, const float *sa, const uint8_t *w, const float *sw, uint64_t k,
                  uint64_t ng, uint64_t g, const float *bias, float *out, uint64_t stride) {
    for (int r = 0; r < R; r++) {
        for (uint64_t o = 0; o < 8; o++) {
            float f = 0.0f;
            for (uint64_t c = 0; c < ng; c++) {
                int32_t d = 0;
                for (uint64_t kk = c * g; kk < (c + 1) * g; kk++) {
                    d += (int32_t)a[r * k + kk] * (int32_t)weight_at(w, int4, o, kk);
                }
                f = fmaf((float)d, sw[c * 8 + o] * sa[r * ng + c], f);
            }
            out[r * stride + o] = f + bias[o];
        }
    }
}

typedef void (*dot_fn)(const int8_t *, const float *, const uint8_t *, const float *, uint64_t, uint64_t, uint64_t,
                       const float *, float *, uint64_t);

// rows of activations (q: rows x k codes, sa: rows x k / g scales) x output panels jp0..jp1 into out: row r,
// column j at out[r * stride + j - c0], for j < n. bias: ceil(n / 8) * 8 values (zeros past n).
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
    int dot = kernel_path();
    dot_fn f8 = int4 ? dot8_i4 : dot8_i8, f4 = int4 ? dot4_i4 : dot4_i8;
    dot_fn f2 = int4 ? dot2_i4 : dot2_i8, f1 = int4 ? dot1_i4 : dot1_i8;
    float part[8 * 8];
    // blocks of 32 rows: their activations stay in the L1 cache across the panels
    for (uint64_t rb = 0; rb < rows; rb += 32) {
        uint64_t re = rb + 32 < rows ? rb + 32 : rows;
        for (uint64_t jp = jp0; jp < jp1; jp++) {
            uint64_t j0 = jp * 8;
            uint64_t cols = n - j0 < 8 ? n - j0 : 8;
            const uint8_t *wpn = w + jp * pb;
            const float *swp = sw + jp * ng * 8;
            uint64_t r = rb;
            while (r < re) {
                uint64_t left = re - r;
                int R = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
                float *dst = cols == 8 ? out + r * stride + j0 - c0 : part;
                uint64_t st = cols == 8 ? stride : 8;
                const int8_t *ar = q + r * k;
                const float *sr = sa + r * ng;
                if (dot == 2) {
                    w_gemm_rows(R, int4, ar, sr, wpn, swp, k, ng, g, bias + j0, dst, st);
                } else if (dot) {
                    dot_fn f = R == 8 ? f8 : R == 4 ? f4 : R == 2 ? f2 : f1;
                    f(ar, sr, wpn, swp, k, ng, g, bias + j0, dst, st);
                } else {
                    plain(R, int4, ar, sr, wpn, swp, k, ng, g, bias + j0, dst, st);
                }
                if (cols < 8) {
                    for (int i = 0; i < R; i++) {
                        memcpy(out + (r + i) * stride + j0 - c0, part + i * 8, cols * sizeof(float));
                    }
                }
                r += R;
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- attention

// Keys as integer weights for Q K^T (kernels.rs `gemm_attn_qk`): key j = output j, its dh values at
// src[j * stride + col0 ..], quantized per group of g (absmax / 127) and packed as `dam_q8_pack` does.
void dam_q8_keys(const float *src, size_t nsrc, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint64_t g,
                 uint8_t *w, size_t nw, float *s, size_t ns) {
    uint64_t ng = dh / g;
    uint64_t np = (tk + 7) / 8;
    uint64_t pb = dh * 8;
    need(g % 16 == 0 && dh % g == 0 && g <= 64 && tk > 0 && nsrc >= (tk - 1) * stride + col0 + dh);
    need(nw >= np * pb && ns >= np * ng * 8);
    if (kernel_path() == 2) {
        w_keys(src, stride, col0, tk, dh, g, w, s);
        return;
    }
    int8_t qrow[64];
    for (uint64_t j = 0; j < tk; j++) {
        uint64_t jp = j / 8, o = j % 8;
        const float *x0 = src + j * stride + col0;
        uint8_t *panel = w + jp * pb;
        for (uint64_t c = 0; c < ng; c++) {
            const float *x = x0 + c * g;
            float max = absmax(x, g);
            float inv = max > 0.0f ? 127.0f / max : 0.0f;
            s[(jp * ng + c) * 8 + o] = max / 127.0f;
            quant8(x, inv, qrow, g);
            for (uint64_t l = 0; l < g; l++) {
                int hi = 0;
                panel[place(0, o, c * g + l, &hi)] = (uint8_t)qrow[l];
            }
        }
    }
}

// Values as integer weights for W V (kernels.rs `gemm_attn_wv`): output column o of dh = output o, over the tk
// time steps padded with zeros to a multiple of 64 (k), quantized per column and per 64 steps.
void dam_q8_values(const float *v, size_t nv, uint64_t stride, uint64_t col0, uint64_t tk, uint64_t dh, uint8_t *w,
                   size_t nw, float *s, size_t ns) {
    const uint64_t G = 64;
    uint64_t kp = (tk + G - 1) / G * G;
    uint64_t ng = kp / G;
    uint64_t np = (dh + 7) / 8;
    uint64_t pb = kp * 8;
    need(tk > 0 && dh > 0 && nv >= (tk - 1) * stride + col0 + dh && nw >= np * pb && ns >= np * ng * 8);
    if (kernel_path() == 2) {
        w_values(v, stride, col0, tk, dh, w, s);
        return;
    }
    float tile[8][64];
    int8_t qbuf[64];
    for (uint64_t jp = 0; jp < np; jp++) {
        uint64_t j0 = jp * 8;
        uint64_t cols = dh - j0 < 8 ? dh - j0 : 8;
        uint8_t *panel = w + jp * pb;
        for (uint64_t c = 0; c < ng; c++) {
            uint64_t t0 = c * G;
            uint64_t t1 = t0 + G < tk ? t0 + G : tk;
            uint64_t len = t1 - t0;
            for (uint64_t l = 0; l < len; l++) {
                const float *row = v + (t0 + l) * stride + col0 + j0;
                for (uint64_t o = 0; o < cols; o++) {
                    tile[o][l] = row[o];
                }
            }
            for (uint64_t o = 0; o < cols; o++) {
                for (uint64_t l = len; l < G; l++) {
                    tile[o][l] = 0.0f;
                }
                float max = absmax(tile[o], G);
                float inv = max > 0.0f ? 127.0f / max : 0.0f;
                s[(jp * ng + c) * 8 + o] = max / 127.0f;
                quant8(tile[o], inv, qbuf, G);
                for (uint64_t l = 0; l < G; l++) {
                    int hi = 0;
                    panel[place(0, o, t0 + l, &hi)] = (uint8_t)qbuf[l];
                }
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- f32 element-wise

static float f32_of_bits(uint32_t b) {
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

// 2^i * p for integral i (NEON: (i + 127) << 23 as float bits)
static inline float32x4_t pow2_mul(float32x4_t i, float32x4_t p) {
    return vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(i), vdupq_n_s32(127)), 23)), p);
}

// the fused exp2 polynomial of t (kernels.rs `swoosh_affine4` / `softmax_inplace`)
static inline float32x4_t exp2_poly(float32x4_t t) {
    float32x4_t i = vrndmq_f32(t);
    float32x4_t fr = vsubq_f32(t, i);
    float32x4_t p = vdupq_n_f32(0.001333355f);
    p = vfmaq_f32(vdupq_n_f32(0.009618129f), p, fr);
    p = vfmaq_f32(vdupq_n_f32(0.05550411f), p, fr);
    p = vfmaq_f32(vdupq_n_f32(0.2402265f), p, fr);
    p = vfmaq_f32(vdupq_n_f32(0.6931472f), p, fr);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, fr);
    return pow2_mul(i, p);
}

// a * softplus(b v - shift) - 0.08 v - c over x[from .. from + n], n a multiple of 16 (kernels.rs
// `swoosh_affine4`, its NEON part; the caller does the tail)
void dam_q8_swoosh(float *x, size_t nx, uint64_t from, uint64_t n, float a, float b, float shift, float c) {
    if (kernel_path() == 2) {
        // wasm: 4 values at a time (n a multiple of 4)
        need(n % 4 == 0 && from + n <= nx);
        for (uint64_t i = 0; i < n; i++) {
            x[from + i] = w_swoosh(x[from + i], a, b, shift, c);
        }
        return;
    }
    need(n % 16 == 0 && from + n <= nx);
    float32x4_t va = vdupq_n_f32(a), vb = vdupq_n_f32(b), vns = vdupq_n_f32(-shift), vnc = vdupq_n_f32(-c);
    float32x4_t v008 = vdupq_n_f32(0.08f), vz = vdupq_n_f32(0.0f), vn126 = vdupq_n_f32(-126.0f);
    float32x4_t vnl2e = vdupq_n_f32(-f32_of_bits(0x3fb8aa3b));
    static const float qk[7] = {0.03608452f, -0.09532249f, 0.16764785f, -0.24073076f, 0.33179826f, -0.49987406f, 0.9999964f};
    float *p = x + from;
    for (uint64_t i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(p + i);
        float32x4_t y = vfmaq_f32(vns, v, vb);
        float32x4_t t = vmaxq_f32(vmulq_f32(vabsq_f32(y), vnl2e), vn126);
        float32x4_t e = exp2_poly(t);
        float32x4_t q = vdupq_n_f32(-0.0064526126f);
        for (int k = 0; k < 7; k++) {
            q = vfmaq_f32(vdupq_n_f32(qk[k]), q, e);
        }
        float32x4_t sp = vfmaq_f32(vmaxq_f32(y, vz), e, q);
        vst1q_f32(p + i, vfmsq_f32(vfmaq_f32(vnc, va, sp), v008, v));
    }
}

// x[from .. from + n] = exp(x - max) (n a multiple of 16, the NEON part of kernels.rs `softmax_inplace`); returns
// their sum as its 16 lanes add up
float dam_q8_softmax_exp(float *x, size_t nx, uint64_t from, uint64_t n, float max) {
    if (kernel_path() == 2) {
        // wasm: 8 values at a time
        need(n % 8 == 0 && from + n <= nx);
        return w_softmax_exp(x + from, n, max);
    }
    need(n % 16 == 0 && from + n <= nx);
    float32x4_t vm = vdupq_n_f32(max), vl2e = vdupq_n_f32(f32_of_bits(0x3fb8aa3b)), vn126 = vdupq_n_f32(-126.0f);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float *p = x + from;
    for (uint64_t i = 0; i < n; i += 16) {
        float32x4_t e0 = exp2_poly(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(p + i), vm), vl2e), vn126));
        float32x4_t e1 = exp2_poly(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(p + i + 4), vm), vl2e), vn126));
        float32x4_t e2 = exp2_poly(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(p + i + 8), vm), vl2e), vn126));
        float32x4_t e3 = exp2_poly(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(p + i + 12), vm), vl2e), vn126));
        vst1q_f32(p + i, e0);
        vst1q_f32(p + i + 4, e1);
        vst1q_f32(p + i + 8, e2);
        vst1q_f32(p + i + 12, e3);
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
        s2 = vaddq_f32(s2, e2);
        s3 = vaddq_f32(s3, e3);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

// y[yo + i] += a[ao + i] * b[bo + i], i < n: a product, then a sum (never fused), as the scalar loop
void dam_q8_mul_add(float *y, size_t ny, uint64_t yo, const float *a, size_t na, uint64_t ao, const float *b,
                    size_t nb, uint64_t bo, uint64_t n) {
#pragma clang fp contract(off)
    need(yo + n <= ny && ao + n <= na && bo + n <= nb);
    float *py = y + yo;
    const float *pa = a + ao, *pb = b + bo;
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(py + i, vaddq_f32(vld1q_f32(py + i), vmulq_f32(vld1q_f32(pa + i), vld1q_f32(pb + i))));
        vst1q_f32(py + i + 4, vaddq_f32(vld1q_f32(py + i + 4), vmulq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(py + i, vaddq_f32(vld1q_f32(py + i), vmulq_f32(vld1q_f32(pa + i), vld1q_f32(pb + i))));
    }
    for (; i < n; i++) {
        py[i] = py[i] + pa[i] * pb[i];
    }
}

// y[yo + i] += s * b[bo + i], i < n (product, then sum)
void dam_q8_scale_add(float *y, size_t ny, uint64_t yo, float s, const float *b, size_t nb, uint64_t bo, uint64_t n) {
#pragma clang fp contract(off)
    need(yo + n <= ny && bo + n <= nb);
    float *py = y + yo;
    const float *pb = b + bo;
    float32x4_t vs = vdupq_n_f32(s);
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(py + i, vaddq_f32(vld1q_f32(py + i), vmulq_f32(vs, vld1q_f32(pb + i))));
    }
    for (; i < n; i++) {
        py[i] = py[i] + s * pb[i];
    }
}

// the largest of x[from .. to]
float dam_q8_max(const float *x, size_t nx, uint64_t from, uint64_t to) {
    need(from <= to && to <= nx);
    float m = -FLT_MAX;
    uint64_t i = from;
    if (to - from >= 4) {
        float32x4_t vm = vdupq_n_f32(-FLT_MAX);
        for (; i + 4 <= to; i += 4) {
            vm = vmaxq_f32(vm, vld1q_f32(x + i));
        }
        m = vmaxvq_f32(vm);
    }
    for (; i < to; i++) {
        if (x[i] > m) {
            m = x[i];
        }
    }
    return m;
}

// x[from .. to] *= s
void dam_q8_scale(float *x, size_t nx, uint64_t from, uint64_t to, float s) {
    need(from <= to && to <= nx);
    float32x4_t vs = vdupq_n_f32(s);
    uint64_t i = from;
    for (; i + 4 <= to; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
    for (; i < to; i++) {
        x[i] = x[i] * s;
    }
}

// ------------------------------------------------------------------------------------------------ f32 GEMM panel

// rows r0..r1 of x (k each) times one 16-wide panel (w[base..], k x 16, column c of step p at base + p*16 + c) into
// out columns j0..j0 + cols (row stride n): acc starts at init (the bias), acc = fma(x, w, acc) for p = 0..k
void dam_q8_panel(const float *x, size_t nx, uint64_t k, const float *w, size_t nw, uint64_t base, const float *init,
                   size_t ni, float *out, size_t nout, uint64_t n, uint64_t j0, uint64_t cols, uint64_t r0, uint64_t r1) {
    need(ni >= 16 && cols <= 16 && r1 * k <= nx && base + k * 16 <= nw && (r1 == 0 || (r1 - 1) * n + j0 + cols <= nout));
    if (kernel_path() == 2) {
        w_panel(x, k, w + base, init, out, n, j0, cols, r0, r1);
        return;
    }
    float32x4_t i0 = vld1q_f32(init), i1 = vld1q_f32(init + 4), i2 = vld1q_f32(init + 8), i3 = vld1q_f32(init + 12);
    const float *pw = w + base;
    float tmp[16];
    uint64_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        float32x4_t a[4][4];
        for (int q = 0; q < 4; q++) {
            a[q][0] = i0;
            a[q][1] = i1;
            a[q][2] = i2;
            a[q][3] = i3;
        }
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            const float *o = pw + p * 16;
            float32x4_t w0 = vld1q_f32(o), w1 = vld1q_f32(o + 4), w2 = vld1q_f32(o + 8), w3 = vld1q_f32(o + 12);
            for (int q = 0; q < 4; q++) {
                float32x4_t xv = vdupq_n_f32(xa[q * k + p]);
                a[q][0] = vfmaq_f32(a[q][0], xv, w0);
                a[q][1] = vfmaq_f32(a[q][1], xv, w1);
                a[q][2] = vfmaq_f32(a[q][2], xv, w2);
                a[q][3] = vfmaq_f32(a[q][3], xv, w3);
            }
        }
        for (int q = 0; q < 4; q++) {
            float *d = cols == 16 ? out + (r + q) * n + j0 : tmp;
            vst1q_f32(d, a[q][0]);
            vst1q_f32(d + 4, a[q][1]);
            vst1q_f32(d + 8, a[q][2]);
            vst1q_f32(d + 12, a[q][3]);
            if (cols != 16) {
                memcpy(out + (r + q) * n + j0, tmp, cols * sizeof(float));
            }
        }
    }
    for (; r < r1; r++) {
        float32x4_t a0 = i0, a1 = i1, a2 = i2, a3 = i3;
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            const float *o = pw + p * 16;
            float32x4_t xv = vdupq_n_f32(xa[p]);
            a0 = vfmaq_f32(a0, xv, vld1q_f32(o));
            a1 = vfmaq_f32(a1, xv, vld1q_f32(o + 4));
            a2 = vfmaq_f32(a2, xv, vld1q_f32(o + 8));
            a3 = vfmaq_f32(a3, xv, vld1q_f32(o + 12));
        }
        vst1q_f32(tmp, a0);
        vst1q_f32(tmp + 4, a1);
        vst1q_f32(tmp + 8, a2);
        vst1q_f32(tmp + 12, a3);
        memcpy(out + r * n + j0, tmp, cols * sizeof(float));
    }
}

// QuantF with few rows (kernels.rs `kernel_q8`): per column, sums of x * code from 0 over p = 0..k, then
// out = fma(sum, scale, bias); rows r0..r1 of x, one 16-wide panel (w[base..]), columns j0..j0 + cols of out
void dam_q8_panel_q8(const float *x, size_t nx, uint64_t k, const float *w, size_t nw, uint64_t base, const float *s,
                     size_t ns, uint64_t j0, const float *init, size_t ni, float *out, size_t nout, uint64_t n,
                     uint64_t cols, uint64_t r0, uint64_t r1) {
    need(ni >= 16 && cols <= 16 && j0 + 16 <= ns && r1 * k <= nx && base + k * 16 <= nw &&
         (r1 == 0 || (r1 - 1) * n + j0 + cols <= nout));
    if (kernel_path() == 2) {
        w_panel_q8(x, k, w + base, s, init, out, n, j0, cols, r0, r1);
        return;
    }
    float32x4_t s0 = vld1q_f32(s + j0), s1 = vld1q_f32(s + j0 + 4), s2 = vld1q_f32(s + j0 + 8), s3 = vld1q_f32(s + j0 + 12);
    float32x4_t i0 = vld1q_f32(init), i1 = vld1q_f32(init + 4), i2 = vld1q_f32(init + 8), i3 = vld1q_f32(init + 12);
    const float *pw = w + base;
    float tmp[16];
    uint64_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z;
        const float *xa = x + r * k, *xb = xa + k;
        for (uint64_t p = 0; p < k; p++) {
            const float *o = pw + p * 16;
            float32x4_t w0 = vld1q_f32(o), w1 = vld1q_f32(o + 4), w2 = vld1q_f32(o + 8), w3 = vld1q_f32(o + 12);
            float32x4_t va = vdupq_n_f32(xa[p]), vb = vdupq_n_f32(xb[p]);
            a0 = vfmaq_f32(a0, va, w0);
            a1 = vfmaq_f32(a1, va, w1);
            a2 = vfmaq_f32(a2, va, w2);
            a3 = vfmaq_f32(a3, va, w3);
            b0 = vfmaq_f32(b0, vb, w0);
            b1 = vfmaq_f32(b1, vb, w1);
            b2 = vfmaq_f32(b2, vb, w2);
            b3 = vfmaq_f32(b3, vb, w3);
        }
        vst1q_f32(tmp, vfmaq_f32(i0, a0, s0));
        vst1q_f32(tmp + 4, vfmaq_f32(i1, a1, s1));
        vst1q_f32(tmp + 8, vfmaq_f32(i2, a2, s2));
        vst1q_f32(tmp + 12, vfmaq_f32(i3, a3, s3));
        memcpy(out + r * n + j0, tmp, cols * sizeof(float));
        vst1q_f32(tmp, vfmaq_f32(i0, b0, s0));
        vst1q_f32(tmp + 4, vfmaq_f32(i1, b1, s1));
        vst1q_f32(tmp + 8, vfmaq_f32(i2, b2, s2));
        vst1q_f32(tmp + 12, vfmaq_f32(i3, b3, s3));
        memcpy(out + (r + 1) * n + j0, tmp, cols * sizeof(float));
    }
    for (; r < r1; r++) {
        float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t a0 = z, a1 = z, a2 = z, a3 = z;
        const float *xa = x + r * k;
        for (uint64_t p = 0; p < k; p++) {
            const float *o = pw + p * 16;
            float32x4_t va = vdupq_n_f32(xa[p]);
            a0 = vfmaq_f32(a0, va, vld1q_f32(o));
            a1 = vfmaq_f32(a1, va, vld1q_f32(o + 4));
            a2 = vfmaq_f32(a2, va, vld1q_f32(o + 8));
            a3 = vfmaq_f32(a3, va, vld1q_f32(o + 12));
        }
        vst1q_f32(tmp, vfmaq_f32(i0, a0, s0));
        vst1q_f32(tmp + 4, vfmaq_f32(i1, a1, s1));
        vst1q_f32(tmp + 8, vfmaq_f32(i2, a2, s2));
        vst1q_f32(tmp + 12, vfmaq_f32(i3, a3, s3));
        memcpy(out + r * n + j0, tmp, cols * sizeof(float));
    }
}

// ------------------------------------------------------------------------------------------------ speaker stage

// CAM++'s products, convolutions and BatchNorm + ReLU under the wasm arithmetic (src/cpu/spk.h), on one thread.
static void spk_need_gemm(uint64_t rows, uint64_t k, size_t nw, uint64_t n, size_t nb, size_t nr, size_t nout, int32_t act) {
    need(nw >= ((n + 15) / 16) * k * 16 && (nb == 0 || nb >= n) && (nr == 0 || nr >= rows * n) && nout >= rows * n &&
         (act == 0 || act == 1) && kernel_path() == 2);
}

void dam_q8_linear(const float *x, size_t nx, uint64_t m, uint64_t k, const float *w, size_t nw, uint64_t n,
                   const float *bias, size_t nb, int32_t act, float *out, size_t nout) {
    need(nx >= m * k);
    spk_need_gemm(m, k, nw, n, nb, 0, nout, act);
    s_rows g = {0, x, k, k, 1, 0, 0, 0, 0, 0, 0};
    s_gemm_part(&g, w, n, bias, nb, NULL, act, out, 0, m, 0, (n + 15) / 16);
}

void dam_q8_conv2d(const float *x, size_t nx, uint64_t f, uint64_t t, uint64_t c, uint64_t sf, uint64_t taps,
                   const float *w, size_t nw, uint64_t n, const float *bias, size_t nb, const float *res, size_t nr,
                   int32_t act, float *out, size_t nout) {
    need((taps == 9 || taps == 1) && sf >= 1 && f >= 1 && c <= 1024 && nx >= f * t * c);
    uint64_t rows = ((f - 1) / sf + 1) * t;
    spk_need_gemm(rows, taps * c, nw, n, nb, nr, nout, act);
    s_rows g = {1, x, taps * c, c, taps, f, t, sf, 0, 0, 0};
    s_gemm_part(&g, w, n, bias, nb, nr ? res : NULL, act, out, 0, rows, 0, (n + 15) / 16);
}

void dam_q8_conv1d(const float *x, size_t nx, uint64_t t, uint64_t c, uint64_t taps, uint64_t d, uint64_t pad,
                   uint64_t st, const float *w, size_t nw, uint64_t n, const float *bias, size_t nb, int32_t act,
                   float *out, size_t nout) {
    need(st >= 1 && taps >= 1 && c <= 1024 && t + 2 * pad > d * (taps - 1) && nx >= t * c);
    uint64_t rows = (t + 2 * pad - d * (taps - 1) - 1) / st + 1;
    spk_need_gemm(rows, taps * c, nw, n, nb, 0, nout, act);
    s_rows g = {2, x, taps * c, c, taps, 0, t, 0, d, pad, st};
    s_gemm_part(&g, w, n, bias, nb, NULL, act, out, 0, rows, 0, (n + 15) / 16);
}

void dam_q8_bn_relu(const float *x, size_t nx, uint64_t rows, uint64_t stride, uint64_t c, const float *s, size_t ns,
                    const float *b, size_t nb, float *out, size_t nout) {
    need(c <= stride && (rows == 0 || nx >= (rows - 1) * stride + c) && ns >= c && nb >= c && nout >= rows * c);
    s_bn_relu(x, stride, c, s, b, out, 0, rows);
}

// ------------------------------------------------------------------------------------------------ libm

// The C maths functions for dam.num.Libm: this Mac's libm (TinyASR on ARM), or under the wasm arithmetic the ones
// TinyASR gets on WebAssembly (src/cpu/rlibm.h). Android has bionic's libm, whose last bits differ from the Mac's
// now and then (a comma or a word in a few hundred); TINYDAM_LIBM=portable takes rlibm.h's functions on any
// machine, and then the Mac and a phone give the same bits. A Rust sin_cos of one f64 is one __sincos_stret call on macOS, a
// sin and a cos on wasm (and on Android, with bionic's libm).
typedef struct {
    double s;
    double c;
} dam_sincos;

static int portable_libm(void) {
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("TINYDAM_LIBM");
        env = e != NULL && strcmp(e, "portable") == 0;
    }
    return kernel_path() == 2 || env;
}

float dam_libm_logf(float x) {
    return portable_libm() ? rl_logf(x) : logf(x);
}
float dam_libm_atanf(float x) {
    return portable_libm() ? rl_atanf(x) : atanf(x);
}
float dam_libm_cosf(float x) {
    return portable_libm() ? rl_cosf(x) : cosf(x);
}
float dam_libm_sinf(float x) {
    return portable_libm() ? rl_sinf(x) : sinf(x);
}
double dam_libm_log(double x) {
    return portable_libm() ? rl_log(x) : log(x);
}
double dam_libm_cos(double x) {
    return portable_libm() ? rl_cos(x) : cos(x);
}
double dam_libm_pow(double x, double y) {
    return portable_libm() ? rl_pow(x, y) : pow(x, y);
}
dam_sincos dam_libm_sincos(double x) {
    dam_sincos r;
    if (portable_libm()) {
        r.s = rl_sin(x);
        r.c = rl_cos(x);
    } else {
#if defined(__APPLE__)
        struct __double2 v = __sincos_stret(x);
        r.s = v.__sinval;
        r.c = v.__cosval;
#else
        r.s = sin(x);
        r.c = cos(x);
#endif
    }
    return r;
}
