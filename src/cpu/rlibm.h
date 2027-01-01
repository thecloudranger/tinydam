// tinydam: the C maths functions TinyASR gets on WebAssembly. TinyASR calls them through Rust's f32 / f64 methods;
// on wasm32-unknown-unknown those come from Rust's `libm` crate (in compiler-builtins), a port of FreeBSD's msun
// (fdlibm). These are the same algorithms, operation for operation, so the results are the same bits: logf, atanf,
// sinf, cosf (argument reduction for |x| < 2^28 pi/2), log, sin, cos (|x| < 2^20 pi/2) and pow. tinydam's arguments
// are all small; a larger one stops the program (the large-argument reduction is not ported).
//
// Derived from FreeBSD /usr/src/lib/msun/src/{e_logf,s_atanf,k_sinf,k_cosf,e_rem_pio2f,s_sinf,s_cosf,e_log,k_sin,
// k_cos,e_rem_pio2,s_sin,s_cos,e_pow}.c, as ported in Rust's libm 0.2.16 (MIT):
//
//   Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunPro, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is
//   preserved.
//   Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com. Optimized and debugged by Bruce D.
//   Evans.
//
// Every operation is rounded on its own (fp contract off), as Rust never fuses.

#ifndef TINYDAM_RLIBM_H
#define TINYDAM_RLIBM_H

#include <stdint.h>

#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

static inline uint32_t rl_bits32(float x) {
    union { float f; uint32_t u; } v = {x};
    return v.u;
}
static inline float rl_f32(uint32_t u) {
    union { uint32_t u; float f; } v = {u};
    return v.f;
}
static inline uint64_t rl_bits64(double x) {
    union { double f; uint64_t u; } v = {x};
    return v.u;
}
static inline double rl_f64(uint64_t u) {
    union { uint64_t u; double f; } v = {u};
    return v.f;
}
static inline double rl_set_low(double x, uint32_t lo) {
    return rl_f64((rl_bits64(x) & 0xffffffff00000000ull) | lo);
}
static inline double rl_set_high(double x, uint32_t hi) {
    return rl_f64((rl_bits64(x) & 0xffffffffull) | ((uint64_t)hi << 32));
}
static inline uint32_t rl_high(double x) {
    return (uint32_t)(rl_bits64(x) >> 32);
}

static inline float rl_logf(float x) {
    const float LN2_HI = 6.9313812256e-01f, LN2_LO = 9.0580006145e-06f;
    const float LG1 = 0.66666662693f, LG2 = 0.40000972152f, LG3 = 0.28498786688f, LG4 = 0.24279078841f;
    uint32_t ix = rl_bits32(x);
    int32_t k = 0;
    if (ix < 0x00800000u || (ix >> 31) != 0) {
        if ((ix << 1) == 0) {
            return -1.0f / (x * x);
        }
        if ((ix >> 31) != 0) {
            return (x - x) / 0.0f;
        }
        k -= 25;
        x *= rl_f32(0x4c000000u);
        ix = rl_bits32(x);
    } else if (ix >= 0x7f800000u) {
        return x;
    } else if (ix == 0x3f800000u) {
        return 0.0f;
    }
    ix += 0x3f800000u - 0x3f3504f3u;
    k += (int32_t)(ix >> 23) - 0x7f;
    ix = (ix & 0x007fffffu) + 0x3f3504f3u;
    x = rl_f32(ix);
    float f = x - 1.0f;
    float s = f / (2.0f + f);
    float z = s * s;
    float w = z * z;
    float t1 = w * (LG2 + w * LG4);
    float t2 = z * (LG1 + w * LG3);
    float r = t2 + t1;
    float hfsq = 0.5f * f * f;
    float dk = (float)k;
    return s * (hfsq + r) + dk * LN2_LO - hfsq + f + dk * LN2_HI;
}

static inline float rl_atanf(float x) {
    static const float HI[4] = {4.6364760399e-01f, 7.8539812565e-01f, 9.8279368877e-01f, 1.5707962513e+00f};
    static const float LO[4] = {5.0121582440e-09f, 3.7748947079e-08f, 3.4473217170e-08f, 7.5497894159e-08f};
    static const float AT[5] = {3.3333328366e-01f, -1.9999158382e-01f, 1.4253635705e-01f, -1.0648017377e-01f,
                                6.1687607318e-02f};
    uint32_t ix = rl_bits32(x);
    int sign = (ix >> 31) != 0;
    ix &= 0x7fffffffu;
    if (ix >= 0x4c800000u) {
        if (x != x) {
            return x;
        }
        float z = HI[3] + rl_f32(0x03800000u);
        return sign ? -z : z;
    }
    int id;
    if (ix < 0x3ee00000u) {
        if (ix < 0x39800000u) {
            return x;
        }
        id = -1;
    } else {
        x = rl_f32(rl_bits32(x) & 0x7fffffffu);
        if (ix < 0x3f980000u) {
            if (ix < 0x3f300000u) {
                x = (2.0f * x - 1.0f) / (2.0f + x);
                id = 0;
            } else {
                x = (x - 1.0f) / (x + 1.0f);
                id = 1;
            }
        } else if (ix < 0x401c0000u) {
            x = (x - 1.5f) / (1.0f + 1.5f * x);
            id = 2;
        } else {
            x = -1.0f / x;
            id = 3;
        }
    }
    float z = x * x;
    float w = z * z;
    float s1 = z * (AT[0] + w * (AT[2] + w * AT[4]));
    float s2 = w * (AT[1] + w * AT[3]);
    if (id < 0) {
        return x - x * (s1 + s2);
    }
    float r = HI[id] - ((x * (s1 + s2) - LO[id]) - x);
    return sign ? -r : r;
}

static inline float rl_k_sinf(double x) {
    const double S1 = -0.166666666416265235595, S2 = 0.0083333293858894631756, S3 = -0.000198393348360966317347,
                 S4 = 0.0000027183114939898219064;
    double z = x * x;
    double w = z * z;
    double r = S3 + z * S4;
    double s = z * x;
    return (float)((x + s * (S1 + z * S2)) + s * w * r);
}

static inline float rl_k_cosf(double x) {
    const double C0 = -0.499999997251031003120, C1 = 0.0416666233237390631894, C2 = -0.00138867637746099294692,
                 C3 = 0.0000243904487962774090654;
    double z = x * x;
    double w = z * z;
    double r = C2 + z * C3;
    return (float)(((1.0 + z * C0) + w * C1) + (w * z) * r);
}

static inline int32_t rl_rem_pio2f(float x, double *y) {
    const double TOINT = 1.5 / 2.220446049250313080847e-16;
    const double INV_PIO2 = 6.36619772367581382433e-01, PIO2_1 = 1.57079631090164184570e+00,
                 PIO2_1T = 1.58932547735281966916e-08;
    double x64 = (double)x;
    uint32_t ix = rl_bits32(x) & 0x7fffffffu;
    if (ix >= 0x7f800000u) {
        *y = x64 - x64;
        return 0;
    }
    if (ix >= 0x4dc90fdbu) {
        __builtin_trap();
    }
    volatile double tmp = x64 * INV_PIO2 + TOINT;
    double fn = tmp - TOINT;
    *y = x64 - fn * PIO2_1 - fn * PIO2_1T;
    return (int32_t)fn;
}

#define RL_PIO2 1.57079632679489661923132169163975144

static inline float rl_sinf(float x) {
    const double S1P = 1.0 * RL_PIO2, S2P = 2.0 * RL_PIO2, S3P = 3.0 * RL_PIO2, S4P = 4.0 * RL_PIO2;
    double x64 = (double)x;
    uint32_t ix = rl_bits32(x);
    int sign = (ix >> 31) != 0;
    ix &= 0x7fffffffu;
    if (ix <= 0x3f490fdau) {
        if (ix < 0x39800000u) {
            return x;
        }
        return rl_k_sinf(x64);
    }
    if (ix <= 0x407b53d1u) {
        if (ix <= 0x4016cbe3u) {
            return sign ? -rl_k_cosf(x64 + S1P) : rl_k_cosf(x64 - S1P);
        }
        return rl_k_sinf(sign ? -(x64 + S2P) : -(x64 - S2P));
    }
    if (ix <= 0x40e231d5u) {
        if (ix <= 0x40afeddfu) {
            return sign ? rl_k_cosf(x64 + S3P) : -rl_k_cosf(x64 - S3P);
        }
        return rl_k_sinf(sign ? x64 + S4P : x64 - S4P);
    }
    if (ix >= 0x7f800000u) {
        return x - x;
    }
    double y;
    int32_t n = rl_rem_pio2f(x, &y);
    switch (n & 3) {
    case 0:
        return rl_k_sinf(y);
    case 1:
        return rl_k_cosf(y);
    case 2:
        return rl_k_sinf(-y);
    default:
        return -rl_k_cosf(y);
    }
}

static inline float rl_cosf(float x) {
    const double C1P = 1.0 * RL_PIO2, C2P = 2.0 * RL_PIO2, C3P = 3.0 * RL_PIO2, C4P = 4.0 * RL_PIO2;
    double x64 = (double)x;
    uint32_t ix = rl_bits32(x);
    int sign = (ix >> 31) != 0;
    ix &= 0x7fffffffu;
    if (ix <= 0x3f490fdau) {
        if (ix < 0x39800000u) {
            return 1.0f;
        }
        return rl_k_cosf(x64);
    }
    if (ix <= 0x407b53d1u) {
        if (ix > 0x4016cbe3u) {
            return -rl_k_cosf(sign ? x64 + C2P : x64 - C2P);
        } else if (sign) {
            return rl_k_sinf(x64 + C1P);
        } else {
            return rl_k_sinf(C1P - x64);
        }
    }
    if (ix <= 0x40e231d5u) {
        if (ix > 0x40afeddfu) {
            return rl_k_cosf(sign ? x64 + C4P : x64 - C4P);
        } else if (sign) {
            return rl_k_sinf(-x64 - C3P);
        } else {
            return rl_k_sinf(x64 - C3P);
        }
    }
    if (ix >= 0x7f800000u) {
        return x - x;
    }
    double y;
    int32_t n = rl_rem_pio2f(x, &y);
    switch (n & 3) {
    case 0:
        return rl_k_cosf(y);
    case 1:
        return rl_k_sinf(-y);
    case 2:
        return -rl_k_cosf(y);
    default:
        return rl_k_sinf(y);
    }
}

static inline double rl_log(double x) {
    const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10;
    const double LG1 = 6.666666666666735130e-01, LG2 = 3.999999999940941908e-01, LG3 = 2.857142874366239149e-01,
                 LG4 = 2.222219843214978396e-01, LG5 = 1.818357216161805012e-01, LG6 = 1.531383769920937332e-01,
                 LG7 = 1.479819860511658591e-01;
    uint64_t ui = rl_bits64(x);
    uint32_t hx = (uint32_t)(ui >> 32);
    int32_t k = 0;
    if (hx < 0x00100000u || (hx >> 31) != 0) {
        if ((ui << 1) == 0) {
            return -1.0 / (x * x);
        }
        if ((hx >> 31) != 0) {
            return (x - x) / 0.0;
        }
        k -= 54;
        x *= rl_f64(0x4350000000000000ull);
        ui = rl_bits64(x);
        hx = (uint32_t)(ui >> 32);
    } else if (hx >= 0x7ff00000u) {
        return x;
    } else if (hx == 0x3ff00000u && (ui << 32) == 0) {
        return 0.0;
    }
    hx += 0x3ff00000u - 0x3fe6a09eu;
    k += (int32_t)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
    ui = ((uint64_t)hx << 32) | (ui & 0xffffffffull);
    x = rl_f64(ui);
    double f = x - 1.0;
    double hfsq = 0.5 * f * f;
    double s = f / (2.0 + f);
    double z = s * s;
    double w = z * z;
    double t1 = w * (LG2 + w * (LG4 + w * LG6));
    double t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    double r = t2 + t1;
    double dk = (double)k;
    return s * (hfsq + r) + dk * LN2_LO - hfsq + f + dk * LN2_HI;
}

static inline double rl_k_sin(double x, double y, int iy) {
    const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
                 S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
    double z = x * x;
    double w = z * z;
    double r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    double v = z * x;
    if (iy == 0) {
        return x + v * (S1 + z * r);
    }
    return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}

static inline double rl_k_cos(double x, double y) {
    const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
                 C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
    double z = x * x;
    double w = z * z;
    double r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    double hz = 0.5 * z;
    double ww = 1.0 - hz;
    return ww + (((1.0 - ww) - hz) + (z * r - x * y));
}

static inline int32_t rl_rem_pio2_medium(double x, uint32_t ix, double *y0, double *y1) {
    const double TO_INT = 1.5 / 2.2204460492503131e-16, INV_PIO2 = 6.36619772367581382433e-01;
    const double PIO2_1 = 1.57079632673412561417e+00, PIO2_1T = 6.07710050650619224932e-11,
                 PIO2_2 = 6.07710050630396597660e-11, PIO2_2T = 2.02226624879595063154e-21,
                 PIO2_3 = 2.02226624871116645580e-21, PIO2_3T = 8.47842766036889956997e-32;
    volatile double tmp = x * INV_PIO2 + TO_INT;
    double fn = tmp - TO_INT;
    int32_t n = (int32_t)fn;
    double r = x - fn * PIO2_1;
    double w = fn * PIO2_1T;
    double y = r - w;
    int32_t ey = (int32_t)(rl_bits64(y) >> 52) & 0x7ff;
    int32_t ex = (int32_t)(ix >> 20);
    if (ex - ey > 16) {
        double t = r;
        w = fn * PIO2_2;
        r = t - w;
        w = fn * PIO2_2T - ((t - r) - w);
        y = r - w;
        ey = (int32_t)(rl_bits64(y) >> 52) & 0x7ff;
        if (ex - ey > 49) {
            t = r;
            w = fn * PIO2_3;
            r = t - w;
            w = fn * PIO2_3T - ((t - r) - w);
            y = r - w;
        }
    }
    *y0 = y;
    *y1 = (r - y) - w;
    return n;
}

static inline int32_t rl_rem_pio2(double x, double *y0, double *y1) {
    const double PIO2_1 = 1.57079632673412561417e+00, PIO2_1T = 6.07710050650619224932e-11;
    int sign = (int)(rl_bits64(x) >> 63);
    uint32_t ix = (uint32_t)(rl_bits64(x) >> 32) & 0x7fffffffu;
    if (ix <= 0x400f6a7au) {
        if ((ix & 0xfffffu) == 0x921fbu) {
            return rl_rem_pio2_medium(x, ix, y0, y1);
        }
        if (ix <= 0x4002d97cu) {
            if (sign == 0) {
                double z = x - PIO2_1;
                *y0 = z - PIO2_1T;
                *y1 = (z - *y0) - PIO2_1T;
                return 1;
            }
            double z = x + PIO2_1;
            *y0 = z + PIO2_1T;
            *y1 = (z - *y0) + PIO2_1T;
            return -1;
        }
        if (sign == 0) {
            double z = x - 2.0 * PIO2_1;
            *y0 = z - 2.0 * PIO2_1T;
            *y1 = (z - *y0) - 2.0 * PIO2_1T;
            return 2;
        }
        double z = x + 2.0 * PIO2_1;
        *y0 = z + 2.0 * PIO2_1T;
        *y1 = (z - *y0) + 2.0 * PIO2_1T;
        return -2;
    }
    if (ix <= 0x401c463bu) {
        if (ix <= 0x4015fdbcu) {
            if (ix == 0x4012d97cu) {
                return rl_rem_pio2_medium(x, ix, y0, y1);
            }
            if (sign == 0) {
                double z = x - 3.0 * PIO2_1;
                *y0 = z - 3.0 * PIO2_1T;
                *y1 = (z - *y0) - 3.0 * PIO2_1T;
                return 3;
            }
            double z = x + 3.0 * PIO2_1;
            *y0 = z + 3.0 * PIO2_1T;
            *y1 = (z - *y0) + 3.0 * PIO2_1T;
            return -3;
        }
        if (ix == 0x401921fbu) {
            return rl_rem_pio2_medium(x, ix, y0, y1);
        }
        if (sign == 0) {
            double z = x - 4.0 * PIO2_1;
            *y0 = z - 4.0 * PIO2_1T;
            *y1 = (z - *y0) - 4.0 * PIO2_1T;
            return 4;
        }
        double z = x + 4.0 * PIO2_1;
        *y0 = z + 4.0 * PIO2_1T;
        *y1 = (z - *y0) + 4.0 * PIO2_1T;
        return -4;
    }
    if (ix < 0x413921fbu) {
        return rl_rem_pio2_medium(x, ix, y0, y1);
    }
    if (ix >= 0x7ff00000u) {
        *y0 = x - x;
        *y1 = *y0;
        return 0;
    }
    __builtin_trap();
}

static inline double rl_sin(double x) {
    uint32_t ix = (uint32_t)(rl_bits64(x) >> 32) & 0x7fffffffu;
    if (ix <= 0x3fe921fbu) {
        if (ix < 0x3e500000u) {
            return x;
        }
        return rl_k_sin(x, 0.0, 0);
    }
    if (ix >= 0x7ff00000u) {
        return x - x;
    }
    double y0, y1;
    int32_t n = rl_rem_pio2(x, &y0, &y1);
    switch (n & 3) {
    case 0:
        return rl_k_sin(y0, y1, 1);
    case 1:
        return rl_k_cos(y0, y1);
    case 2:
        return -rl_k_sin(y0, y1, 1);
    default:
        return -rl_k_cos(y0, y1);
    }
}

static inline double rl_cos(double x) {
    uint32_t ix = (uint32_t)(rl_bits64(x) >> 32) & 0x7fffffffu;
    if (ix <= 0x3fe921fbu) {
        if (ix < 0x3e46a09eu) {
            if ((int32_t)x == 0) {
                return 1.0;
            }
        }
        return rl_k_cos(x, 0.0);
    }
    if (ix >= 0x7ff00000u) {
        return x - x;
    }
    double y0, y1;
    int32_t n = rl_rem_pio2(x, &y0, &y1);
    switch (n & 3) {
    case 0:
        return rl_k_cos(y0, y1);
    case 1:
        return -rl_k_sin(y0, y1, 1);
    case 2:
        return -rl_k_cos(y0, y1);
    default:
        return rl_k_sin(y0, y1, 1);
    }
}

static inline double rl_scalbn(double x, int32_t n) {
    const double X1P1023 = rl_f64(0x7fe0000000000000ull), X1P_1022 = rl_f64(0x0010000000000000ull),
                 X1P53 = rl_f64(0x4340000000000000ull);
    double y = x;
    if (n > 1023) {
        y *= X1P1023;
        n -= 1023;
        if (n > 1023) {
            y *= X1P1023;
            n -= 1023;
            if (n > 1023) {
                n = 1023;
            }
        }
    } else if (n < -1022) {
        y *= X1P_1022 * X1P53;
        n += 1022 - 53;
        if (n < -1022) {
            y *= X1P_1022 * X1P53;
            n += 1022 - 53;
            if (n < -1022) {
                n = -1022;
            }
        }
    }
    return y * rl_f64((uint64_t)(0x3ff + n) << 52);
}

static inline double rl_pow(double x, double y) {
    static const double BP[2] = {1.0, 1.5}, DP_H[2] = {0.0, 5.84962487220764160156e-01},
                        DP_L[2] = {0.0, 1.35003920212974897128e-08};
    const double TWO53 = 9007199254740992.0, HUGE_ = 1.0e300, TINY = 1.0e-300;
    const double L1 = 5.99999999999994648725e-01, L2 = 4.28571428578550184252e-01, L3 = 3.33333329818377432918e-01,
                 L4 = 2.72728123808534006489e-01, L5 = 2.30660745775561754067e-01, L6 = 2.06975017800338417784e-01;
    const double P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
                 P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
    const double LG2 = 6.93147180559945286227e-01, LG2_H = 6.93147182464599609375e-01,
                 LG2_L = -1.90465429995776804525e-09, OVT = 8.0085662595372944372e-017;
    const double CP = 9.61796693925975554329e-01, CP_H = 9.61796700954437255859e-01,
                 CP_L = -7.02846165095275826516e-09;
    const double IVLN2 = 1.44269504088896338700e+00, IVLN2_H = 1.44269502162933349609e+00,
                 IVLN2_L = 1.92596299112661746887e-08;
    double t1, t2;
    int32_t hx = (int32_t)(rl_bits64(x) >> 32), hy = (int32_t)(rl_bits64(y) >> 32);
    uint32_t lx = (uint32_t)rl_bits64(x), ly = (uint32_t)rl_bits64(y);
    int32_t ix = hx & 0x7fffffff, iy = hy & 0x7fffffff;
    if (((uint32_t)iy | ly) == 0) {
        return 1.0;
    }
    if (hx == 0x3ff00000 && lx == 0) {
        return 1.0;
    }
    if (ix > 0x7ff00000 || (ix == 0x7ff00000 && lx != 0) || iy > 0x7ff00000 || (iy == 0x7ff00000 && ly != 0)) {
        return x + y;
    }
    int32_t yisint = 0, k, j;
    if (hx < 0) {
        if (iy >= 0x43400000) {
            yisint = 2;
        } else if (iy >= 0x3ff00000) {
            k = (iy >> 20) - 0x3ff;
            if (k > 20) {
                j = (int32_t)(ly >> (52 - k));
                if ((int32_t)((uint32_t)j << (52 - k)) == (int32_t)ly) {
                    yisint = 2 - (j & 1);
                }
            } else if (ly == 0) {
                j = iy >> (20 - k);
                if ((int32_t)((uint32_t)j << (20 - k)) == iy) {
                    yisint = 2 - (j & 1);
                }
            }
        }
    }
    if (ly == 0) {
        if (iy == 0x7ff00000) {
            if (((ix - 0x3ff00000) | (int32_t)lx) == 0) {
                return 1.0;
            } else if (ix >= 0x3ff00000) {
                return hy >= 0 ? y : 0.0;
            } else {
                return hy >= 0 ? 0.0 : -y;
            }
        }
        if (iy == 0x3ff00000) {
            return hy >= 0 ? x : 1.0 / x;
        }
        if (hy == 0x40000000) {
            return x * x;
        }
        if (hy == 0x3fe00000 && hx >= 0) {
            return __builtin_sqrt(x);
        }
    }
    double ax = rl_f64(rl_bits64(x) & 0x7fffffffffffffffull);
    if (lx == 0) {
        if (ix == 0x7ff00000 || ix == 0 || ix == 0x3ff00000) {
            double z = ax;
            if (hy < 0) {
                z = 1.0 / z;
            }
            if (hx < 0) {
                if (((ix - 0x3ff00000) | yisint) == 0) {
                    z = (z - z) / (z - z);
                } else if (yisint == 1) {
                    z = -z;
                }
            }
            return z;
        }
    }
    double s = 1.0;
    if (hx < 0) {
        if (yisint == 0) {
            return (x - x) / (x - x);
        }
        if (yisint == 1) {
            s = -1.0;
        }
    }
    if (iy > 0x41e00000) {
        if (iy > 0x43f00000) {
            if (ix <= 0x3fefffff) {
                return hy < 0 ? HUGE_ * HUGE_ : TINY * TINY;
            }
            if (ix >= 0x3ff00000) {
                return hy > 0 ? HUGE_ * HUGE_ : TINY * TINY;
            }
        }
        if (ix < 0x3fefffff) {
            return hy < 0 ? s * HUGE_ * HUGE_ : s * TINY * TINY;
        }
        if (ix > 0x3ff00000) {
            return hy > 0 ? s * HUGE_ * HUGE_ : s * TINY * TINY;
        }
        double t = ax - 1.0;
        double w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25));
        double u = IVLN2_H * t;
        double v = t * IVLN2_L - w * IVLN2;
        t1 = rl_set_low(u + v, 0);
        t2 = v - (t1 - u);
    } else {
        int32_t n = 0;
        if (ix < 0x00100000) {
            ax *= TWO53;
            n -= 53;
            ix = (int32_t)rl_high(ax);
        }
        n += (ix >> 20) - 0x3ff;
        j = ix & 0x000fffff;
        int32_t kk;
        ix = j | 0x3ff00000;
        if (j <= 0x3988E) {
            kk = 0;
        } else if (j < 0xBB67A) {
            kk = 1;
        } else {
            kk = 0;
            n += 1;
            ix -= 0x00100000;
        }
        ax = rl_set_high(ax, (uint32_t)ix);
        double u = ax - BP[kk];
        double v = 1.0 / (ax + BP[kk]);
        double ss = u * v;
        double s_h = rl_set_low(ss, 0);
        double t_h = rl_set_high(0.0, (((uint32_t)ix >> 1) | 0x20000000u) + 0x00080000u + ((uint32_t)kk << 18));
        double t_l = ax - (t_h - BP[kk]);
        double s_l = v * ((u - s_h * t_h) - s_h * t_l);
        double s2 = ss * ss;
        double r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
        r += s_l * (s_h + ss);
        s2 = s_h * s_h;
        t_h = rl_set_low(3.0 + s2 + r, 0);
        t_l = r - ((t_h - 3.0) - s2);
        u = s_h * t_h;
        v = s_l * t_h + t_l * ss;
        double p_h = rl_set_low(u + v, 0);
        double p_l = v - (p_h - u);
        double z_h = CP_H * p_h;
        double z_l = CP_L * p_h + p_l * CP + DP_L[kk];
        double t = (double)n;
        t1 = rl_set_low(((z_h + z_l) + DP_H[kk]) + t, 0);
        t2 = z_l - (((t1 - t) - DP_H[kk]) - z_h);
    }
    double y1 = rl_set_low(y, 0);
    double p_l = (y - y1) * t1 + y * t2;
    double p_h = y1 * t1;
    double z = p_l + p_h;
    j = (int32_t)(rl_bits64(z) >> 32);
    int32_t i = (int32_t)rl_bits64(z);
    if (j >= 0x40900000) {
        if (((j - 0x40900000) | i) != 0) {
            return s * HUGE_ * HUGE_;
        }
        if (p_l + OVT > z - p_h) {
            return s * HUGE_ * HUGE_;
        }
    } else if ((j & 0x7fffffff) >= 0x4090cc00) {
        if ((((uint32_t)j - 0xc090cc00u) | (uint32_t)i) != 0) {
            return s * TINY * TINY;
        }
        if (p_l <= z - p_h) {
            return s * TINY * TINY;
        }
    }
    i = j & 0x7fffffff;
    k = (i >> 20) - 0x3ff;
    int32_t n = 0;
    if (i > 0x3fe00000) {
        n = j + (0x00100000 >> (k + 1));
        k = ((n & 0x7fffffff) >> 20) - 0x3ff;
        double t = rl_set_high(0.0, (uint32_t)(n & ~(0x000fffff >> k)));
        n = ((n & 0x000fffff) | 0x00100000) >> (20 - k);
        if (j < 0) {
            n = -n;
        }
        p_h -= t;
    }
    double t = rl_set_low(p_l + p_h, 0);
    double u = t * LG2_H;
    double v = (p_l - (t - p_h)) * LG2 + t * LG2_L;
    z = u + v;
    double w = v - (z - u);
    t = z * z;
    t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    double r = (z * t1) / (t1 - 2.0) - (w + z * w);
    z = 1.0 - (r - z);
    j = (int32_t)rl_high(z);
    j += (int32_t)((uint32_t)n << 20);
    if ((j >> 20) <= 0) {
        z = rl_scalbn(z, n);
    } else {
        z = rl_set_high(z, (uint32_t)j);
    }
    return s * z;
}

#endif
