// tinydam's Metal kernels: the encoder's arithmetic in the order tinydam's CPU path (and TinyASR's f32 kernels on
// 64-bit ARM) does it, so results match bit for bit. Compiled at start-up with fast math off and no contraction:
// every a * b + c below is two roundings unless written fma().
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

constant float LOG2_E = as_type<float>(0x3fb8aa3bu);
constant float LN_2 = as_type<float>(0x3f317218u);

static inline float maxf(float a, float b) { return a > b ? a : b; }

// kernels.rs `exp`: degree-5 polynomial, plain multiplies and adds
static inline float d_exp(float x) {
    float t0 = x * LOG2_E;
    float t = t0 < -126.0f ? -126.0f : (t0 > 126.0f ? 126.0f : t0);
    float i = floor(t);
    float f = t - i;
    float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.05550411f + f * (0.009618129f + f * 0.001333355f))));
    uint b = as_type<uint>((i + 127.0f) + 8388608.0f) - 0x4b000000u;
    return as_type<float>(b << 23) * p;
}

// kernels.rs `ln` (x > 0, normal)
static inline float d_ln(float x) {
    uint b = as_type<uint>(x);
    int e = int(b - 0x3f3504f3u) >> 23;
    float m = as_type<float>(b - (uint(e) << 23));
    float s = (m - 1.0f) / (m + 1.0f);
    float z = s * s;
    float p = 2.0f + z * (0.6666667f + z * (0.4f + z * (0.2857143f + z * (0.2222222f + z * 0.1818182f))));
    return float(e) * LN_2 + s * p;
}

static inline float d_sigmoid(float x) { return 1.0f / (1.0f + d_exp(-x)); }
static inline float d_tanh(float x) { return 1.0f - 2.0f / (d_exp(2.0f * x) + 1.0f); }

static inline float pow2(float i) { return as_type<float>(uint(int(i) + 127) << 23); }

// the NEON exponential of t (scaled by log2 e, floored at -126): fused polynomial
static inline float neon_exp2(float t) {
    float i = floor(t);
    float fr = t - i;
    float p = 0.001333355f;
    p = fma(p, fr, 0.009618129f);
    p = fma(p, fr, 0.05550411f);
    p = fma(p, fr, 0.2402265f);
    p = fma(p, fr, 0.6931472f);
    p = fma(p, fr, 1.0f);
    return pow2(i) * p;
}

// one value of NEON `swoosh_affine4` with a = b = 1
static inline float swoosh_neon(float v, float shift, float c) {
    float y = fma(v, 1.0f, -shift);
    float ay = y < 0.0f ? -y : y;
    float t = maxf(ay * -LOG2_E, -126.0f);
    float e = neon_exp2(t);
    float q = -0.0064526126f;
    q = fma(q, e, 0.03608452f);
    q = fma(q, e, -0.09532249f);
    q = fma(q, e, 0.16764785f);
    q = fma(q, e, -0.24073076f);
    q = fma(q, e, 0.33179826f);
    q = fma(q, e, -0.49987406f);
    q = fma(q, e, 0.9999964f);
    float sp = fma(e, q, maxf(y, 0.0f));
    return fma(-0.08f, v, fma(1.0f, sp, -c));
}

// the scalar tail of `swoosh_affine4`
static inline float swoosh_scalar(float v, float shift, float c) {
    float y = 1.0f * v - shift;
    float ay = y < 0.0f ? -y : y;
    float sp = maxf(y, 0.0f) + d_ln(1.0f + d_exp(-ay));
    return 1.0f * sp - 0.08f * v - c;
}

// ----------------------------------------------------------------------------------------------- self-test
// op 0: a * b + c (two roundings); 1: fma; 2: a / b; 3: sqrt(a); 4: d_exp(a); 5: d_ln(|a|); 6: d_tanh(a);
// 7: d_sigmoid(a); 8: swoosh_neon(a, 4, 0.035); 9: swoosh_scalar(a, 1, 0.3132617); 10: neon_exp2(-|a|)
kernel void selftest(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                     device const float *c [[buffer(2)]], device float *out [[buffer(3)]],
                     constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint n = p[0];
    if (i >= n) return;
    float x = a[i], y = b[i], z = c[i];
    float r;
    switch (p[1]) {
    case 0: r = x * y + z; break;
    case 1: r = fma(x, y, z); break;
    case 2: r = x / y; break;
    case 3: r = sqrt(fabs(x)); break;
    case 4: r = d_exp(x); break;
    case 5: r = d_ln(fabs(x)); break;
    case 6: r = d_tanh(x); break;
    case 7: r = d_sigmoid(x); break;
    case 8: r = swoosh_neon(x, 4.0f, 0.035f); break;
    case 9: r = swoosh_scalar(x, 1.0f, 0.3132617f); break;
    default: r = neon_exp2(-fabs(x)); break;
    }
    out[i] = r;
}
