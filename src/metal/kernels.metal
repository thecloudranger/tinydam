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

// SwooshL (left) or SwooshR of value v at place `pos` of a piece of `total` values that the CPU path cuts into
// blocks of `blk` values: the NEON part covers whole runs of 16 from each block's start, the rest is scalar.
static inline float swoosh_at(float v, uint pos, uint total, uint blk, bool left) {
    uint start = pos / blk * blk;
    uint len = min(blk, total - start);
    bool neon = pos - start < len / 16 * 16;
    float shift = left ? 4.0f : 1.0f;
    float c = left ? 0.035f : 0.3132617f;
    return neon ? swoosh_neon(v, shift, c) : swoosh_scalar(v, shift, c);
}

// ----------------------------------------------------------------------------------------------- GEMM
// C = A B^T (gemm_nt: B is N rows of K) or A B (gemm_nn: B is K rows of N), each output one fused chain over k in
// order, starting from the bias (or 0), as dam.linear does. Batched over z = zb * zh + zi with strides per part.
struct GemmP {
    uint M, N, K, lda, ldb, ldc, aoff, boff, coff;
    uint zh, a_zb, a_zh, b_zb, b_zh, c_zb, c_zh;
    uint flags, rpp, blk, roff, r_zb;
};
constant uint G_BIAS = 1, G_RESID = 2, G_Q8 = 4, G_SWL = 8, G_SWR = 16;

#define BM 64
#define BN 64
#define BK 16

template <bool NN>
static inline void gemm_body(device const float *A, device const float *B, device const float *bias,
                             device const float *scale, device float *C, device const float *R, constant GemmP &p,
                             uint3 tg, uint2 tid, threadgroup float (*As)[BM], threadgroup float (*Bs)[BN]) {
    uint z = tg.z;
    uint zb = z / p.zh, zi = z % p.zh;
    device const float *a = A + p.aoff + zb * p.a_zb + zi * p.a_zh;
    device const float *b = B + p.boff + zb * p.b_zb + zi * p.b_zh;
    uint m0 = tg.y * BM, n0 = tg.x * BN;
    uint tx = tid.x, ty = tid.y;
    uint lid = ty * 16 + tx;
    float acc[4][4];
    bool q8 = (p.flags & G_Q8) != 0;
    for (uint j = 0; j < 4; j++) {
        uint n = n0 + tx + 16 * j;
        float init = (!q8 && (p.flags & G_BIAS) && n < p.N) ? bias[n] : 0.0f;
        for (uint i = 0; i < 4; i++) acc[i][j] = init;
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        {
            uint r = lid / 4, kq = (lid % 4) * 4;
            uint m = m0 + r;
            for (uint q = 0; q < 4; q++) {
                uint k = k0 + kq + q;
                As[kq + q][r] = (m < p.M && k < p.K) ? a[m * p.lda + k] : 0.0f;
            }
            if (NN) {
                uint kk = lid / 16, nq = (lid % 16) * 4;
                uint k = k0 + kk;
                for (uint q = 0; q < 4; q++) {
                    uint n = n0 + nq + q;
                    Bs[kk][nq + q] = (n < p.N && k < p.K) ? b[k * p.ldb + n] : 0.0f;
                }
            } else {
                uint n = n0 + r;
                for (uint q = 0; q < 4; q++) {
                    uint k = k0 + kq + q;
                    Bs[kq + q][r] = (n < p.N && k < p.K) ? b[n * p.ldb + k] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kl = min((uint)BK, p.K - k0);
        for (uint kk = 0; kk < kl; kk++) {
            float av[4], bv[4];
            for (uint i = 0; i < 4; i++) av[i] = As[kk][ty + 16 * i];
            for (uint j = 0; j < 4; j++) bv[j] = Bs[kk][tx + 16 * j];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *c = C + p.coff + zb * p.c_zb + zi * p.c_zh;
    device const float *rr = R + p.roff + zb * p.r_zb + zi * p.c_zh;
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + ty + 16 * i;
        if (m >= p.M) continue;
        for (uint j = 0; j < 4; j++) {
            uint n = n0 + tx + 16 * j;
            if (n >= p.N) continue;
            float v = acc[i][j];
            if (q8) v = fma(v, scale[n], (p.flags & G_BIAS) ? bias[n] : 0.0f);
            if (p.flags & (G_SWL | G_SWR)) v = swoosh_at(v, (m % p.rpp) * p.N + n, p.rpp * p.N, p.blk, (p.flags & G_SWL) != 0);
            if (p.flags & G_RESID) v = rr[m * p.ldc + n] + v;
            c[m * p.ldc + n] = v;
        }
    }
}

kernel void gemm_nt(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
                    device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],
                    device float *C [[buffer(4)]], device const float *R [[buffer(5)]], constant GemmP &p [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint3 tid3 [[thread_position_in_threadgroup]]) {
    threadgroup float As[BK][BM];
    threadgroup float Bs[BK][BN];
    gemm_body<false>(A, B, bias, scale, C, R, p, tg, tid3.xy, As, Bs);
}

kernel void gemm_nn(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
                    device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],
                    device float *C [[buffer(4)]], device const float *R [[buffer(5)]], constant GemmP &p [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint3 tid3 [[thread_position_in_threadgroup]]) {
    threadgroup float As[BK][BM];
    threadgroup float Bs[BK][BN];
    gemm_body<true>(A, B, bias, scale, C, R, p, tg, tid3.xy, As, Bs);
}

// ----------------------------------------------------------------------------------------------- rows
// The sum of 16 NEON lane sums (lanes 0..15 of the simdgroup) as vaddvq_f32(s0 + s1 + (s2 + s3)) adds them.
static inline float lanes_sum(float s) {
    float v[16];
    for (ushort l = 0; l < 16; l++) v[l] = simd_shuffle(s, l);
    float l0 = (v[0] + v[4]) + (v[8] + v[12]);
    float l1 = (v[1] + v[5]) + (v[9] + v[13]);
    float l2 = (v[2] + v[6]) + (v[10] + v[14]);
    float l3 = (v[3] + v[7]) + (v[11] + v[15]);
    return (l0 + l1) + (l2 + l3);
}

// Attention weights: scores (rows of t, per piece and head) plus the positional terms, then softmax per row
// (dam.encoder `attn_weights`, dam.num `softmax`). Each half of a simdgroup (16 lanes, the NEON code's 16 sums)
// takes one row. p: t, heads, pd, w (row width of y), qdim, rows
kernel void attn_softmax(device float *sc [[buffer(0)]], device const float *y [[buffer(1)]],
                         device const float *pp [[buffer(2)]], constant uint *p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = p[0], h = p[1], pd = p[2], w = p[3], qdim = p[4];
    uint row = gid / 16, l = lane % 16, base = lane - l;
    bool live = row < p[5];
    uint rw = live ? row : 0;
    uint b = rw / (h * t), rem = rw % (h * t);
    uint hh = rem / t, i = rem % t;
    device float *s = sc + (ulong)rw * t;
    device const float *pq = y + (ulong)(b * t + i) * w + 2 * qdim + hh * pd;
    uint n0 = t - 1 - i;
    float m = -FLT_MAX;
    if (live) {
        for (uint j = l; j < t; j += 16) {
            float v = s[j];
            for (uint c = 0; c < pd; c++) v = v + pq[c] * pp[(n0 + j) * h * pd + hh * pd + c];
            s[j] = v;
            m = v > m ? v : m;
        }
    }
    for (ushort o = 8; o > 0; o /= 2) {
        float u = simd_shuffle_xor(m, o);
        m = u > m ? u : m;
    }
    uint n16 = t / 16 * 16;
    float acc = 0.0f;
    if (live) {
        for (uint j = l; j < n16; j += 16) {
            float e = neon_exp2(maxf((s[j] - m) * LOG2_E, -126.0f));
            s[j] = e;
            acc = acc + e;
        }
    }
    float v[16];
    for (ushort k = 0; k < 16; k++) v[k] = simd_shuffle(acc, ushort(base + k));
    float l0 = (v[0] + v[4]) + (v[8] + v[12]);
    float l1 = (v[1] + v[5]) + (v[9] + v[13]);
    float l2 = (v[2] + v[6]) + (v[10] + v[14]);
    float l3 = (v[3] + v[7]) + (v[11] + v[15]);
    float sum = (l0 + l1) + (l2 + l3);
    float inv = 0.0f;
    if (live && l == 0) {
        for (uint j = n16; j < t; j++) {
            float e = d_exp(s[j] - m);
            s[j] = e;
            sum = sum + e;
        }
        inv = 1.0f / sum;
    }
    inv = simd_shuffle(inv, ushort(base));
    simdgroup_barrier(mem_flags::mem_device);
    if (live) {
        for (uint j = l; j < t; j += 16) s[j] = s[j] * inv;
    }
}

// BiasNorm per row of d: x * scale / sqrt(mean((x - bias)^2)). p: d, scale bits
kernel void bias_norm(device float *x [[buffer(0)]], device const float *bias [[buffer(1)]], constant uint *p [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint d = p[0];
    float scale = as_type<float>(p[1]);
    device float *r = x + (ulong)row * d;
    uint n16 = d / 16 * 16;
    float acc = 0.0f;
    if (lane < 16) {
        for (uint c = lane; c < n16; c += 16) {
            float dd = r[c] - bias[c];
            acc = fma(dd, dd, acc);
        }
    }
    float sum = lanes_sum(acc);
    float s = 0.0f;
    if (lane == 0) {
        for (uint c = n16; c < d; c++) {
            float dd = r[c] - bias[c];
            sum = sum + dd * dd;
        }
        float ms = sum * (1.0f / float(d));
        s = scale / sqrt(ms);
    }
    s = simd_broadcast(s, 0);
    for (uint c = lane; c < d; c += 32) r[c] = r[c] * s;
}

// ----------------------------------------------------------------------------------------------- element-wise
// x = orig + (x - orig) * scale[c]. p: n, d
kernel void bypass(device float *x [[buffer(0)]], device const float *orig [[buffer(1)]], device const float *sc [[buffer(2)]],
                   constant uint *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    float o = orig[i];
    x[i] = o + (x[i] - o) * sc[i % p[1]];
}

// x[r][c] += v[c]. p: n, d
kernel void add_row(device float *x [[buffer(0)]], device const float *v [[buffer(1)]], constant uint *p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    x[i] = x[i] + v[i % p[1]];
}

// dst (rows x dd) = the first min(sd, dd) columns of src (rows x sd), zeros after. p: rows, sd, dd
kernel void widen(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], constant uint *p [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    uint dd = p[2];
    if (i >= p[0] * dd) return;
    uint r = i / dd, c = i % dd;
    dst[i] = c < p[1] ? src[r * p[1] + c] : 0.0f;
}

// dst[r][o + c - a] = src[r][c] for c in a..b. p: rows, sd, a, b, od, o
kernel void copy_cols(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], constant uint *p [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint cols = p[3] - p[2];
    if (i >= p[0] * cols) return;
    uint r = i / cols, c = i % cols;
    dst[r * p[4] + p[5] + c] = src[r * p[1] + p[2] + c];
}

// SimpleDownsample per piece: out[i] = sum_k w[k] x[min(i ds + k, t - 1)]. p: pieces, t, dt, d, ds
kernel void downsample(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], device const float *w [[buffer(2)]],
                       constant uint *p [[buffer(3)]], uint g [[thread_position_in_grid]]) {
    uint t = p[1], dt = p[2], d = p[3], ds = p[4];
    if (g >= p[0] * dt * d) return;
    uint c = g % d, i = (g / d) % dt, b = g / (d * dt);
    float acc = 0.0f;
    for (uint k = 0; k < ds; k++) {
        uint s = min(i * ds + k, t - 1);
        acc = acc + w[k] * x[(b * t + s) * d + c];
    }
    out[g] = acc;
}

// x = x + (y[i / ds] - x) * comb[c] (the stack's upsampled output combined with its input). p: pieces, t, dt, d, ds
kernel void up_combine(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], device const float *comb [[buffer(2)]],
                       constant uint *p [[buffer(3)]], uint g [[thread_position_in_grid]]) {
    uint t = p[1], dt = p[2], d = p[3], ds = p[4];
    if (g >= p[0] * t * d) return;
    uint c = g % d, i = (g / d) % t, b = g / (d * t);
    float o = x[g];
    x[g] = o + (y[(b * dt + i / ds) * d + c] - o) * comb[c];
}

// xs[r][c] = z[r][hid + c] * tanh(z[r][c]). p: n (rows * hid), hid
kernel void nonlin_in(device const float *z [[buffer(0)]], device float *xs [[buffer(1)]], constant uint *p [[buffer(2)]],
                      uint g [[thread_position_in_grid]]) {
    uint hid = p[1];
    if (g >= p[0]) return;
    uint r = g / hid, c = g % hid;
    xs[g] = z[r * 3 * hid + hid + c] * d_tanh(z[r * 3 * hid + c]);
}

// o[r][c] *= z[r][2 hid + c]. p: n, hid
kernel void nonlin_out(device float *o [[buffer(0)]], device const float *z [[buffer(1)]], constant uint *p [[buffer(2)]],
                       uint g [[thread_position_in_grid]]) {
    uint hid = p[1];
    if (g >= p[0]) return;
    uint r = g / hid, c = g % hid;
    o[g] = o[g] * z[r * 3 * hid + 2 * hid + c];
}

// g[r][c] = z[r][c] * sigmoid(z[r][d + c]). p: n, d
kernel void glu(device const float *z [[buffer(0)]], device float *gt [[buffer(1)]], constant uint *p [[buffer(2)]],
                uint g [[thread_position_in_grid]]) {
    uint d = p[1];
    if (g >= p[0]) return;
    uint r = g / d, c = g % d;
    gt[g] = z[r * 2 * d + c] * d_sigmoid(z[r * 2 * d + d + c]);
}

// The convolution module's depthwise part, full context, then SwooshR (dam.encoder `conv_add`).
// bufs: gated input (pieces x t x d), out, causal_w (half x d), causal_b, chunk_w (k x d), chunk_b, scale (2k x d)
// p: pieces, t, d, k
kernel void conv_dw(device const float *gt [[buffer(0)]], device float *yo [[buffer(1)]], device const float *cw [[buffer(2)]],
                    device const float *cb [[buffer(3)]], device const float *kw [[buffer(4)]], device const float *kb [[buffer(5)]],
                    device const float *sc [[buffer(6)]], constant uint *p [[buffer(7)]], uint g [[thread_position_in_grid]]) {
    uint t = p[1], d = p[2], k = p[3];
    if (g >= p[0] * t * d) return;
    uint c = g % d, i = (g / d) % t, b = g / (d * t);
    device const float *x = gt + (ulong)b * t * d;
    uint lp = k / 2, nh = lp + 1;
    float y = cb[c];
    for (uint u = 0; u < nh; u++) {
        uint pr = i + u;
        float v = pr >= lp ? x[(pr - lp) * d + c] : 0.0f;
        y = y + cw[u * d + c] * v;
    }
    uint u0 = lp > i ? lp - i : 0;
    uint u1 = min(k, t + lp - i);
    float bb = kb[c];
    for (uint u = u0; u < u1; u++) bb = bb + kw[u * d + c] * x[(i + u - lp) * d + c];
    bool has_l = t < k ? true : i < k;
    bool has_r = t < k ? true : i >= t - k;
    uint rj = t < k ? k - t + i : (i >= t - k ? i - (t - k) : 0);
    float sl = has_l ? sc[i * d + c] : 0.0f;
    float sr = has_r ? sc[(k + rj) * d + c] : 0.0f;
    if (has_l && has_r) y = y + bb * (1.0f + sl + sr);
    else if (has_l) y = y + bb * (1.0f + sl);
    else if (has_r) y = y + bb * (1.0f + sr);
    else y = y + bb;
    yo[g] = swoosh_at(y, i * d + c, t * d, 64 * d, false);
}

// ----------------------------------------------------------------------------------------------- front end
// 3x3 convolution of channels-last images (per piece t x f x cin) as dam.encoder `conv3`: per output one fused
// chain over taps (tap-major, zeros outside), then SwooshR in the CPU path's blocks; `pad` zero rows each side.
// bufs: x, w (n x 9 cin, tap-major), bias, out. p: pieces, t, f, cin, st, sf, pf, to, fo, n, pad, blk
kernel void conv3(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *bias [[buffer(2)]],
                  device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint g [[thread_position_in_grid]]) {
    uint t = p[1], f = p[2], cin = p[3], st = p[4], sf = p[5], pf = p[6], to = p[7], fo = p[8], n = p[9], pad = p[10], blk = p[11];
    uint per = (to + 2 * pad) * fo * n;
    if (g >= p[0] * per) return;
    uint b = g / per, q = g % per;
    uint co = q % n, j = (q / n) % fo, ro = q / (n * fo);
    if (ro < pad || ro >= pad + to) {
        out[g] = 0.0f;
        return;
    }
    uint i = ro - pad;
    device const float *xb = x + (ulong)b * t * f * cin;
    device const float *wr = w + co * 9 * cin;
    float acc = bias[co];
    for (uint a = 0; a < 3; a++) {
        for (uint bb = 0; bb < 3; bb++) {
            uint tt = i * st + a;
            int ff = int(j * sf + bb) - int(pf);
            bool ok = ff >= 0 && uint(ff) < f;
            for (uint ci = 0; ci < cin; ci++) {
                float v = ok ? xb[(tt * f + uint(ff)) * cin + ci] : 0.0f;
                acc = fma(v, wr[(a * 3 + bb) * cin + ci], acc);
            }
        }
    }
    out[g] = swoosh_at(acc, (i * fo + j) * n + co, to * fo * n, blk, false);
}

// ConvNeXt depthwise 7x7 over rows (per piece (t + 6) x 19 x 128) giving t rows (dam.encoder `convnext`).
// bufs: rows, w (49 x 128), bias, out. p: pieces, t
kernel void convnext_dw(device const float *rows [[buffer(0)]], device const float *w [[buffer(1)]], device const float *bias [[buffer(2)]],
                        device float *out [[buffer(3)]], constant uint *p [[buffer(4)]], uint g [[thread_position_in_grid]]) {
    const uint FW = 19, C3 = 128, row = FW * C3;
    uint t = p[1];
    if (g >= p[0] * t * row) return;
    uint c = g % C3, f = (g / C3) % FW, i = (g / row) % t, b = g / (row * t);
    device const float *x = rows + (ulong)b * (t + 6) * row;
    float y = bias[c];
    uint f0 = f < 3 ? 3 - f : 0;
    uint f1 = min(7u, FW + 3 - f);
    for (uint dt = 0; dt < 7; dt++) {
        for (uint df = f0; df < f1; df++) {
            uint ff = f + df - 3;
            y = y + w[(dt * 7 + df) * C3 + c] * x[(i + dt) * row + ff * C3 + c];
        }
    }
    out[g] = y;
}

// im2col rows for conv3: per piece (to * fo) rows of 9 cin values, tap-major, zeros outside the image.
// p: pieces, t, f, cin, st, sf, pf, to, fo
kernel void im2col(device const float *x [[buffer(0)]], device float *col [[buffer(1)]], constant uint *p [[buffer(2)]],
                   uint g [[thread_position_in_grid]]) {
    uint t = p[1], f = p[2], cin = p[3], st = p[4], sf = p[5], pf = p[6], to = p[7], fo = p[8];
    uint kk = 9 * cin;
    uint per = to * fo * kk;
    if (g >= p[0] * per) return;
    uint b = g / per, q = g % per;
    uint pk = q % kk, rr = q / kk;
    uint j = rr % fo, i = rr / fo;
    uint tap = pk / cin, ci = pk % cin;
    uint a = tap / 3, bb = tap % 3;
    uint tt = i * st + a;
    int ff = int(j * sf + bb) - int(pf);
    col[g] = (ff >= 0 && uint(ff) < f) ? x[(ulong)b * t * f * cin + (tt * f + uint(ff)) * cin + ci] : 0.0f;
}

// Zero `count` values at `off` of every piece of `per` values. p: pieces, per, off, count
kernel void zero_span(device float *x [[buffer(0)]], constant uint *p [[buffer(1)]], uint g [[thread_position_in_grid]]) {
    if (g >= p[0] * p[3]) return;
    x[(g / p[3]) * p[1] + p[2] + g % p[3]] = 0.0f;
}

// Self-test of simdgroup_matrix: C (8 x 8) = sum over k of A (8 x K) B (K x 8), 8 k at a time, from C = c0.
kernel void mma_test(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]], device const float *C0 [[buffer(2)]],
                     device float *C [[buffer(3)]], constant uint *p [[buffer(4)]], uint g [[threadgroup_position_in_grid]]) {
    uint K = p[0];
    device const float *a = A + g * 8 * K;
    device const float *b = B + g * 8 * K;
    simdgroup_float8x8 c;
    simdgroup_load(c, C0 + g * 64, 8);
    for (uint k = 0; k < K; k += 8) {
        simdgroup_float8x8 x, y;
        simdgroup_load(x, a + k, K);
        simdgroup_load(y, b + k * 8, 8);
        simdgroup_multiply_accumulate(c, x, y, c);
    }
    simdgroup_store(c, C + g * 64, 8);
}

// ----------------------------------------------------------------------------------------------- GEMM, simdgroup
// C = A B^T like gemm_nt, with simdgroup_matrix (each multiply-accumulate is a fused chain over its 8 k in order;
// checked by gpu-selftest), for K a multiple of 8. 64 x 64 tiles, 4 simdgroups of 32 x 32.
kernel void gemm_mma(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
                     device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],
                     device float *C [[buffer(4)]], device const float *R [[buffer(5)]], constant GemmP &p [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float As[64][BK + 4];
    threadgroup float Bs[64][BK + 4];
    threadgroup float St[4][64];
    uint z = tg.z;
    uint zb = z / p.zh, zi = z % p.zh;
    device const float *a = A + p.aoff + zb * p.a_zb + zi * p.a_zh;
    device const float *b = B + p.boff + zb * p.b_zb + zi * p.b_zh;
    uint m0 = tg.y * 64, n0 = tg.x * 64;
    bool q8 = (p.flags & G_Q8) != 0;
    uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    threadgroup float *st = St[sg];
    // start values: the bias of each column (0 for QuantF codes or no bias), staged through an 8 x 8 tile
    simdgroup_float8x8 acc[4][4];
    for (uint j = 0; j < 4; j++) {
        for (uint q = lane; q < 64; q += 32) {
            uint n = n0 + sn + j * 8 + q % 8;
            st[q] = (!q8 && (p.flags & G_BIAS) && n < p.N) ? bias[n] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 init;
        simdgroup_load(init, st, 8);
        for (uint i = 0; i < 4; i++) acc[i][j] = init;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = lid; q < 64 * BK; q += 128) {
            uint r = q / BK, kk = q % BK;
            uint k = k0 + kk, m = m0 + r, n = n0 + r;
            As[r][kk] = (m < p.M && k < p.K) ? a[m * p.lda + k] : 0.0f;
            Bs[r][kk] = (n < p.N && k < p.K) ? b[n * p.ldb + k] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kl = min((uint)BK, p.K - k0);
        _Pragma("clang loop unroll(full)") for (uint kk = 0; kk < BK; kk += 8) {
            if (kk >= kl) break;
            simdgroup_float8x8 x[4], y[4];
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; i++) simdgroup_load(x[i], &As[sm + i * 8][kk], BK + 4);
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; j++) simdgroup_load(y[j], &Bs[sn + j * 8][kk], BK + 4, ulong2(0, 0), true);
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; i++)
                _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
        }
    }
    device float *c = C + p.coff + zb * p.c_zb + zi * p.c_zh;
    device const float *rr = R + p.roff + zb * p.r_zb + zi * p.c_zh;
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                uint m = m0 + sm + i * 8 + q / 8, n = n0 + sn + j * 8 + q % 8;
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (q8) v = fma(v, scale[n], (p.flags & G_BIAS) ? bias[n] : 0.0f);
                    if (p.flags & (G_SWL | G_SWR)) v = swoosh_at(v, (m % p.rpp) * p.N + n, p.rpp * p.N, p.blk, (p.flags & G_SWL) != 0);
                    if (p.flags & G_RESID) v = rr[m * p.ldc + n] + v;
                    c[m * p.ldc + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// The GEMM with simdgroup_matrix and no threadgroup tiles: fragments load straight from device memory. Each
// simdgroup has FM x FN fragments; WM x WN simdgroups. The k below K / 8 * 8 go through multiply-accumulates (each a
// fused chain over its 8 k in order, checked by gpu-selftest), the rest of each output's chain is plain fma, so the
// order per output is the CPU path's. An 8-row (or column) block that starts past M (N) reads from 0 instead; one
// that ends past it reads a few rows past the end (every buffer has slack after its end). Those results are never
// stored.
template <bool NN, uint WM, uint WN, uint FM, uint FN>
static inline void mmd_body(device const float *A, device const float *B, device const float *bias, device const float *scale,
                            device float *C, device const float *R, constant GemmP &p, uint3 tg, uint sg, uint lane,
                            threadgroup float *St) {
    const uint TM = WM * FM * 8, TN = WN * FN * 8;
    uint z = tg.z;
    uint zb = z / p.zh, zi = z % p.zh;
    device const float *a = A + p.aoff + zb * p.a_zb + zi * p.a_zh;
    device const float *b = B + p.boff + zb * p.b_zb + zi * p.b_zh;
    uint sm = tg.y * TM + (sg / WN) * FM * 8, sn = tg.x * TN + (sg % WN) * FN * 8;
    bool q8 = (p.flags & G_Q8) != 0;
    threadgroup float *st = St + sg * 64;
    simdgroup_float8x8 acc[FM][FN];
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < FN; j++) {
        for (uint q = lane; q < 64; q += 32) {
            uint n = sn + j * 8 + q % 8;
            st[q] = (!q8 && (p.flags & G_BIAS) && n < p.N) ? bias[n] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 init;
        simdgroup_load(init, st, 8);
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; i++) acc[i][j] = init;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const float *ar[FM];
    device const float *br[FN];
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; i++) {
        uint m = sm + i * 8;
        ar[i] = a + (ulong)(m < p.M ? m : 0) * p.lda;
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < FN; j++) {
        uint n = sn + j * 8;
        n = n < p.N ? n : 0;
        br[j] = NN ? b + n : b + (ulong)n * p.ldb;
    }
    uint k8 = p.K / 8 * 8;
    for (uint k = 0; k < k8; k += 8) {
        simdgroup_float8x8 x[FM], y[FN];
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; i++) simdgroup_load(x[i], ar[i] + k, p.lda);
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < FN; j++) {
            if (NN) simdgroup_load(y[j], br[j] + (ulong)k * p.ldb, p.ldb);
            else simdgroup_load(y[j], br[j] + k, p.ldb, ulong2(0, 0), true);
        }
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; i++)
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < FN; j++) simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    device float *c = C + p.coff + zb * p.c_zb + zi * p.c_zh;
    device const float *rr = R + p.roff + zb * p.r_zb + zi * p.c_zh;
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; i++) {
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < FN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                uint m = sm + i * 8 + q / 8, n = sn + j * 8 + q % 8;
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    for (uint k = k8; k < p.K; k++) v = fma(a[(ulong)m * p.lda + k], NN ? b[(ulong)k * p.ldb + n] : b[(ulong)n * p.ldb + k], v);
                    if (q8) v = fma(v, scale[n], (p.flags & G_BIAS) ? bias[n] : 0.0f);
                    if (p.flags & (G_SWL | G_SWR)) v = swoosh_at(v, (m % p.rpp) * p.N + n, p.rpp * p.N, p.blk, (p.flags & G_SWL) != 0);
                    if (p.flags & G_RESID) v = rr[m * p.ldc + n] + v;
                    c[m * p.ldc + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define MMD_KERNEL(NAME, NN, WM, WN, FM, FN)                                                                              \
    kernel void NAME(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],                          \
                     device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],                   \
                     device float *C [[buffer(4)]], device const float *R [[buffer(5)]], constant GemmP &p [[buffer(6)]], \
                     uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],             \
                     uint lane [[thread_index_in_simdgroup]]) {                                                         \
        threadgroup float St[WM * WN * 64];                                                                            \
        mmd_body<NN, WM, WN, FM, FN>(A, B, bias, scale, C, R, p, tg, sg, lane, St);                                     \
    }

// 128 x 64 tiles (4 x 2 simdgroups of 32 x 32; 64 x 64 for A B), and 128 x 16 tiles for narrow outputs (4 x 1 of 32 x 16)
MMD_KERNEL(gemm_mmd, false, 4, 2, 4, 4)
MMD_KERNEL(gemm_mmd_nn, true, 2, 2, 4, 4)
MMD_KERNEL(gemm_mmd16, false, 4, 1, 4, 2)
MMD_KERNEL(gemm_mmd16_nn, true, 4, 1, 4, 2)
