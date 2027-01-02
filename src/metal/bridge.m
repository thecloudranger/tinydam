// tinydam's Metal bridge: one device and queue, buffers as opaque handles, compute pipelines compiled at start-up
// from the MSL source embedded below (kernels.metal), dispatches into one command buffer at a time.
// Called from Blood (dam.gpu.Metal). Handles are retained Objective-C object pointers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char kernels_src[] = {
#embed "kernels.metal"
    , 0
};

#define MAX_PIPES 64

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> pipes[MAX_PIPES];
static char pipe_names[MAX_PIPES][48];
static int npipes;
static id<MTLCommandBuffer> cmd;
static id<MTLComputeCommandEncoder> enc;
static id<MTLCommandBuffer> inflight;
// lanes: separate queues whose work the GPU may run side by side (independent pieces); `queue`, `cmd`, `enc` and
// `inflight` are the current lane's
#define MAX_LANES 8
static id<MTLCommandQueue> lane_queue[MAX_LANES];
static id<MTLCommandBuffer> lane_cmd[MAX_LANES];
static id<MTLComputeCommandEncoder> lane_enc[MAX_LANES];
static id<MTLCommandBuffer> lane_inflight[MAX_LANES];
static int lane;
// profile mode: every dispatch runs in its own command buffer and its GPU time goes to its kernel's total
static int profile;
static double prof_time[MAX_PIPES];
static uint64_t prof_count[MAX_PIPES];
static double gpu_total;
// profile mode, GEMMs: time per kernel and shape (M, N, K)
#define MAX_SHAPES 256
static struct { int k; uint32_t m, n, kk; double t; uint64_t runs; } shapes[MAX_SHAPES];
static int nshapes;
static uint32_t cur_shape[3];
static int cur_is_gemm;

// 1: this build has the Metal bridge (the Android stand-in, none.c, returns 0)
int32_t dam_mtl_present(void) {
    return 1;
}

// 0: ready; 1: no Metal device; 2: the kernels did not compile
int32_t dam_mtl_open(int32_t prof) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        queue = [dev newCommandQueue];
        lane_queue[0] = queue;
        MTLCompileOptions *o = [MTLCompileOptions new];
        // exact IEEE arithmetic: no fast math, no contraction of a * b + c, precise library functions
        o.mathMode = MTLMathModeSafe;
        o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kernels_src] options:o error:&err];
        if (!lib) {
            fprintf(stderr, "tinydam: Metal kernels: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        profile = prof;
        return 0;
    }
}

// The pipeline of kernel `name` (its number), or -1.
int32_t dam_mtl_kernel(const uint8_t *name, size_t n) {
    @autoreleasepool {
        if (n >= sizeof pipe_names[0]) return -1;
        // a kernel already made (a second model looks its kernels up too): the same pipeline
        for (int32_t i = 0; i < npipes; i++)
            if (strncmp(pipe_names[i], (const char *)name, n) == 0 && pipe_names[i][n] == 0) return i;
        if (npipes >= MAX_PIPES) return -1;
        NSString *s = [[NSString alloc] initWithBytes:name length:n encoding:NSUTF8StringEncoding];
        id<MTLFunction> f = [lib newFunctionWithName:s];
        if (!f) return -1;
        NSError *err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) {
            fprintf(stderr, "tinydam: Metal pipeline %s: %s\n", s.UTF8String, err.localizedDescription.UTF8String);
            return -1;
        }
        pipes[npipes] = p;
        memcpy(pipe_names[npipes], name, n);
        pipe_names[npipes][n] = 0;
        return npipes++;
    }
}

// Every buffer has this much zeroed slack after its end, so a kernel may read a little past it: gemm_mmd reads up
// to 7 rows of at most 2432 floats past a matrix.
#define SLACK (128u << 10)

// A shared (CPU-visible) buffer of `bytes` bytes, zeroed.
uint64_t dam_mtl_buffer(uint64_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = [dev newBufferWithLength:bytes + SLACK options:MTLResourceStorageModeShared];
        if (!b) return 0;
        return (uint64_t)(uintptr_t)CFBridgingRetain(b);
    }
}

// A buffer holding a copy of `n` floats.
uint64_t dam_mtl_upload(const float *p, size_t n) {
    @autoreleasepool {
        id<MTLBuffer> b = [dev newBufferWithLength:n * 4 + SLACK options:MTLResourceStorageModeShared];
        if (!b) return 0;
        if (n) memcpy(b.contents, p, n * 4);
        return (uint64_t)(uintptr_t)CFBridgingRetain(b);
    }
}

void dam_mtl_free(uint64_t h) {
    if (h) CFBridgingRelease((void *)(uintptr_t)h);
}

static id<MTLBuffer> buf(uint64_t h) {
    return (__bridge id<MTLBuffer>)(void *)(uintptr_t)h;
}

// Copy `n` floats into buffer `h` at float `off` (the GPU must not be using it).
void dam_mtl_write(uint64_t h, uint64_t off, const float *p, size_t n) {
    memcpy((float *)buf(h).contents + off, p, n * 4);
}

// Copy `n` floats out of buffer `h` from float `off`.
void dam_mtl_read(uint64_t h, uint64_t off, float *p, size_t n) {
    memcpy(p, (const float *)buf(h).contents + off, n * 4);
}

static void flush_one(int k) {
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    double t = cmd.GPUEndTime - cmd.GPUStartTime;
    prof_time[k] += t;
    prof_count[k] += 1;
    if (cur_is_gemm) {
        int i = 0;
        while (i < nshapes && !(shapes[i].k == k && shapes[i].m == cur_shape[0] && shapes[i].n == cur_shape[1] && shapes[i].kk == cur_shape[2])) i++;
        if (i == nshapes && nshapes < MAX_SHAPES) {
            shapes[i].k = k;
            shapes[i].m = cur_shape[0];
            shapes[i].n = cur_shape[1];
            shapes[i].kk = cur_shape[2];
            nshapes++;
        }
        if (i < nshapes) {
            shapes[i].t += t;
            shapes[i].runs += 1;
        }
    }
    gpu_total += t;
    enc = nil;
    cmd = nil;
}

// Kernel `k` over groups (gx, gy, gz) of (tx, ty, tz) threads; buffers bound at 0.., then the u32 parameters
// at the next index.
void dam_mtl_run(int32_t k, const uint64_t *bufs, size_t nb, const uint32_t *params, size_t np,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    if (!cmd) {
        cmd = [queue commandBufferWithUnretainedReferences];
        enc = [cmd computeCommandEncoder];
    }
    [enc setComputePipelineState:pipes[k]];
    for (size_t i = 0; i < nb; i++) [enc setBuffer:buf(bufs[i]) offset:0 atIndex:i];
    uint32_t zero = 0;
    if (np) [enc setBytes:params length:np * 4 atIndex:nb];
    else [enc setBytes:&zero length:4 atIndex:nb];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    if (profile) {
        cur_is_gemm = strncmp(pipe_names[k], "gemm", 4) == 0 && np >= 3;
        if (cur_is_gemm) memcpy(cur_shape, params, 12);
        flush_one(k);
    }
}

// Make lane `i` (0..MAX_LANES) the current one: later dispatches, commit and wait are its own.
void dam_mtl_lane(int32_t i) {
    if (i < 0 || i >= MAX_LANES || i == lane || profile) return;
    lane_cmd[lane] = cmd;
    lane_enc[lane] = enc;
    lane_inflight[lane] = inflight;
    lane = i;
    if (!lane_queue[i]) lane_queue[i] = [dev newCommandQueue];
    queue = lane_queue[i];
    cmd = lane_cmd[i];
    enc = lane_enc[i];
    inflight = lane_inflight[i];
    lane_cmd[i] = nil;
    lane_enc[i] = nil;
    lane_inflight[i] = nil;
}

// Send the recorded work to the GPU (returns at once).
void dam_mtl_commit(void) {
    if (!cmd) return;
    [enc endEncoding];
    [cmd commit];
    inflight = cmd;
    cmd = nil;
    enc = nil;
}

// Wait for the committed work; its GPU time in seconds (0: none, -1: it failed).
double dam_mtl_wait(void) {
    if (!inflight) return 0;
    [inflight waitUntilCompleted];
    double t = inflight.GPUEndTime - inflight.GPUStartTime;
    int bad = inflight.status == MTLCommandBufferStatusError;
    if (bad) fprintf(stderr, "tinydam: Metal: %s\n", inflight.error.localizedDescription.UTF8String);
    inflight = nil;
    gpu_total += t;
    return bad ? -1 : t;
}

// GPU seconds so far.
double dam_mtl_gpu_time(void) {
    return gpu_total;
}

// Profile mode: GPU time per kernel to stderr.
void dam_mtl_report(void) {
    if (!profile) return;
    fprintf(stderr, "GPU time per kernel (profile mode: one command buffer per dispatch)\n");
    for (int i = 0; i < npipes; i++) {
        if (prof_count[i]) fprintf(stderr, "  %-16s %9.1f ms %8llu runs\n", pipe_names[i], prof_time[i] * 1e3, (unsigned long long)prof_count[i]);
    }
    fprintf(stderr, "GEMM shapes (kernel M N K: ms, runs, GFLOP/s)\n");
    for (int i = 0; i < nshapes; i++) {
        double fl = 2.0 * shapes[i].m * shapes[i].n * shapes[i].kk * shapes[i].runs;
        fprintf(stderr, "  shape %-10s %7u %5u %5u: %8.1f ms %6llu runs %7.0f\n", pipe_names[shapes[i].k], shapes[i].m, shapes[i].n, shapes[i].kk,
                shapes[i].t * 1e3, (unsigned long long)shapes[i].runs, fl / shapes[i].t / 1e9);
    }
}
