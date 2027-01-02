// tinydam: the stand-in for the Metal bridge (src/metal/bridge.m) on Android. Blood reads no Ffi block for
// android-arm64, so this file is in `common` and compiles to nothing elsewhere. There is no GPU: dam_mtl_present
// says so, the program then runs on the CPU by default, and opening the GPU fails (1: no device). Nothing else is
// reached once open has failed; those functions do nothing.

#if defined(__ANDROID__)

#include <stddef.h>
#include <stdint.h>

int32_t dam_mtl_present(void) { return 0; }
int32_t dam_mtl_open(int32_t prof) { (void)prof; return 1; }
int32_t dam_mtl_kernel(const uint8_t *name, size_t n) { (void)name; (void)n; return -1; }
uint64_t dam_mtl_buffer(uint64_t bytes) { (void)bytes; return 0; }
uint64_t dam_mtl_upload(const float *p, size_t n) { (void)p; (void)n; return 0; }
void dam_mtl_free(uint64_t h) { (void)h; }
void dam_mtl_write(uint64_t h, uint64_t off, const float *p, size_t n) { (void)h; (void)off; (void)p; (void)n; }
void dam_mtl_read(uint64_t h, uint64_t off, float *p, size_t n) { (void)h; (void)off; (void)p; (void)n; }
void dam_mtl_run(int32_t k, const uint64_t *bufs, size_t nb, const uint32_t *params, size_t np, uint32_t gx,
                  uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    (void)k; (void)bufs; (void)nb; (void)params; (void)np;
    (void)gx; (void)gy; (void)gz; (void)tx; (void)ty; (void)tz;
}
void dam_mtl_commit(void) {}
void dam_mtl_lane(int32_t i) { (void)i; }
double dam_mtl_wait(void) { return 0.0; }
double dam_mtl_gpu_time(void) { return 0.0; }
void dam_mtl_report(void) {}

#endif
