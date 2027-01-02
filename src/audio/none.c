// tinydam: the stand-in for the microphone (src/audio/mic.m) on Android (in `common`, compiled to nothing
// elsewhere). Capture never starts (-1), so `live` needs `--wav FILE`; files and `live --wav` work as on the Mac.

#if defined(__ANDROID__)

#include <stdint.h>

int32_t dam_mic_start(void) { return -1; }
int64_t dam_mic_read(float *x, uint64_t n) { (void)x; (void)n; return -1; }
void dam_mic_stop(void) {}

#endif
