// tinydam: the CPU kernels (q8.c) in the Android build. Blood reads no Ffi block for android-arm64, so this file is in
// `common` and compiles to nothing elsewhere (macOS compiles q8.c from its own block, the browser has web.c).

#if defined(__ANDROID__)
#include "q8.c"
#endif
