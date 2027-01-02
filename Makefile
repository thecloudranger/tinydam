BLOOD ?= .toolchain/blood-0.0.26/blood

.PHONY: build test test-live check clean android

build:
	mkdir -p bin
	$(BLOOD) build dam.main -o bin/tinydam

test:
	$(BLOOD) test

# Live mode against file transcription on a recording (not in git): LIVE_WAV, a 16 kHz mono WAV of Arabic speech,
# at least 20 s, speech from the start; models/ar.tzf and models/silero_vad.onnx.
LIVE_WAV ?=
test-live:
	@test -n "$(LIVE_WAV)" || { echo "test-live: set LIVE_WAV=FILE.wav"; exit 1; }
	TINYDAM_LIVE_WAV=$(LIVE_WAV) $(BLOOD) test --release src/live_tests.blood

check:
	$(BLOOD) check
	$(BLOOD) lint

clean:
	rm -rf bin build

# Android arm64 command-line program (CPU only, no microphone: `live --wav`), linked by the NDK's clang at API 28.
# ANDROID_NDK_HOME, else the newest NDK under ~/Library/Android/sdk/ndk.
ANDROID_NDK_HOME ?= $(lastword $(sort $(wildcard $(HOME)/Library/Android/sdk/ndk/*)))
NDK_CLANG = $(firstword $(wildcard $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/*/bin/clang))

android:
	@test -n "$(NDK_CLANG)" || { echo "android: no NDK clang; set ANDROID_NDK_HOME"; exit 1; }
	mkdir -p build/android
	ANDROID_NDK_HOME=$(ANDROID_NDK_HOME) BLOOD_CC=$(NDK_CLANG) $(BLOOD) build dam.main --target android-arm64 -o build/android/tinydam

# ---- Android library (android/build.sh; outputs in android/build/, not in git) ----
# android-host: the engine as a macOS cdylib, the JNI bridge and the Kotlin wrapper, then, with HOST_WAV set, the
# Mac JVM test (HOST_EXPECTED: `bin/tinydam transcribe --cpu` output to match).
# android-lib: libtinydam.so + libtinydam_jni.so for arm64-v8a (NDK, API 28, 16 KB pages) and android/build/tinydam.aar.
# android-apk: the demo app, android/build/tinydam-demo.apk, signed with ~/.android/debug.keystore (made if missing).
.PHONY: android-host android-lib android-apk
HOST_WAV ?=
HOST_EXPECTED ?=

android-host:
	sh android/build.sh host
	@if [ -n "$(HOST_WAV)" ]; then sh android/build.sh host-test $(HOST_WAV) $(HOST_EXPECTED); fi

android-lib:
	sh android/build.sh android
	sh android/build.sh aar

android-apk: android-lib
	sh android/build.sh apk
