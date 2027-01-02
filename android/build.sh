#!/bin/sh
# tinydam's Android library: the engine (src/, entry dam.web) as a Blood cdylib, the C ABI (c/dam.c over the
# engine's dam_web_* exports) and the JNI bridge (jni/dam_jni.c) as a second shared library, and the Kotlin
# wrapper (kotlin/). Everything goes to android/build/ (not in git).
#   android/build.sh host            engine .dylib + JNI .dylib + Kotlin classes, for the Mac JVM
#   android/build.sh host-test WAV [EXPECTED.txt] [--stream]
#                                    run test/HostTest.kt on the Mac JVM with models/; EXPECTED.txt is
#                                    `bin/tinydam transcribe --cpu` output (the library decodes on the CPU)
#   android/build.sh android         libtinydam.so + libtinydam_jni.so for arm64-v8a (NDK r28+, API 28, 16 KB pages)
#   android/build.sh aar             build/tinydam.aar from the android build and the Kotlin classes
#   android/build.sh apk             build/tinydam-demo.apk (demo/): needs the SDK's build-tools and a platform
# Env: BLOOD, JAVA_HOME, ANDROID_NDK_HOME (default ~/Library/Android/sdk/ndk/<newest>), KOTLIN_LIB (the Kotlin
# compiler's jars: default the ones Homebrew's Gradle ships).
set -e
cd "$(dirname "$0")/.."
ROOT=$PWD
BLOOD=${BLOOD:-$ROOT/.toolchain/blood-0.0.26/blood}
A=$ROOT/android
OUT=$A/build
VERSION=$(sed -n 's/^ *version: "\(.*\)"/\1/p' package.blood | head -1)
API=28
CFLAGS="-std=c11 -O2 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -DDAM_ENGINE_VERSION=\"$VERSION\""
JAVA_HOME=${JAVA_HOME:-$HOME/.sdkman/candidates/java/21.0.3-amzn}
KOTLIN_LIB=${KOTLIN_LIB:-$(brew --prefix gradle 2>/dev/null)/libexec/lib}

kotlin_cp() {
    # the compiler and what it loads, from the jars beside it (no download)
    cp=""
    for j in kotlin-compiler-embeddable kotlin-stdlib kotlin-script-runtime kotlin-reflect kotlin-daemon-embeddable \
             kotlinx-coroutines-core-jvm annotations; do
        f=$(ls "$KOTLIN_LIB"/$j-[0-9]*.jar 2>/dev/null | head -1)
        [ -n "$f" ] || { echo "build.sh: no $j jar in $KOTLIN_LIB (set KOTLIN_LIB)" >&2; exit 1; }
        cp="$cp${cp:+:}$f"
    done
    echo "$cp"
}

stdlib() { ls "$KOTLIN_LIB"/kotlin-stdlib-[0-9]*.jar | head -1; }

# kotlinc SRC... -d DIR, JVM 1.8 bytecode (what Android's D8 takes)
kotlinc() {
    "$JAVA_HOME/bin/java" -Xmx1g -cp "$(kotlin_cp)" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
        -no-stdlib -no-reflect -jvm-target 1.8 -nowarn "$@"
}

jni_sources="$A/c/dam.c $A/jni/dam_jni.c"

host() {
    mkdir -p "$OUT/host/classes"
    "$BLOOD" build dam.web --release --emit cdylib --emit-header "$OUT/host/dam_web.h" -o "$OUT/host/libtinydam.dylib"
    # shellcheck disable=SC2086
    cc $CFLAGS -shared -I"$A/include" -I"$OUT/host" -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/darwin" \
        $jni_sources -L"$OUT/host" -ltinydam -Wl,-rpath,@loader_path -o "$OUT/host/libtinydam_jni.dylib"
    kotlinc -cp "$(stdlib)" -d "$OUT/host/classes" "$A/kotlin/dev/tinydam/TinyDam.kt" "$A/test/HostTest.kt"
}

# the test's model folder: links to models/ of this checkout
host_model() {
    m=$OUT/host/model
    mkdir -p "$m"
    for f in ar.tzf silero_vad.onnx; do
        [ -f "$ROOT/models/$f" ] || { echo "build.sh: no models/$f" >&2; exit 1; }
        ln -sf "$ROOT/models/$f" "$m/$f"
    done
}

host_test() {
    [ -f "$OUT/host/libtinydam_jni.dylib" ] || host
    host_model
    "$JAVA_HOME/bin/java" -Djava.library.path="$OUT/host" -cp "$OUT/host/classes:$(stdlib)" HostTestKt "$OUT/host/model" "$@"
}

ndk() {
    if [ -z "$ANDROID_NDK_HOME" ]; then
        ANDROID_NDK_HOME=$(ls -d "$HOME"/Library/Android/sdk/ndk/* 2>/dev/null | sort -V | tail -1)
    fi
    [ -d "$ANDROID_NDK_HOME" ] || { echo "build.sh: no Android NDK (set ANDROID_NDK_HOME)" >&2; exit 1; }
    export ANDROID_NDK_HOME ANDROID_NDK_ROOT=$ANDROID_NDK_HOME
    TC=$(ls -d "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/* | head -1)/bin
}

android() {
    ndk
    L=$OUT/android/jniLibs/arm64-v8a
    mkdir -p "$L"
    BLOOD_CC="$TC/clang" "$BLOOD" build dam.web --release --emit cdylib --target android-arm64 \
        --emit-header "$OUT/android/dam_web.h" -o "$L/libtinydam.so"
    # shellcheck disable=SC2086
    "$TC/aarch64-linux-android$API-clang" $CFLAGS -shared -I"$A/include" -I"$OUT/android" $jni_sources \
        -L"$L" -ltinydam -Wl,--no-undefined -Wl,-z,max-page-size=16384 -Wl,-soname,libtinydam_jni.so \
        -o "$L/libtinydam_jni.so"
    # 16 KB pages (Android 15+ devices): every LOAD segment aligned to 2**14 or more
    for so in "$L"/*.so; do
        for al in $("$TC/llvm-readelf" -lW "$so" | awk '$1 == "LOAD" { print $NF }'); do
            if [ $((al)) -lt 16384 ]; then echo "build.sh: $so has a LOAD segment aligned to $al, not 16 KB" >&2; exit 1; fi
        done
        echo "$so: 16 KB aligned, needs $("$TC/llvm-readelf" -dW "$so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')"
    done
}

aar() {
    L=$OUT/android/jniLibs/arm64-v8a
    [ -f "$L/libtinydam_jni.so" ] || { echo "build.sh: run 'android/build.sh android' first" >&2; exit 1; }
    t=$OUT/aar
    rm -rf "$t" && mkdir -p "$t/classes" "$t/jni/arm64-v8a"
    kotlinc -cp "$(stdlib)" -d "$t/classes" "$A/kotlin/dev/tinydam/TinyDam.kt"
    (cd "$t/classes" && "$JAVA_HOME/bin/jar" cf ../classes.jar .)
    rm -rf "$t/classes"
    cp "$L"/*.so "$t/jni/arm64-v8a/"
    cp "$A/aar/AndroidManifest.xml" "$t/"
    cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$t/" 2>/dev/null || true
    rm -f "$OUT/tinydam.aar"
    (cd "$t" && zip -qr "$OUT/tinydam.aar" .)
    echo "$OUT/tinydam.aar (the app also needs org.jetbrains.kotlin:kotlin-stdlib)"
}

# The demo APK without Gradle: aapt2, d8, zipalign and apksigner from the SDK's build-tools, android.jar from a platform.
apk() {
    SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
    BT=$(ls -d "$SDK"/build-tools/* 2>/dev/null | sort -V | tail -1)
    PLAT=$(ls -d "$SDK"/platforms/android-* 2>/dev/null | sort -V | tail -1)
    if [ -z "$BT" ] || [ -z "$PLAT" ]; then
        echo "build.sh: the APK needs the SDK's build-tools and a platform (not installed in $SDK):" >&2
        echo "  sdkmanager 'build-tools;35.0.0' 'platforms;android-35'   (sdkmanager: cmdline-tools;latest)" >&2
        exit 1
    fi
    L=$OUT/android/jniLibs/arm64-v8a
    [ -f "$L/libtinydam_jni.so" ] || { echo "build.sh: run 'android/build.sh android' first" >&2; exit 1; }
    t=$OUT/apk
    rm -rf "$t" && mkdir -p "$t/classes" "$t/dex" "$t/pkg/lib/arm64-v8a"
    J=$PLAT/android.jar
    kotlinc -cp "$J:$(stdlib)" -d "$t/classes" "$A/kotlin/dev/tinydam/TinyDam.kt" \
        "$A/demo/dev/tinydam/demo/MainActivity.kt"
    "$BT/d8" --release --min-api $API --lib "$J" --output "$t/dex" $(find "$t/classes" -name '*.class') "$(stdlib)"
    # the launcher icon and the logo at the top: the دم mark of the page (site/brand)
    mkdir -p "$t/res/mipmap-xxhdpi" "$t/res/drawable-xxhdpi" "$t/flat"
    cp "$ROOT/site/brand/apple-touch-icon.png" "$t/res/mipmap-xxhdpi/ic_launcher.png"
    cp "$ROOT/site/brand/logo-dark.png" "$t/res/drawable-xxhdpi/logo.png"
    "$BT/aapt2" compile -o "$t/flat" "$t/res/mipmap-xxhdpi/ic_launcher.png" "$t/res/drawable-xxhdpi/logo.png"
    "$BT/aapt2" link -o "$t/base.apk" --manifest "$A/demo/AndroidManifest.xml" -I "$J" \
        --min-sdk-version $API --target-sdk-version 35 "$t"/flat/*.flat
    cp "$L"/*.so "$t/pkg/lib/arm64-v8a/"
    cp "$t/dex/classes.dex" "$t/pkg/"
    (cd "$t/pkg" && zip -q "$t/base.apk" classes.dex && zip -q -0 "$t/base.apk" lib/arm64-v8a/*.so)
    # native libraries stored, on 16 KB boundaries, so the phone maps them from the APK
    "$BT/zipalign" -f -P 16 4 "$t/base.apk" "$t/aligned.apk"
    KS=$HOME/.android/debug.keystore
    if [ ! -f "$KS" ]; then
        mkdir -p "$HOME/.android"
        "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
            -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
    fi
    "$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --out "$OUT/tinydam-demo.apk" \
        "$t/aligned.apk"
    echo "$OUT/tinydam-demo.apk"
}

what=${1:-host}
[ $# -gt 0 ] && shift
case "$what" in
host) host ;;
host-test) host_test "$@" ;;
android) android ;;
aar) aar ;;
apk) apk ;;
*) echo "usage: android/build.sh host | host-test WAV [EXPECTED.txt] | android | aar | apk" >&2; exit 2 ;;
esac
