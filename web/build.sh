#!/bin/sh
# Builds tinydam for the browser into web/dist: tinydam.wasm (one thread) and tinydam-mt.wasm (helper threads on a
# shared memory; the page must be cross-origin isolated). Both compute what TINYDAM_KERNEL=wasm computes natively.
#   web/build.sh            both builds
#   web/build.sh st | mt    one of them
set -e
cd "$(dirname "$0")/.."
BLOOD=${BLOOD:-.toolchain/blood-0.0.26/blood}
mkdir -p web/dist
what=${1:-all}
if [ "$what" = all ] || [ "$what" = st ]; then
    "$BLOOD" build dam.web --target wasm32-unknown-unknown --emit cdylib -o web/dist/tinydam.wasm
fi
if [ "$what" = all ] || [ "$what" = mt ]; then
    # the same package, its C compiled with DAM_WEB_MT, in a scratch folder
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/tinydam-mt.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    sed 's/"-Wno-c23-extensions"\]/"-Wno-c23-extensions", "-DDAM_WEB_MT"]/' package.blood > "$tmp/package.blood"
    grep -q DAM_WEB_MT "$tmp/package.blood"
    cp -R src "$tmp/src"
    out=$PWD/web/dist/tinydam-mt.wasm
    (cd "$tmp" && BLOOD_WASM_LD="$OLDPWD/web/wasm-ld-mt.sh" "$OLDPWD/$BLOOD" build dam.web --target wasm32-unknown-unknown --emit cdylib -o "$out")
fi
