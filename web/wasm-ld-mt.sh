#!/bin/sh
# The linker for the threaded WebAssembly build (web/build.sh sets BLOOD_WASM_LD to this). It runs wasm-ld with
# Blood's link line changed for one shared memory imported from the page: atomics on, the memory imported and
# shared (64 MiB to 1 GiB, as TinyASR's threaded build), and the globals a helper thread sets exported.
# WASM_LD names the real wasm-ld (default: wasm-ld on PATH, then Homebrew's).
set -e
real=${WASM_LD:-$(command -v wasm-ld || echo /opt/homebrew/bin/wasm-ld)}
n=$#
i=0
while [ $i -lt $n ]; do
    a=$1
    shift
    i=$((i + 1))
    case $a in
        --mllvm=-mattr=*) set -- "$@" "$a,+atomics" ;;
        --export-memory) set -- "$@" --import-memory ;;
        *) set -- "$@" "$a" ;;
    esac
done
exec "$real" "$@" --shared-memory --initial-memory=67108864 --max-memory=1073741824 \
    --export=__stack_pointer --export=__wasm_init_tls --export=__tls_size --export=__tls_align \
    --no-check-features
