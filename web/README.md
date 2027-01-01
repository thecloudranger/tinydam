# tinydam in the browser

`web/build.sh` builds two WebAssembly files into `web/dist/` (not in git):

- `tinydam.wasm`: one thread. Imports only `env.now`.
- `tinydam-mt.wasm`: the same engine with helper threads on one shared memory. Imports `env.memory`, `env.now` and
  `env.parallel_for`. The page must be cross-origin isolated (COOP `same-origin`, COEP `require-corp`).

Both compute what native tinydam computes with `TINYDAM_KERNEL=wasm`: the arithmetic of TinyASR's plain
WebAssembly build, so the words and their times are the same as `tinyasr.wasm` gives.

`tinydam-worker.js` runs either file in a web worker. It takes the same messages as the TinyASR worker of the Hams
page (`init`, `model`, `start`, `audio`, `stop`, `file`) and answers with the same ones (`ready`, `loaded`,
`events`, `stopped`, `progress`, `filedone`, `error`). The threaded build uses TinyASR's `helper.js` for its helper
threads. Only C kernels (`src/cpu/web.c`) run on helpers; Blood code runs on the worker's own thread.

The threaded build links with `web/wasm-ld-mt.sh` (needs `wasm-ld` from LLVM 23, e.g. Homebrew's `lld`).

## Checks in Node

`web/node/harness.mjs` runs a worker script in Node the way a page does, in file or live mode, and writes the words
and live events as JSON. `web/node/cmp.mjs` compares two results word by word (text and times).

```
web/build.sh
node web/node/harness.mjs --worker web/tinydam-worker.js --wasm web/dist/tinydam.wasm \
  [--mt web/dist/tinydam-mt.wasm --threads 4] --model models/ar.tzf --vad models/silero_vad.onnx \
  --mode both --out /tmp/out testdata/web/majed.wav:ar-Gulf
node web/node/cmp.mjs GOLD.json /tmp/out/majed.json [--live]
```

Live mode holds the page clock at 0 unless `--real-clock`, so live results do not depend on the machine's speed.
