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

Speaker labels: the worker takes `spkmodel {buf}` (the CAM++ model as tinydam's 16-bit file,
`models/campplus-16k-common-advanced.campp16`; only the file with the SHA-256 in `src/speakers/diar.blood` is
accepted) and then `speakers: "auto"` (or a count 1..12) in `file` and `start`. A file's words are followed by a
`speakers` event (a speaker per word, and the turns); in a live session each commit has a provisional `speaker`, and
the finish events end with a `speakers` event giving the final label of every committed word. This is what
`tinydam transcribe --speakers` and `tinydam live --speakers` compute with `TINYDAM_KERNEL=wasm` (CAM++ then runs in
the C kernels of `src/cpu/spk.h`, a multiply and then an add per step, the same on any number of threads).

Models with the end-of-turn head (the English model `en-es-it-pt.tzf`): the head's cuts in a file depend on how much
of it has been heard, so `dam_web_file_next` cuts the recording as TinyASR's page worker feeds it, 5 s at a time with
the pieces taken after each (`FEED` in `src/web.blood`). Natively, `TINYDAM_FEED=80000 tinydam transcribe ...` does the
same, for checks; without it a file is cut as heard whole, as TinyASR's `Transcription` fed all at once.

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

With `--spk-model models/campplus-16k-common-advanced.campp16 --speakers auto` the harness also records the labels;
`web/node/cmp-spk.mjs` compares them with native tinydam's (`file` against `transcribe --speakers auto --format tsv`,
`live` against `live --speakers auto --events`, `turns` against `diarize`, all with `TINYDAM_KERNEL=wasm`), and
`cmp-spk.mjs agree` gives the share of speech time two runs label alike.

Live mode holds the page clock at 0 unless `--real-clock`, so live results do not depend on the machine's speed.

## English words (not on the page yet)

The engine exports what `--mix-words` needs: `dam_web_mix_load(h, bytes, lang, err)` loads the English model into
the Arabic engine `h`, `dam_web_mix_set(h, on)` turns it on, and after the last `dam_web_file_next`,
`dam_web_file_mix(h)` returns all the file's words again with the English ones in (0 when off). The page does not use
them yet. It would need a switch in `site/app.js`, the English model downloaded (32 MB) even when the Arabic one is the
only one in use, a second copy of it in the Arabic engine's memory (the English engine's copy cannot be shared), the
worker replacing the committed words with the `dam_web_file_mix` result, a harness check against
`tinydam transcribe --mix-words` with `TINYDAM_KERNEL=wasm`, and a new service-worker cache name.
