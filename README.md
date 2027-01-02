<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img alt="tinydam" src="docs/logo-light.png" width="340">
  </picture>
</p>

<h3 align="center">Arabic and English speech to text on your Mac.<br>Two hours of audio in 41 seconds.</h3>

<p align="center" dir="rtl"><b>tinydam</b> يحوّل الكلام العربي والإنجليزي إلى نص على جهاز الماك، بالفصحى وإحدى عشرة لهجة.<br>ساعتان من الصوت في ٤١ ثانية، وكل شيء يعمل على جهازك دون رفع أي ملف.</p>

<p align="center">
<a href="https://github.com/thecloudranger/tinydam/releases/latest"><img alt="release v0.1.0" src="https://img.shields.io/badge/release-v0.1.0-c8102e?style=flat-square&labelColor=1c1d1f"></a> <a href="https://blood-lang.org"><img alt="written in Blood" src="https://img.shields.io/badge/written%20in-Blood-c8102e?style=flat-square&labelColor=1c1d1f"></a> <img alt="macOS Apple silicon" src="https://img.shields.io/badge/macOS-Apple%20silicon-6e0a1a?style=flat-square&labelColor=1c1d1f"> <img alt="GPU Metal" src="https://img.shields.io/badge/GPU-Metal-6e0a1a?style=flat-square&labelColor=1c1d1f"> <a href="https://huggingface.co/TelegramMessenger/TinyASR"><img alt="models TinyASR" src="https://img.shields.io/badge/models-TinyASR-a45a3a?style=flat-square&labelColor=1c1d1f"></a> <a href="LICENSE"><img alt="license Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-a45a3a?style=flat-square&labelColor=1c1d1f"></a>
</p>

<p align="center">
  <a href="https://thecloudranger.github.io/tinydam/">Try it in your browser</a> ·
  <a href="https://huggingface.co/pandanlabs/tinydam">Hugging Face</a> ·
  <a href="#install">Install</a> ·
  <a href="#use">Use</a> ·
  <a href="#arabic-and-english-in-one-recording">Arabic + English</a> ·
  <a href="#speakers">Speakers</a> ·
  <a href="#live">Live</a> ·
  <a href="#captions-for-a-tab">Tab captions</a> ·
  <a href="#use-it-in-your-app">In your app</a> ·
  <a href="#results">Results</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#credits-and-license">Credits</a>
</p>

<p align="center"><img alt="tinydam vs TinyASR's Rust: up to 2.5x faster on the same CPU" src="docs/hero.png" width="100%"></p>

Give it a recording, or talk to it. tinydam runs [TinyASR](https://github.com/dkaraush/tinyasr)'s speech models on the Mac's GPU through Metal, or on the CPU, so there is no API key and no per-minute bill.

- **Arabic:** Modern Standard Arabic and eleven dialects, from Egyptian and Levantine to Gulf, Maghrebi and Sudanese.
- **English**, plus Spanish, Italian and Portuguese.
- **Both in one recording** with `--mix`, for meetings that switch between Arabic and English.
- **Who spoke when**, with a 14 MB speaker model that ships with the release.
- **Live** from the microphone.

tinydam is written from scratch in [Blood](https://blood-lang.org). It writes exactly the text TinyASR's own Rust program writes, and it is inspired by Blood ports of TinyASR.

## What you need

- A Mac with Apple silicon (M1 or later), on macOS 15 or later.
- About 65 MB of disk for the program and the Arabic model, 105 MB with the English model too.
- Audio as 16 kHz mono 16-bit WAV. `ffmpeg` converts anything else:

```sh
ffmpeg -i talk.mp3 -ac 1 -ar 16000 -c:a pcm_s16le talk.wav
```

## Install

Download `tinydam-macos-arm64.tar.gz` and `SHA256SUMS` from the latest release, then:

```sh
shasum -a 256 -c SHA256SUMS --ignore-missing
tar xzf tinydam-macos-arm64.tar.gz
```

The archive unpacks to a `tinydam-0.1.0` folder with the `tinydam` program and the 16-bit speaker model (`campplus-16k-common-advanced.campp16`, 14 MB). tinydam checks the speaker model's SHA-256 each time it loads it.

The program is signed ad hoc, not notarized. If macOS refuses to open it, clear the download flag with `xattr -d com.apple.quarantine tinydam`.

Get the speech models and the voice detector from TinyASR's model page. You need the English model only for English or mixed recordings:

```sh
mkdir -p models && cd models
curl -LO https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ar.tzf.gz
curl -LO https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz
curl -LO https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz
gunzip ar.tzf.gz en-es-it-pt.tzf.gz silero_vad.onnx.gz
```

tinydam was tested with these files:

| File | SHA-256 |
|---|---|
| `ar.tzf` | `9d7104277ee5cb5e6e2b66ad135ea1eea841ea43b1eb4108227e1ad47bcfaf41` |
| `en-es-it-pt.tzf` | `93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3` |
| `silero_vad.onnx` | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` |

Keep `silero_vad.onnx` next to the models, or pass `--vad-model PATH`.

## Use

Transcribe a file:

```sh
tinydam transcribe models/ar.tzf talk.wav --lang ar
```

Choose the dialect with `--lang`: `ar` (Modern Standard Arabic), `ar-EG`, `ar-Levantine`, `ar-Gulf`, `ar-IQ`, `ar-MA`, `ar-DZ`, `ar-TN`, `ar-LY`, `ar-SD`, `ar-YE` or `ar-MR`.

English:

```sh
tinydam transcribe models/en-es-it-pt.tzf meeting.wav --lang en
```

## Arabic and English in one recording

For a meeting that opens with Arabic greetings and carries on in English:

```sh
tinydam transcribe models/ar.tzf meeting.wav --lang ar --mix models/en-es-it-pt.tzf:en
```

tinydam cuts the recording at pauses and runs both models on each piece. It keeps the text of the model that is surer of its words. A sentence that switches language in the middle goes to one model as a whole.

For English words inside Arabic sentences, such as "راجع الـ bearing stiffener":

```sh
tinydam transcribe models/ar.tzf note.wav --lang ar --mix-words models/en-es-it-pt.tzf:en
```

tinydam transcribes the recording in Arabic first. Then it looks for places where the Arabic model likely missed words: 2 s or more of speech with no words, and a lone article "ال" with the words after it. Only those places are decoded again, by both models, and the English words are kept where the English model is surer of them. A letter name followed by a number becomes a code, so "سي ٢٧" is written C27 and "جي أربعة" G4. Where the Arabic model missed nothing, the text stays exactly as it was.

## Speakers

Label who speaks:

```sh
tinydam transcribe models/ar.tzf talk.wav --lang ar --speakers auto --speaker-model campplus-16k-common-advanced.campp16
```

With `auto`, tinydam decides how many people speak, up to 12. `--speakers 3` asks for exactly three.

### Other options

| Option | What it does |
|---|---|
| `--format text\|tsv\|srt\|vtt` | Plain text, words with times, or subtitles. With speakers on, SRT and VTT say who speaks. |
| `--beam 4` | TinyASR's beam search. About 1 point fewer word errors, for 1.3 to 1.7 times the time on the GPU. Not with `--mix`. |
| `--cpu` | Runs on the CPU with TinyASR's int8 arithmetic. The text matches TinyASR's CPU output. |
| `tinydam diarize` | Prints speaker turns only, as RTTM. |

## Live

From the microphone:

```sh
tinydam live models/ar.tzf --lang ar --partials
```

Live mode works with the Arabic and the English model. It prints each sentence once it is final. With `--partials` it also shows the words as they arrive. On the GPU it uses beam 4, as TinyASR's live session does. `--wav FILE.wav` plays a file through it instead of the microphone.

With `--cpu`, and on Android, live mode decodes with greedy search, as `transcribe` does, and waits longer between passes as the sentence grows, so the passes decode at most about 6 times the audio. `--beam N` sets the beam on either. On Android it runs on one thread unless `BLOOD_THREADS` says otherwise, because one thread was the fastest on both phones.

Live mode on a 25 s and a 120 s clip of Arabic speech, read at real-time pace (`--wav --sim --partials`). The real-time factor counts decoding time only. The last column is the time from the end of the audio to the last sentence's final text.

| Device | Real-time factor, 25 s / 120 s | First partial | Last final |
|---|---|---|---|
| Mac, M1 Pro, `--cpu` | 0.10 / 0.09 | 0.67 / 0.69 s | 0.38 / 0.66 s |
| Samsung Galaxy Z Fold 8, 1 thread | 0.18 / 0.18 | 0.67 / 0.68 s | 0.46 / 1.02 s |
| Samsung Galaxy Z Fold 8, 8 threads | 0.23 / 0.21 | 0.71 / 0.70 s | 0.51 / 1.12 s |
| Nothing Phone 3a Pro, 1 thread | 0.36 / 0.37 | 0.75 / 0.75 s | 0.61 / 1.77 s |
| Nothing Phone 3a Pro, 8 threads | 0.91 / 0.83 | 0.91 / 0.96 s | 2.72 / 4.52 s |

Before this schedule, `--cpu` on the Mac decoded the 120 s clip with a real-time factor of 0.69.

## Captions for a tab

[captions.html](https://thecloudranger.github.io/tinydam/captions.html) shows live Arabic captions for the sound of another browser tab, such as a news stream. Press "Caption a tab", pick the tab and keep "Share with tab audio" switched on. It needs Chrome or Edge on a computer.

The page shows the last three lines right to left. "Float the captions" moves them into a small window that stays on top of the video. "Save transcript" downloads the finished lines as a .txt file, each with its time of day. The tab's sound goes through the same live engine as the microphone and stays on the device.

The code is in two small modules with no page globals: `site/cap/audio.js` gets the audio (a shared tab, or a file played in real time) and resamples it to 16 kHz, and `site/cap/view.js` draws the lines and keeps the transcript. `captions.html?src=clip.wav&mute` plays a file through the same path, for tests.

## Use it in your app

tinydam is one program that prints to stdout, so any app can run it in the background and read the result. Nothing leaves the machine.

**Subtitles for a video:**

```sh
ffmpeg -i lecture.mp4 -ac 1 -ar 16000 -c:a pcm_s16le lecture.wav
tinydam transcribe models/ar.tzf lecture.wav --lang ar --format srt > lecture.srt
```

**A folder of recordings:**

```sh
for f in calls/*.wav; do
  tinydam transcribe models/ar.tzf "$f" --lang ar-Gulf --format text > "${f%.wav}.txt"
done
```

**Word times for search or highlighting.** `--format tsv` prints one word per line: start and end in milliseconds, then the word. With `--speakers`, a speaker number comes before the word:

```
0	320	1	رح
320	840	1	تعطيني
1280	1800	1	منافع
```

**From your code.** Python:

```python
import subprocess

cmd = ["tinydam", "transcribe", "models/ar.tzf", "call.wav",
       "--lang", "ar-EG", "--format", "tsv"]
out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
words = [line.split("\t") for line in out.splitlines()]
```

Swift, in a Mac app:

```swift
let p = Process()
p.executableURL = URL(fileURLWithPath: "/usr/local/bin/tinydam")
p.arguments = ["transcribe", modelPath, wavPath, "--lang", "ar", "--format", "srt"]
let pipe = Pipe()
p.standardOutput = pipe
try p.run()
let srt = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
p.waitUntilExit()
```

tinydam exits with 0 when it succeeds. Errors go to stderr.

**Live captions in your app.** `tinydam live --events` prints one line per event, tab-separated, so your app can show the words as people speak. `F` is a final sentence, with its start and end in seconds:

```
F	8.00	0.00	6.80	رح تعطيني منافع دراسية، منافع مالية...
```

**In a web page.** The WebAssembly build runs in the visitor's browser, with no server. The [demo page](https://thecloudranger.github.io/tinydam/) is a working example: its code is in [`site/`](site), and [`web/README.md`](web/README.md) describes the worker's messages.

## Results

<p align="center"><img alt="tinydam results card" src="docs/results.png" width="100%"></p>

We measured on a MacBook Pro with an M1 Pro and 16 GB of memory. Times cover the whole run, loading the models included. The Arabic recordings are public YouTube videos, from 12 minutes to 2 hours long. The English recordings are two work meetings, which we don't publish.

### Speed and accuracy

We measured word error rate (WER) against reference transcripts made with Whisper, after removing diacritics and punctuation and folding letter variants. Whisper makes its own mistakes, so use these numbers to compare settings, not as absolute accuracy.

| Recording | Length | GPU time | CPU time | WER | WER with `--beam 4` |
|---|---|---|---|---|---|
| Street interviews, Amman | 12 min | 4.8 s | 5.8 s | 46.7% | 45.0% |
| Street food, Cairo | 12 min | 4.8 s | 6.0 s | 48.0% | 42.0% |
| TV interview, markets | 12 min | 6.4 s | 8.8 s | 31.8% | 30.5% |
| Debate, four speakers | 18 min | 7.3 s | 7.4 s | 20.7% | 19.7% |
| Podcast, Gulf dialect | 20 min | 6.6 s | 7.8 s | 58.1% | 56.2% |
| Podcast, Sudanese dialect | 45 min | 15.7 s | 16.8 s | 41.8% | 39.2% |
| Economy interview, Emirati | 55 min | 18.4 s | 17.3 s | 29.4% | 28.9% |
| News panel, eight speakers | 60 min | 20.9 s | 20.4 s | 15.2% | 14.4% |
| Tech podcast, Cairo | 122 min | 40.9 s | 46.1 s | 67.5% | 66.4% |

WER is for the GPU path; `--cpu` is within a point. Dialect podcasts that mix in English words score worst.

### English and mixed recordings

| Recording | Length | GPU | CPU | WER | WER with `--mix` |
|---|---|---|---|---|---|
| Meeting, English with Arabic greetings | 61 min | 41 s | 21 s | 15.7% | 16.0% |
| Meeting, English with Arabic small talk | 102 min | 61 s | 37 s | 10.8% | 11.0% |

WER here counts English words only, against the Whisper English transcript, so the Arabic pieces that `--mix` writes in Arabic count as errors. On Arabic-only recordings (the debate and the TV interview), `--mix` gives exactly the same text as Arabic alone. `--mix` takes 1.5 to 1.7 times as long as one model.

### English words inside Arabic sentences

We have no real recordings of this yet. The test clips are three Egyptian Arabic sentences with English engineering terms, about 7 s each, made with the macOS text-to-speech voices Majed and Samantha and joined word group by word group. Real speech has no such clean joins, so treat these numbers as a first check.

| Clip | English words in it | Arabic alone | `--mix` | `--mix-words` on the GPU | `--mix-words --cpu` |
|---|---|---|---|---|---|
| A request, then a sentence in English | 9 | 0 | 0 | 9 | 9 |
| Comparing codes like C27 and C72 | 6 | 0 (no text at all) | 3, C27 and C72 run together as C272, no Arabic | 4, one of the three Arabic words | 3 |
| Two English terms after "الـ" | 4 | 0 | 0 | 2, and "plate girder" as "play gurder" | 2, and "play gurder" |

Arabic-only recordings keep their text. On the 90 s clips of the street interviews, the debate, the news panel, the economy interview and the Sudanese podcast, `--mix-words` changed no word, on the GPU and with `--cpu`, and on the 90 s clips the time stayed within run-to-run noise (medians of three runs 5% faster to 2% slower). On the 9 s Gulf clip it took 107 ms instead of 99 ms on the GPU. On the 18 min debate it changed no word and took 7.8 s instead of 7.5 s. On the 60 min news panel it changed the text in 12 places, most of them English words added where the Arabic model had written nothing for 2 s or more of speech, and two Arabic words replaced; we have not checked these against the audio. It took 21.2 s instead of 19.8 s.

On the mixed clips, `--mix-words` takes 3 to 4 times as long: 0.2 to 0.3 s instead of 0.08 s on the Mac.

### Matching TinyASR

tinydam's text is byte-identical to TinyASR's Rust program at commit c2e03f2. The GPU path matches its f32 output, `--cpu` matches its int8 output, and beam 4 matches too.

On the same CPU, tinydam is 1.3 to 2.5 times as fast as TinyASR's Rust, and 5.7 to 7.7 times as fast when it uses the GPU.

### Speaker labels

Diarization error rate (DER) is the share of speech that is missed, or given to the wrong speaker, measured against the reference transcripts' speaker labels with 0.25 s of slack at each change.

| Recording | Speakers | Found | DER |
|---|---|---|---|
| Tech podcast, Cairo | 3 | 3 | 4.1% |
| News panel | 8 | 8 | 5.8% |
| Debate | 4 | 4 | 8.1% |
| Economy interview, Emirati | 2 | 2 | 14.9% |
| Podcast, Sudanese dialect | 2 | 2 | 17.2% |
| Street interviews, Amman | 4 | 4 | 23.5% |
| Street food, Cairo | 6 | 6 | 48.8% |
| TV interview, markets | 2 | 2 | 3.2% |

Speaker labels add about 30 seconds per hour of audio. Noisy street recordings, with passers-by talking in the background, are the weak case.

## Build from source

You need Blood 0.0.26 and Xcode's command line tools.

```sh
make build   # bin/tinydam
make test
```

`web/` builds tinydam for the browser as WebAssembly, on one thread or several. See [web/README.md](web/README.md).

### Android

With the Android NDK installed:

```sh
make android       # build/android/tinydam, for arm64 phones
make android-lib   # the library for apps: android/build/tinydam.aar
make android-apk   # a demo app: android/build/tinydam-demo.apk
```

The Android program runs on the CPU. `live` reads a file with `--wav`, since it has no microphone. Copy it to the phone with the model and run it from `adb shell`:

```sh
adb push build/android/tinydam models/ar.tzf models/silero_vad.onnx /data/local/tmp/
adb shell "cd /data/local/tmp && ./tinydam transcribe ar.tzf clip.wav --lang ar"
```

A 120 s Arabic clip took 4.8 s on the Samsung Galaxy Z Fold 8 with 8 threads, and 12.2 s on the Nothing Phone 3a Pro with 1 thread (14 to 16 s with 8). The demo app picks a file or records 20 s and shows the text right to left, with speaker labels if you want them. A 25 s clip took 0.8 s on the Fold and 0.9 s on the Nothing. The demo app's English words switch does what `--mix-words` does. On the phones, `--mix-words` took 0.3 to 0.6 s on the 7 s mixed clips on the Fold instead of 0.1 to 0.2 s, and 1.1 to 2.8 s on the Nothing instead of 0.5 to 0.7 s. On two 90 s Arabic clips it changed no word and the time stayed within run-to-run noise. See [android/README.md](android/README.md).

To make the 16-bit speaker model yourself, download `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` from sherpa-onnx's [speaker recognition models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) and run:

```sh
tinydam campp16 3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx campplus-16k-common-advanced.campp16
```

`--speaker-model` also takes the ONNX file as it is.

## Limits

- Runs on macOS with Apple silicon, and on arm64 Android phones on the CPU (built from source). The Android program has no microphone: `live` takes `--wav`, or an app feeds it through the library.
- Reads only WAV: 16 kHz, mono, 16-bit.
- Tested with the Arabic and the English model. TinyASR publishes 38 language models. Ten more use the same kind of encoder and will likely work, but are untested. The rest use a newer encoder that tinydam does not read yet.
- Without `--mix-words`, English words inside Arabic sentences come out in Arabic letters or not at all, and `--mix` cannot split a sentence between the two languages. `--mix-words` is tested on text-to-speech clips only. It misses English words that the Arabic model wrote in Arabic letters with no pause and no lone "ال" before them. On the phones, with their CPU arithmetic, the third clip lost "plate girder" and the second wrote "grid G4" as "gridge four".
- Speaker labels tell voices apart. They don't say who the speakers are.

## Credits and license

tinydam follows [TinyASR](https://github.com/dkaraush/tinyasr) by Telegram, as of commit [c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) (29 December 2026). The speech models are [TinyASR's](https://huggingface.co/TelegramMessenger/TinyASR). Speaker labels use the CAM++ model from [3D-Speaker](https://github.com/modelscope/3D-Speaker). See [NOTICE](NOTICE).

tinydam is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
