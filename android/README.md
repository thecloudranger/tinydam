# tinydam for Android

The engine (`src/`, entry `dam.web`) built as a shared library, a small C ABI over its `dam_web_*` exports, a JNI
bridge and a Kotlin wrapper, packed as an `.aar`. Outputs go to `android/build/` (not in git).

| File | What |
|---|---|
| `include/dam.h` | the C ABI: `dam_create(model_dir)`, `dam_transcribe_pcm16(h, samples, n, rate)`, `dam_text`, `dam_word_*`, `dam_words_json`, `dam_stream_begin/feed_pcm16/finish`, `dam_destroy`, `dam_version`; speakers: `dam_speakers_load(path)`, `dam_transcribe_pcm16_speakers(..., DAM_SPEAKERS_AUTO \| N)`, `dam_word_speaker`, `dam_turn_*`, `dam_speakers_ms`, `dam_stream_speakers`; English words (ABI 3): `dam_mix_load(path, "en")`, `dam_mix_enable(on)`, `dam_mix_ms` |
| `c/dam.c` | that ABI over the engine exports (what `web/tinydam-worker.js` does for a file) |
| `jni/dam_jni.c` | the natives of `dev.tinydam.TinyDam` (C11) |
| `kotlin/.../TinyDam.kt` | `TinyDam.open(modelDir)`, `transcribe(ShortArray, sampleRate, speakers)`, `loadSpeakers(path)`, `streamBegin(speakers)`, `close()`; `loadEnglish(path)`, `setEnglish(on)`; a `Result` has `words` (each with its `speaker`), `turns`, `speakerMillis` and `englishMillis` |
| `test/HostTest.kt` | the same wrapper on the Mac JVM, against `bin/tinydam transcribe --cpu` (with `--speakers=SPK.campp16 --speakers-expected=TEXT`, against `--speakers auto`; with `--english=en-es-it-pt.tzf`, against `--mix-words`) |
| `demo/` | one-screen demo app: pick audio or record 20 s, Arabic text right to left, Speakers Off / Auto / 2 / 3, English words Off / On, Copy, time taken |

```sh
make android-host HOST_WAV=clip.wav HOST_EXPECTED=clip.txt   # clip.txt: bin/tinydam transcribe ... --lang ar --cpu
make android-lib                                             # arm64 .so pair + android/build/tinydam.aar
make android-apk                                             # + demo APK android/build/tinydam-demo.apk
```

## The demo app

`dev.tinydam.demo` ("tinydam"), minSdk 28, arm64-v8a, built with aapt2/d8/zipalign/apksigner (no Gradle) and signed
with the local debug key `~/.android/debug.keystore` (made on the first build; never in git).

The app cannot read `/data/local/tmp` or `Download/` (app sandbox, scoped storage), so the model goes into the
app's own external folder. Install, start it once (that makes the folder), then push the model:

```sh
adb install -r android/build/tinydam-demo.apk
adb shell am start -n dev.tinydam.demo/.MainActivity
D=/sdcard/Android/data/dev.tinydam.demo/files/model
adb shell mkdir -p $D
adb push models/ar.tzf models/silero_vad.onnx $D/
adb shell pm grant dev.tinydam.demo android.permission.RECORD_AUDIO   # or tap Allow on first Record
# speaker labels: the 14 MB CAM++ model from tinydam's release
adb push campplus-16k-common-advanced.campp16 $D/
# English words: TinyASR's English model (37 MB)
adb push models/en-es-it-pt.tzf $D/
```

The screen: **Pick audio** (the system picker; a 16-bit PCM WAV is read directly, anything else Android decodes,
e.g. m4a/AAC or mp3, goes through MediaExtractor + MediaCodec; stereo is averaged, other rates are resampled by the
engine), **Record 20 s** (16 kHz mono), the Arabic text, right to left and selectable, with **Copy**, and "25 s of
audio in X s". **Speakers** (Off, Auto, 2, 3) loads the speaker model the first time it is on and shows the text in
turns, "المتحدث ١: ...", each label in its own colour; Copy keeps the labels, and the timing line adds the speaker
pass ("speakers 2.1 s (2)"). **English words** (Off, On) loads `en-es-it-pt.tzf` the first time it is on and keeps
English words inside the Arabic sentences, as `tinydam transcribe --mix-words`; the timing line adds the time they
took ("English words 0.3 s"). The screen stays on while the app is open; the engine runs off the UI thread.

Testing without taps: put a file in the app's folder and pass its path; the text and timing go to logcat, tag
`DamDemo`:

```sh
F=/sdcard/Android/data/dev.tinydam.demo/files
adb push clip.wav $F/
adb shell am start -S -n dev.tinydam.demo/.MainActivity --es wav $F/clip.wav [--es speakers auto|2|off] [--es english on|off] [--es snap NAME]
adb logcat -s DamDemo       # "model load N ms", "audio=25.00s ms=N rtf=R", "text: ..."
                            # with speakers: "speakers=2 turns=4 spk_ms=N" and the turns
                            # with English words: "english=on en_ms=N"
                            # after Record: "mic peak=N rms=N"
adb pull $F/NAME.png        # --es snap: the text as the app lays it out, drawn off screen (works with the phone locked)
```

`-S` stops the app first, so the file is read even when the app is open. With the screen off, Android freezes the
app once it is in the background, so a long file may not finish until the app is in front again.

Notes:

- The library decodes on the CPU, so its text is that of `tinydam transcribe --cpu` (the Metal path can differ by a
  word or a comma).
- An engine is pinned to the thread that made it (the engine's `std.hot` boxes); `TinyDam` runs every call on its
  own worker thread.
- Live decoding (`dam_stream_*`) decodes greedily, as `tinydam live --cpu`.
- With speakers on, each word's speaker is that of `tinydam transcribe --cpu --speakers auto|N`; a live session with
  `dam_stream_speakers` gives each commit a provisional `speaker` and ends with a `speakers` event holding the final
  label of every committed word, as `tinydam live --speakers`.
- English words (`dam_mix_load`) give the text of `tinydam transcribe --cpu --mix-words`. `--mix` (whole pieces from
  the second model) is in the command-line program only.
- Other sample rates than 16 kHz are resampled linearly (no low-pass); record at 16 kHz where you can.
- The `.aar` needs `kotlin-stdlib` in the app.
