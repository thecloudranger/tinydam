"""Gold reference data for tinydam's CAM++ speaker stage (test-only, never run by tinydam itself).

Run from the repo root:
    uv run --with onnxruntime --with numpy --with kaldi-native-fbank python scripts/diar/make_gold.py

Writes raw little-endian f32 files under research/diar/gold/ (gitignored):
  synth-T{20,210}.emb.f32        onnxruntime embedding of the synthetic input x[t][f] = ((7t + 3f) mod 17)/8 - 1
  win-NAME.pcm.f32               the window's samples in [-1, 1] (int16 / 32768)
  win-NAME.fbank.f32             kaldi-native-fbank, CAM++ settings, then the per-window mean removed (T x 80)
  win-NAME.emb.f32               onnxruntime embedding of that fbank (192, raw, not normalised)
  clip-{curly,uae}.pcm.f32       10 s of one speaker (curly-hair at 60 s, uae-economy at 200 s)
  windows.tsv                    name, source, start sample, samples, frames
"""

import os
import sys
import wave

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

ROOT = os.getcwd()
MODEL = os.path.join(ROOT, "models", "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")
OUT = os.path.join(ROOT, "research", "diar", "gold")


def read_wav_slice(path, start, n):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        w.setpos(start)
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    assert len(x) == n, (path, start, n, len(x))
    return x


def fbank(x):
    o = knf.FbankOptions()
    o.frame_opts.samp_freq = 16000
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = True
    o.frame_opts.window_type = "povey"
    o.frame_opts.remove_dc_offset = True
    o.frame_opts.preemph_coeff = 0.97
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20.0
    o.mel_opts.high_freq = 0.0
    o.use_energy = False
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, x.tolist())
    f.input_finished()
    m = np.array([f.get_frame(i) for i in range(f.num_frames_ready)], dtype=np.float32)
    return m - m.mean(axis=0, keepdims=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])

    def emb(feats):
        return sess.run(None, {"x": feats[None, :, :].astype(np.float32)})[0][0]

    for t in (20, 210):
        x = np.array([[((7 * i + 3 * f) % 17) / 8.0 - 1.0 for f in range(80)] for i in range(t)], dtype=np.float32)
        e = emb(x)
        e.astype("<f4").tofile(os.path.join(OUT, f"synth-T{t}.emb.f32"))
        print(f"synth T={t}: norm {np.linalg.norm(e):.6f} first {e[:4]}")

    wins = [
        ("majed0", "testdata/majed.wav", 16000, 24000),
        ("majed1", "testdata/majed.wav", 48000, 24000),
        ("majed2", "testdata/majed.wav", 80000, 24000),
        ("majed3s", "testdata/majed.wav", 16000, 48000),
    ]
    for name in ("amman-street", "curly-hair", "uae-economy", "wanassa-18", "cairo-tech"):
        path = f"testdata/long/{name}.wav"
        with wave.open(path, "rb") as w:
            total = w.getnframes()
        for k in range(6):
            start = (total // 7) * (k + 1) // 160 * 160
            wins.append((f"{name}-{k}", path, start, 24000))

    rows = []
    for name, path, start, n in wins:
        x = read_wav_slice(path, start, n)
        fb = fbank(x)
        e = emb(fb)
        x.astype("<f4").tofile(os.path.join(OUT, f"win-{name}.pcm.f32"))
        fb.astype("<f4").tofile(os.path.join(OUT, f"win-{name}.fbank.f32"))
        e.astype("<f4").tofile(os.path.join(OUT, f"win-{name}.emb.f32"))
        rows.append(f"{name}\t{path}\t{start}\t{n}\t{fb.shape[0]}")
        print(f"{name}: frames {fb.shape[0]} row0[:3] {fb[0, :3]} norm {np.linalg.norm(e):.6f}")
    # 10 s clips of single speakers, for splice tests
    for name, path, start in (("curly", "testdata/long/curly-hair.wav", 60 * 16000), ("uae", "testdata/long/uae-economy.wav", 200 * 16000)):
        read_wav_slice(path, start, 160000).astype("<f4").tofile(os.path.join(OUT, f"clip-{name}.pcm.f32"))
    with open(os.path.join(OUT, "windows.tsv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
