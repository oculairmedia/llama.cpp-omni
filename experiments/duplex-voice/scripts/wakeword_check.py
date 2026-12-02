#!/usr/bin/env python3
"""Reference check for the browser wake-word pipeline (same models, same math as wakeword.js).

Scores 16 kHz WAV files frame by frame and prints the peak score per file, so the browser
port and the threshold can be validated against known wake / non-wake clips.
Usage: wakeword_check.py --model hey_jarvis_v0.1.onnx clip1.wav clip2.wav ...
"""
import argparse, wave
import numpy as np
import onnxruntime as ort

BASE = "/opt/stacks/minicpm-duplex-poc/web/wakeword/"
FRAME, MEL_PAD, MEL_CONTEXT, EMB_CONTEXT = 1280, 480, 76, 16


def sess(name):
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    o.log_severity_level = 3
    return ort.InferenceSession(BASE + name, o, providers=["CPUExecutionProvider"])


def load(path):
    with wave.open(path, "rb") as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2, path
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768


def scores(pcm, mel_s, emb_s, wake_s):
    """Mirror openwakeword.utils.AudioFeatures streaming: per 80 ms frame, mel of the last
    1280+480 samples, append its 8 rows, then one embedding over the newest 76 mel rows."""
    raw = np.zeros(0, np.float32)
    pcm = np.concatenate([pcm, np.zeros(FRAME * 12, np.float32)])
    mel = np.ones((76, 32), np.float32)
    emb, out = [], []
    for off in range(0, len(pcm) - FRAME + 1, FRAME):
        raw = np.concatenate([raw, pcm[off:off + FRAME]])[-(16000 * 10):]
        if len(raw) < 400:
            continue
        win = (np.clip(raw[-(FRAME + MEL_PAD):], -1, 1) * 32767).astype(np.int16).astype(np.float32)
        m = mel_s.run(None, {mel_s.get_inputs()[0].name: win[None, :]})[0]
        mel = np.vstack([mel, m.reshape(-1, 32) / 10 + 2])[-970:]
        x = mel[-76:][None, :, :, None].astype(np.float32)
        emb.append(emb_s.run(None, {emb_s.get_inputs()[0].name: x})[0].reshape(-1)); emb = emb[-120:]
        if len(emb) < EMB_CONTEXT:
            continue
        e = np.array(emb[-EMB_CONTEXT:], np.float32)[None]
        out.append(float(wake_s.run(None, {wake_s.get_inputs()[0].name: e})[0].reshape(-1)[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hey_jarvis_v0.1.onnx")
    ap.add_argument("wavs", nargs="+")
    a = ap.parse_args()
    mel_s, emb_s, wake_s = sess("melspectrogram.onnx"), sess("embedding_model.onnx"), sess(a.model)
    for w in a.wavs:
        s = scores(load(w), mel_s, emb_s, wake_s)
        print(f"{w.split('/')[-1]:<34} peak={max(s) if s else 0:.3f} frames>0.5={sum(x >= 0.5 for x in s)}")


if __name__ == "__main__":
    main()
