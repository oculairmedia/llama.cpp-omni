#!/usr/bin/env python3
"""Offline Tyger check: stream a 16 kHz clip (user channel) plus silence (agent channel) through
the EARS engine in 320 ms hops, print ENDPOINT/BACKCHANNEL events and the transcript, with
timing relative to the end of speech. Usage: offline_test.py clip.wav [clip2.wav ...]"""
import sys, time, wave
sys.path.insert(0, "/opt/stacks/minicpm-duplex-poc/tyger")
import numpy as np, torch
from tygerrt.engine import EarsEngine
from tygerrt.session import EarsSession
from tygerrt.constants import HOP_N, SR

def load(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768

def speech_end(a):
    hop = 1280; e = [np.sqrt((a[i:i+hop]**2).mean()) for i in range(0, len(a) - hop, hop)]
    idx = [i for i, v in enumerate(e) if v > 0.01]
    return (idx[-1] + 1) * hop / SR if idx else 0.0

t0 = time.time()
eng = EarsEngine("/opt/stacks/minicpm-duplex-poc/tyger/bundle", slots=1)
print(f"engine ready in {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated")
for path in sys.argv[1:]:
    a = load(path); end_s = speech_end(a)
    a = np.concatenate([a, np.zeros(SR * 3, np.float32)])
    sess = EarsSession(0)
    found = None; kinds = {}
    for k, off in enumerate(range(0, len(a) - HOP_N + 1, HOP_N)):
        uh = a[off:off + HOP_N]; ah = np.zeros(HOP_N, np.float32)
        t_hop = time.perf_counter()
        res = eng.process([(sess, uh, ah, "listen")])
        hop_ms = (time.perf_counter() - t_hop) * 1000
        events, finals = res[sess]
        now_s = (off + HOP_N) / SR
        for ev in events:
            name = ev.get("type") if isinstance(ev, dict) else str(ev)
            kinds[name] = kinds.get(name, 0) + 1
            if name and name.lower() not in ("frame", "partial", "words") and found is None:
                found = (name, now_s)
        for ev, audio in finals:
            text = eng.asr.transcribe([audio])[0]
            print(f"  FINAL at {now_s:.2f}s (speech ended {end_s:.2f}s, +{now_s-end_s:.2f}s, hop {hop_ms:.0f} ms): {text!r}")
            found = found or ("endpoint", now_s)
            break
        if finals:
            break
    print(f"{path.split('/')[-1]}: first decision {found}, event kinds {kinds}")
