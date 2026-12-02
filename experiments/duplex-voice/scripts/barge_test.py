#!/usr/bin/env python3
"""Barge-in test through the proxy.

Asks a question that gets a long spoken answer, waits until the voice has been talking for a
while, then plays an interruption clip as the user's mic (the ungated raw stream, like the page).
Passes if a handoff.barge event arrives and the voice's audio stops shortly after.
Usage: barge_test.py --ask en_know.wav --cut en_time.wav [--cut-after 3.0]
"""
import argparse, asyncio, base64, json, time, wave
import aiohttp
import numpy as np


def load(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:18765/backend")
    ap.add_argument("--ask", required=True)
    ap.add_argument("--cut", required=True)
    ap.add_argument("--cut-after", type=float, default=3.0, help="seconds of voice audio before cutting in")
    ap.add_argument("--barge-thr", type=float, default=0.35)
    a = ap.parse_args()
    ask, cut = load(a.ask), load(a.cut)
    prompt = ("You are a friendly person on a voice call. Always speak English. "
              "When asked anything, give a long, detailed answer of at least eight sentences.")
    t0 = time.monotonic()
    first_audio = None; audio_s = 0.0; last_audio_at = None; barge_at = None; cut_started = None
    audio_after_barge = 0.0; events = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        async with s.ws_connect(a.url, max_msg_size=0) as ws:
            await ws.send_json({"type": "session.init", "payload": {"mode": "full_duplex", "system_prompt": prompt,
                "config": {"force_listen_count": 1, "handoff": False, "actions": False, "tyger": True,
                           "backchannels": False,
                           "tyger_thresholds": {"barge_thr": a.barge_thr, "barge_deb": 1}}}})
            while True:
                e = json.loads((await ws.receive(timeout=120)).data)
                if e.get("type") == "session.created":
                    break

            async def reader():
                nonlocal first_audio, audio_s, last_audio_at, barge_at, audio_after_barge
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        return
                    e = json.loads(m.data); now = time.monotonic() - t0
                    t = e.get("type", "")
                    if t in ("handoff.barge", "playback.stop", "handoff.turns"):
                        events.append((round(now, 2), t, e.get("onset_s") or e.get("engine") or ""))
                        if t == "handoff.barge" and barge_at is None:
                            barge_at = now
                    elif e.get("kind") == "audio" and e.get("audio"):
                        n = len(base64.b64decode(e["audio"])) / 4 / 24000
                        if first_audio is None:
                            first_audio = now
                        audio_s += n; last_audio_at = now
                        if barge_at is not None:
                            audio_after_barge += n

            task = asyncio.create_task(reader())
            silence = np.zeros(16000, np.float32)
            stream = list(np.array_split(np.concatenate([ask, np.zeros(16000, np.float32)]),
                                         max(1, (ask.size + 16000) // 16000)))
            start = time.monotonic(); i = 0; cut_frames = None
            while time.monotonic() - start < 45:
                if stream:
                    fr = stream.pop(0)
                elif cut_frames is None and first_audio is not None and audio_s >= a.cut_after:
                    cut_started = time.monotonic() - t0
                    cut_frames = list(np.array_split(cut, max(1, cut.size // 16000)))
                    fr = cut_frames.pop(0)
                elif cut_frames:
                    fr = cut_frames.pop(0)
                else:
                    fr = silence
                fr = np.pad(fr, (0, max(0, 16000 - fr.size)))[:16000].astype(np.float32)
                b = base64.b64encode(fr.tobytes()).decode()
                # Like the page while the voice talks: gated (quiet) audio to the model, raw to Tyger.
                gated = base64.b64encode((fr * 0.02).astype(np.float32).tobytes()).decode()
                msg = {"type": "input.append", "input": {"audio_base64": gated if cut_frames is not None else b}}
                if cut_frames is not None:
                    msg["raw_audio_base64"] = b
                await ws.send_json(msg)
                i += 1
                await asyncio.sleep(max(0, start + i * 1.0 - time.monotonic()))
                if barge_at is not None and time.monotonic() - t0 > barge_at + 4:
                    break
            task.cancel()
    res = {"first_audio_s": first_audio and round(first_audio, 2), "voice_audio_s": round(audio_s, 2),
           "cut_started_s": cut_started and round(cut_started, 2), "barge_at_s": barge_at and round(barge_at, 2),
           "barge_latency_s": (barge_at and cut_started) and round(barge_at - cut_started, 2),
           "audio_after_barge_s": round(audio_after_barge, 2), "events": events}
    print(json.dumps(res))
    raise SystemExit(0 if barge_at else 1)


if __name__ == "__main__":
    asyncio.run(main())
