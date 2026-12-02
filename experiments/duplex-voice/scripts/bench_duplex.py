#!/usr/bin/env python3
"""Replay a 16 kHz mono WAV through the duplex /backend in real time and measure latency.

Metrics per run:
  init_s           session.init -> session.created
  first_text_s     end of caller speech -> first text delta
  first_audio_s    end of caller speech -> first audio delta  (the number users feel)
  audio_s          seconds of synthesized audio received
Usage: bench_duplex.py [--url ws://127.0.0.1:19060/backend] [--runs 3] [--voice default] [--wav caller.wav]
Exits non-zero if any run produces no audio.
"""
import argparse, asyncio, base64, json, statistics, time, wave
import aiohttp
import numpy as np


def load(path):
    with wave.open(path, "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2 and f.getframerate() == 16000, path
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768


async def run_once(url, pcm, voice, prompt, chunk, max_chunk=0):
    cfg = {"listen_prob_scale": 0.5, "force_listen_count": 2, "voice_preset": voice}
    if max_chunk:
        cfg["max_new_speak_tokens_per_chunk"] = max_chunk
    if voice != "default":
        cfg.update(flow_steps=8, flow_temperature=0.72)
    payload = {"mode": "full_duplex", "config": cfg}
    if prompt:
        payload["system_prompt"] = prompt
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        async with s.ws_connect(url, max_msg_size=0) as ws:
            t0 = time.monotonic()
            await ws.send_json({"type": "session.init", "payload": payload})
            while True:
                m = await ws.receive(timeout=180)
                if m.type != aiohttp.WSMsgType.TEXT:
                    raise RuntimeError(f"closed before session.created: {m.type}")
                e = json.loads(m.data)
                if e.get("type") == "session.created":
                    break
                if e.get("type") in ("session.closed", "error"):
                    raise RuntimeError(str(e))
            init_s = time.monotonic() - t0

            speech_end = None
            first_text = first_audio = None
            audio_samples = 0
            text = []

            first_audio_any = None

            async def reader():
                nonlocal first_text, first_audio, first_audio_any, audio_samples
                quiet_since = None
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        return
                    e = json.loads(m.data)
                    now = time.monotonic()
                    after_speech = now >= speech_end
                    if e.get("kind") == "text" and e.get("text"):
                        text.append(e["text"])
                        if after_speech:
                            first_text = first_text or now
                    elif e.get("kind") == "audio" and e.get("audio"):
                        audio_samples += len(base64.b64decode(e["audio"])) // 4
                        first_audio_any = first_audio_any or now
                        if after_speech:
                            first_audio = first_audio or now
                    if first_audio and e.get("kind") == "listen":
                        quiet_since = quiet_since or now
                        if now - quiet_since > 8:
                            return

            stream = np.concatenate([pcm, np.zeros(16000 * 15, dtype=np.float32)])
            frame_s = chunk / 16000
            # Real-time pacing makes the end of caller speech a fixed point in time.
            # Use the last voiced 100 ms window, not the end of the file: fixtures carry trailing silence.
            win = 1600
            voiced = [i for i in range(len(pcm) // win) if np.sqrt(np.mean(pcm[i*win:(i+1)*win] ** 2)) > 0.01]
            start = time.monotonic()
            speech_end = start + ((voiced[-1] + 1) * win if voiced else len(pcm)) / 16000
            task = asyncio.create_task(reader())
            for i, off in enumerate(range(0, len(stream), chunk)):
                fr = stream[off:off + chunk]
                fr = np.pad(fr, (0, chunk - len(fr)))
                await ws.send_json({"type": "input.append",
                                    "input": {"audio_base64": base64.b64encode(fr.tobytes()).decode()}})
                await asyncio.sleep(max(0, start + (i + 1) * frame_s - time.monotonic()))
                if task.done():
                    break
            try:
                await asyncio.wait_for(task, timeout=20)
            except asyncio.TimeoutError:
                task.cancel()
    rel = lambda t: round(t - speech_end, 3) if (t and speech_end) else None
    # first_audio_s: latency of the first reply after the caller stops.
    # spoke_during_s: negative means the model began talking that long before the caller finished.
    return {"init_s": round(init_s, 2), "first_text_s": rel(first_text), "first_audio_s": rel(first_audio),
            "spoke_during_s": rel(first_audio_any),
            "audio_s": round(audio_samples / 24000, 2), "text": "".join(text)[:160], "text_chars": len("".join(text))}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:19060/backend")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--voice", default="default")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--chunk", type=int, default=8000)
    ap.add_argument("--max-chunk", type=int, default=0, help="max_new_speak_tokens_per_chunk; 0 = server default")
    ap.add_argument("--wav", default="/opt/stacks/minicpm-duplex-poc/fixtures/caller.wav")
    a = ap.parse_args()
    pcm = load(a.wav)
    results = []
    for i in range(a.runs):
        r = await run_once(a.url, pcm, a.voice, a.prompt, a.chunk, a.max_chunk)
        print(json.dumps({"run": i + 1, **r}), flush=True)
        results.append(r)
        await asyncio.sleep(2)
    ok = [r for r in results if r["audio_s"] > 0 and r["first_audio_s"] is not None]
    if ok:
        med = lambda k: round(statistics.median(r[k] for r in ok), 3)
        print(json.dumps({"summary": True, "runs_ok": len(ok), "runs": len(results),
                          "median_first_audio_s": med("first_audio_s"),
                          "median_init_s": med("init_s"), "median_audio_s": med("audio_s")}))
    if len(ok) != len(results):
        raise SystemExit(f"{len(results) - len(ok)} run(s) produced no audio")


if __name__ == "__main__":
    asyncio.run(main())
