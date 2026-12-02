#!/usr/bin/env python3
"""End-to-end handoff test through the proxy (browser path).

Plays a question clip in real time, then keeps the line open with silence so the agent can
finish. Records the handoff.* events and everything the voice model said, split into what it
said before and after the agent answer was injected. Passes if the agent answered and the
voice model spoke after the result arrived.
Usage: handoff_e2e.py --wav en_weather.wav [--listen 25] [--expect rain,percent]
"""
import argparse, asyncio, base64, json, time, wave
import aiohttp
import numpy as np


def load(path):
    with wave.open(path, "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2 and f.getframerate() == 16000, path
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:18765/backend")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--listen", type=float, default=25.0, help="seconds of silence after the question")
    ap.add_argument("--expect", default="", help="comma words; any must appear in post-result speech")
    ap.add_argument("--voice", default="default")
    ap.add_argument("--prompt-variant", default="")
    a = ap.parse_args()
    pcm = load(a.wav)
    events, pre, post, audio_post = [], [], [], 0
    result_at = None
    t0 = time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        async with s.ws_connect(a.url, max_msg_size=0) as ws:
            await ws.send_json({"type": "session.init", "payload": {"mode": "full_duplex", "config": {
                "listen_prob_scale": 0.5, "force_listen_count": 1, "voice_preset": a.voice, "handoff": True,
                **({"prompt_variant": a.prompt_variant} if a.prompt_variant else {})}}})
            while True:
                m = await ws.receive(timeout=180)
                if m.type != aiohttp.WSMsgType.TEXT:
                    raise SystemExit(f"closed before session.created: {m.type}")
                e = json.loads(m.data)
                if e.get("type") == "session.created":
                    break
                if e.get("type") in ("session.closed", "error"):
                    raise SystemExit(str(e))

            async def reader():
                nonlocal result_at, audio_post
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        return
                    e = json.loads(m.data)
                    now = round(time.monotonic() - t0, 2)
                    t = e.get("type", "")
                    if t.startswith("handoff.") or t.startswith("action."):
                        events.append({"t": now, **{k: v for k, v in e.items() if k != "type"}, "type": t})
                        if t in ("handoff.result", "handoff.error", "action.set", "action.cancel"):
                            result_at = time.monotonic()
                    elif e.get("kind") == "text" and e.get("text"):
                        (post if result_at else pre).append(e["text"])
                    elif e.get("kind") == "audio" and e.get("audio") and result_at:
                        audio_post += len(base64.b64decode(e["audio"])) // 4

            task = asyncio.create_task(reader())
            stream = np.concatenate([pcm, np.zeros(int(16000 * a.listen), dtype=np.float32)])
            start = time.monotonic()
            for i, off in enumerate(range(0, len(stream), 16000)):
                fr = stream[off:off + 16000]
                fr = np.pad(fr, (0, 16000 - len(fr)))
                await ws.send_json({"type": "input.append",
                                    "input": {"audio_base64": base64.b64encode(fr.tobytes()).decode()}})
                await asyncio.sleep(max(0, start + (i + 1) * 1.0 - time.monotonic()))
                if result_at and time.monotonic() - result_at > 8:
                    break
            task.cancel()
    said_post = "".join(post).strip()
    answered = any(e["type"] in ("handoff.result", "action.set", "action.cancel") for e in events)
    spoke = bool(said_post) or audio_post > 24000
    hit = (not a.expect) or any(w.lower() in said_post.lower() for w in a.expect.split(","))
    print(json.dumps({"events": events, "said_before": "".join(pre).strip()[:300],
                      "said_after_result": said_post[:300], "audio_after_result_s": round(audio_post / 24000, 2),
                      "agent_answered": answered, "voice_relayed": spoke and hit}, indent=1))
    raise SystemExit(0 if (answered and spoke and hit) else 1)


if __name__ == "__main__":
    asyncio.run(main())
