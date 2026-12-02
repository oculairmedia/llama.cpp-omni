#!/usr/bin/env python3
"""Check that input.text injection reaches the duplex model and changes what it says.

Plays a question clip in real time. While it plays, injects a note with a fact the model
cannot otherwise know (a made-up code word). Passes if the reply uses the injected fact.
Usage: inject_test.py [--wav en_time.wav] [--note "..."] [--expect word] [--prompt "..."]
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
    ap.add_argument("--url", default="ws://127.0.0.1:19060/backend")
    ap.add_argument("--wav", default="/opt/stacks/minicpm-duplex-poc/fixtures/en/en_time.wav")
    ap.add_argument("--note", default="Tool result for the user's last question: the current time is 4:17 PM. Tell the user this time.")
    ap.add_argument("--expect", default="4:17,four seventeen,4 17,417")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--inject-at", type=float, default=-1.0,
                    help="seconds after audio start to inject; default = right after speech ends")
    a = ap.parse_args()
    pcm = load(a.wav)
    payload = {"mode": "full_duplex", "config": {"listen_prob_scale": 0.5, "force_listen_count": 2}}
    if a.prompt:
        payload["system_prompt"] = a.prompt
    text, acks = [], []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as s:
        async with s.ws_connect(a.url, max_msg_size=0) as ws:
            await ws.send_json({"type": "session.init", "payload": payload})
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
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        return
                    e = json.loads(m.data)
                    if e.get("type") == "input.text.ack":
                        acks.append(e)
                    elif e.get("kind") == "text" and e.get("text"):
                        text.append(e["text"])

            task = asyncio.create_task(reader())
            inject_at = a.inject_at if a.inject_at >= 0 else len(pcm) / 16000 + 0.2
            stream = np.concatenate([pcm, np.zeros(16000 * 10, dtype=np.float32)])
            start, injected = time.monotonic(), False
            for i, off in enumerate(range(0, len(stream), 8000)):
                if not injected and time.monotonic() - start >= inject_at:
                    await ws.send_json({"type": "input.text", "text": a.note})
                    injected = True
                fr = np.pad(stream[off:off + 8000], (0, max(0, 8000 - len(stream[off:off + 8000]))))
                await ws.send_json({"type": "input.append",
                                    "input": {"audio_base64": base64.b64encode(fr.tobytes()).decode()}})
                await asyncio.sleep(max(0, start + (i + 1) * 0.5 - time.monotonic()))
            task.cancel()
    reply = "".join(text).strip()
    hit = any(k.lower() in reply.lower() for k in a.expect.split(","))
    print(json.dumps({"acked": [x.get("queued") for x in acks], "reply": reply[:300], "used_injected_fact": hit}))
    raise SystemExit(0 if hit else 1)


if __name__ == "__main__":
    asyncio.run(main())
