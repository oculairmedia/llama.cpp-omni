#!/usr/bin/env python3
"""Render short backchannel clips ("mm-hm", "yeah", "right") in the duplex voice itself.

Uses the live duplex server: opens a session with the chosen voice preset, injects a SPEAK note
telling the model to say exactly one backchannel word, and records the audio it produces.
Output: web/backchannel/<voice>/<n>.f32 (24 kHz float32 mono) plus a manifest.json.
"""
import asyncio, base64, json, os, sys, time
import aiohttp, numpy as np

URL = "ws://127.0.0.1:19060/backend"
OUT = "/opt/stacks/minicpm-duplex-poc/web/backchannel"
LIBRARY = {
    "acknowledge": ["Mm-hm.", "Uh-huh.", "Yeah.", "Okay.", "Mm.", "Sure.", "I see."],
    "agree": ["Right.", "Exactly.", "Totally.", "Yeah, for sure.", "Makes sense.", "True."],
    "surprise": ["Oh wow.", "Really?", "No way.", "Huh.", "Oh!", "Seriously?"],
    "empathy": ["Oh no.", "Ugh.", "Oh, I'm sorry.", "That's rough.", "Aw.", "Oof."],
    "thinking": ["Hmm.", "Interesting.", "Oh, okay.", "Hm, yeah.", "Got it."],
    "amused": ["Ha!", "That's funny.", "Haha.", "Oh, nice.", "Love it."],
}


async def render(voice: str, word: str) -> np.ndarray:
    audio = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as s:
        async with s.ws_connect(URL, max_msg_size=0) as ws:
            cfg = {"force_listen_count": 1, "voice_preset": voice, "listen_prob_scale": 1.0}
            if voice != "default":
                cfg.update({"flow_steps": 8, "flow_temperature": 0.72})
            await ws.send_json({"type": "session.init", "payload": {
                "mode": "full_duplex",
                "system_prompt": "You are on a voice call. When told to say a word, say exactly that word, warmly and briefly, nothing else.",
                "config": cfg}})
            while True:
                e = json.loads((await ws.receive(timeout=120)).data)
                if e.get("type") == "session.created":
                    break
                if e.get("type") in ("session.closed", "error"):
                    raise RuntimeError(str(e))
            silence = base64.b64encode(np.zeros(16000, np.float32).tobytes()).decode()
            await ws.send_json({"type": "input.append", "input": {"audio_base64": silence}})
            await ws.send_json({"type": "input.text", "text": f'SPEAK:Say exactly "{word}" and nothing else.'})
            start = time.monotonic(); last_audio = None
            while time.monotonic() - start < 12:
                await ws.send_json({"type": "input.append", "input": {"audio_base64": silence}})
                try:
                    while True:
                        m = await ws.receive(timeout=0.9)
                        e = json.loads(m.data)
                        if e.get("kind") == "audio" and e.get("audio"):
                            audio.append(np.frombuffer(base64.b64decode(e["audio"]), "<f4")); last_audio = time.monotonic()
                except asyncio.TimeoutError:
                    pass
                if last_audio and time.monotonic() - last_audio > 1.5:
                    break
    a = np.concatenate(audio) if audio else np.zeros(0, np.float32)
    # Trim silence and cap at 1.2 s: a backchannel must be short.
    if a.size:
        env = np.abs(a) > 0.01
        idx = np.flatnonzero(env)
        if idx.size:
            a = a[max(0, idx[0] - 600): min(a.size, idx[-1] + 2400)]
        a = a[: int(24000 * 1.2)]
        fade = min(1200, a.size)
        a[-fade:] *= np.linspace(1, 0, fade)
    return a.astype(np.float32)


async def main():
    voice = sys.argv[1] if len(sys.argv) > 1 else "default"
    os.makedirs(f"{OUT}/{voice}", exist_ok=True)
    manifest = []
    n = 0
    for cat, words in LIBRARY.items():
        for w in words:
            a = await render(voice, w)
            fn = f"{cat}_{n}.f32"; n += 1
            a.tofile(f"{OUT}/{voice}/{fn}")
            manifest.append({"file": fn, "word": w, "category": cat, "seconds": round(a.size / 24000, 2)})
            print(f"{voice} {cat} {w!r}: {a.size / 24000:.2f}s", flush=True)
            await asyncio.sleep(1)
    json.dump(manifest, open(f"{OUT}/{voice}/manifest.json", "w"), indent=1)

asyncio.run(main())
