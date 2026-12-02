#!/usr/bin/env python3
"""Tyger turn-taking service for the duplex voice demo.

One WebSocket per call at ws://127.0.0.1:8890/ws. The proxy sends:
  {"type":"user","pcm_b64":...}     16 kHz float32 mic audio, any length
  {"type":"agent","pcm_b64":...,"sr":24000}  what the voice is playing (resampled to 16 kHz here)
  {"type":"mode","mode":"listen"|"speaking"} whether the voice is currently talking
  {"type":"config", ep_thr/barge_thr/bc_thr...} live thresholds
The service steps the EARS engine every 320 ms of user audio and replies:
  {"type":"endpoint","text":...,"turn_s":...,"p_end":...}
  {"type":"barge","onset_s":...,"yield_prob":...}
  {"type":"backchannel","partial":...}
  {"type":"frame","state":...,"p_end":...,"yield_prob":...}   (every ~320 ms, for the page)

Runs in /opt/voice-server/fluid-env (torch 2.14, transformers 5.24). One engine, up to 4 calls.
Audio and transcripts stay in memory.
"""
import asyncio, base64, json, logging, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))

import numpy as np
from aiohttp import web, WSMsgType

from tygerrt.constants import HOP_N, MIN_SPEECH_MS, SR, VAD_DB
from tygerrt.rules import frame_energy
from tygerrt.engine import EarsEngine
from tygerrt.session import EarsSession

import os
BUNDLE = os.environ.get("TYGER_BUNDLE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bundle"))
SLOTS = 4
FALLBACK_QUIET_S = 1.2     # end a turn after this much quiet when the endpoint head stays unsure
log = logging.getLogger("tyger-svc")


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR or x.size == 0:
        return x.astype(np.float32)
    n = int(round(x.size * SR / sr))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


class Call:
    def __init__(self, slot):
        self.sess = EarsSession(slot)
        self.user = np.zeros(0, np.float32)
        self.agent = np.zeros(0, np.float32)
        self.mode = "listen"
        self.hop_ms = []
        self.quiet_s = 0.0


class Service:
    def __init__(self):
        t = time.time()
        # All GPU work runs on ONE thread: the engine is written for a single GPU thread, and running
        # transcription on a pool thread beside it caused illegal memory accesses. The RNN-T CUDA graph
        # is off for the same reason; eager decoding is fast enough for one or two calls.
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tyger-gpu")
        self.engine = self.gpu.submit(lambda: EarsEngine(BUNDLE, slots=SLOTS, cuda_graph=False)).result()
        # The engine's own ASR thread transcribes partials/segments concurrently with hops. Serialize its
        # GPU calls onto the same single thread so two threads never touch the device at once.
        _transcribe = self.engine.asr.transcribe
        self.engine.asr.transcribe = lambda wavs: self.gpu.submit(_transcribe, wavs).result()
        self._raw_transcribe = _transcribe
        self.free = list(range(SLOTS))
        self.lock = asyncio.Lock()         # the engine is single-threaded on the GPU
        log.info("engine ready in %.1fs", time.time() - t)

    async def ws(self, request):
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        if not self.free:
            await ws.send_json({"type": "error", "error": "no free slots"})
            await ws.close(); return ws
        call = Call(self.free.pop(0))
        call.stats = {"user_s": 0.0, "agent_s": 0.0, "speaking_hops": 0, "hops": 0, "max_yield": 0.0}
        call.trace = []
        await ws.send_json({"type": "ready", "slot": call.sess.slot})
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                t = m.get("type")
                if t == "user":
                    u = np.frombuffer(base64.b64decode(m["pcm_b64"]), "<f4")
                    call.stats["user_s"] += u.size / SR
                    call.user = np.concatenate([call.user, u])
                elif t == "agent":
                    pcm = np.frombuffer(base64.b64decode(m["pcm_b64"]), "<f4")
                    a16 = to16k(pcm, int(m.get("sr", 24000)))
                    call.stats["agent_s"] += a16.size / SR
                    call.agent = np.concatenate([call.agent, a16])
                elif t == "mode":
                    call.mode = "speaking" if m.get("mode") == "speaking" else "listen"
                    if call.mode == "listen":
                        call.agent = np.zeros(0, np.float32)   # playback finished or was cut
                elif t == "flush":
                    call.agent = np.zeros(0, np.float32)
                elif t == "config":
                    log.info("config: %s", {k: v for k, v in m.items() if k != "type"})
                    for k in ("ep_thr", "barge_thr", "bc_thr"):
                        if k in m:
                            setattr(call.sess, k, float(m[k]))
                    for k in ("ep_deb", "barge_deb", "bc_deb"):
                        if k in m:
                            setattr(call.sess, k, int(m[k]))
                    continue
                # Step once per full hop of user audio; the agent channel is aligned to it.
                while call.user.size >= HOP_N:
                    uh = call.user[:HOP_N]; call.user = call.user[HOP_N:]
                    # The voice is synthesized faster than real time, so playback audio arrives in
                    # bursts. Consume it one hop per mic hop, so the agent channel lines up with what
                    # is actually playing. Keep up to 60 s queued (a long reply); never clip the front.
                    ah = call.agent[:HOP_N]; call.agent = call.agent[HOP_N:]
                    if ah.size < HOP_N:
                        ah = np.pad(ah, (0, HOP_N - ah.size))
                    call.agent = call.agent[:SR * 60]
                    await self._step(ws, call, uh, ah)
        finally:
            log.info("call end: %s", {k: round(v, 2) if isinstance(v, float) else v for k, v in call.stats.items()})
            if call.trace:
                log.info("speaking trace (user dB, yield): %s", call.trace)
            call.sess.closed = True
            self.free.append(call.sess.slot)
        return ws

    async def _step(self, ws, call, uh, ah):
        loop = asyncio.get_running_loop()
        t_hop = time.perf_counter()
        async with self.lock:
            res = await loop.run_in_executor(self.gpu, self.engine.process, [(call.sess, uh, ah, call.mode)])
        call.hop_ms.append((time.perf_counter() - t_hop) * 1000)
        if len(call.hop_ms) % 50 == 0:
            h = sorted(call.hop_ms[-50:])
            log.info("hops: median %.0f ms, p90 %.0f ms (budget 320)", h[25], h[45])
        events, finals = res[call.sess]
        call.stats["hops"] += 1
        if call.mode == "speaking":
            call.stats["speaking_hops"] += 1
            yp = max((float(e.get("yield_prob") or 0) for e in events if e.get("kind") == "FRAME"), default=0.0)
            udb = float(frame_energy(uh).max()) if uh.size else -99.0
            call.trace.append((round(udb, 1), round(yp, 2)))
        last_frame = None
        for ev in events:
            k = ev.get("kind")
            if k == "BARGE":
                await ws.send_json({"type": "barge", "onset_s": ev["onset_s"], "yield_prob": ev["yield_prob"]})
            elif k == "BACKCHANNEL":
                await ws.send_json({"type": "backchannel", "partial": ev.get("partial", "")})
            elif k == "FRAME":
                last_frame = ev
                if ev.get("yield_prob") is not None:
                    call.stats["max_yield"] = max(call.stats["max_yield"], float(ev["yield_prob"]))
        # Silence fallback (tyger-s2s's app rule, absent from the engine): if the user spoke at least
        # MIN_SPEECH_MS and has been quiet for FALLBACK_QUIET_S with no endpoint, end the turn anyway.
        if call.mode == "listen" and not finals:
            voiced = float(frame_energy(uh).max()) > VAD_DB if uh.size else False
            call.quiet_s = 0.0 if voiced else call.quiet_s + HOP_N / SR
            s = call.sess
            if s.in_turn and s.voiced_ms >= MIN_SPEECH_MS and call.quiet_s >= FALLBACK_QUIET_S:
                audio = s.turn_u.copy()
                s.reset()                      # fresh turn on the next hop
                call.quiet_s = 0.0
                finals = [({"kind": "ENDPOINT", "turn_s": audio.size / SR, "p_end": None,
                            "seg_texts": [], "by": "silence"}, audio)]
        else:
            call.quiet_s = 0.0
        for ev, audio in finals:
            t_asr = time.perf_counter()
            async with self.lock:
                text = (await loop.run_in_executor(self.gpu, self._raw_transcribe, [audio]))[0]
            log.info("endpoint (%s): turn %.2fs, p_end %s, transcribe %.0f ms, %d chars",
                     ev.get("by", "head"), ev["turn_s"], ev.get("p_end"),
                     (time.perf_counter() - t_asr) * 1000, len(text))
            if ev.get("seg_texts"):
                text = " ".join([s for s in ev["seg_texts"] if s] + [text]).strip()
            await ws.send_json({"type": "endpoint", "text": text, "turn_s": round(ev["turn_s"], 2),
                                "p_end": ev.get("p_end")})
        if last_frame:
            await ws.send_json({"type": "frame", "state": last_frame.get("state"),
                                "p_end": last_frame.get("p_end"), "yield_prob": last_frame.get("yield_prob")})


async def health(_r):
    return web.json_response({"status": "ok", "engine": "tyger"})


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    svc = Service()
    app = web.Application()
    app.router.add_get("/ws", svc.ws)
    app.router.add_get("/health", health)
    web.run_app(app, host=os.environ.get("TYGER_HOST", "127.0.0.1"), port=int(os.environ.get("TYGER_PORT", "8890")), print=None)


if __name__ == "__main__":
    main()
