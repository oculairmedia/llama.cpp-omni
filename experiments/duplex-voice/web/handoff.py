"""Agent handoff bridge for the duplex voice demo.

Sits in the proxy between the browser and the voice server. It:
  1. buffers the user's microphone audio and splits it into utterances by energy,
  2. transcribes each utterance with the local Fluid STT service,
  3. asks a small router (fast hosted model) whether the request needs real work,
  4. if so, runs the voice worker in the background while the call continues,
  5. injects a short "working on it" note, then the worker's answer, into the live duplex
     context via the server's input.text message, so the voice model speaks it.

The voice model itself cannot emit tool calls in duplex mode (no protocol support), so the
decision is made here, on the user's own words. Every step is reported to the browser as a
handoff.* event for the on-page activity panel.
"""
import asyncio
import base64
import re
import io
import json
import os
import time
import wave

import numpy as np
from aiohttp import ClientSession, ClientTimeout, FormData, WSMsgType

import actions
import voice_worker

STT_URL = os.environ.get("VOICE_STT_URL", "http://127.0.0.1:8882/v1/audio/transcriptions")
# Tyger turn-taking service (endpoint + transcript + echo-aware barge-in). Empty disables it;
# the energy cutter + Fluid STT path is the fallback when it is off or unreachable.
TYGER_URL = os.environ.get("VOICE_TYGER_URL", "ws://192.168.50.247:8890/ws")
ROUTER_MODEL = os.environ.get("VOICE_ROUTER_MODEL", "claude-haiku-5-5")
SR = 16000
SPEECH_RMS = 0.004        # frame energy treated as speech (post-AGC browser audio)
END_SILENCE_S = 0.6       # trailing quiet that ends an utterance (was 0.9; Tyger will replace this)
LOOKUP_THRESHOLD = 0.7    # Jev needs_lookup above this hands off to the agent
MIN_SPEECH_S = 0.5        # ignore blips shorter than this
MAX_UTTER_S = 20.0

ROUTER_SYSTEM = (
    "You route requests for a voice assistant that can chat but cannot look anything up. Given what the "
    "user just said, decide whether answering it needs a background worker that can check the clock or "
    "search the web. Small talk, opinions, and stable knowledge do NOT need the worker. Reply with JSON "
    'only: {"handoff": true|false, "task": "<the user\'s request, in their words>"}'
)


def _wav_bytes(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


_CALL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.log")


def log_line(who: str, text: str):
    text = " ".join((text or "").split())
    if text:
        with open(_CALL_LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {who}: {text}\n")


class Handoff:
    def __init__(self, notify, inject):
        self.notify = notify          # async (dict) -> None : send event to browser
        self._inject = inject         # async (str) -> None  : send input.text to voice server
        self.enabled = True
        self.actions_enabled = True
        self.buf = []
        self.speech_s = 0.0
        self.silence_s = 0.0
        self.in_speech = False
        self.busy = set()
        self.session = None
        self.tyger = None             # Tyger turn-taking socket, when available
        self.tyger_task = None
        self.tyger_enabled = True
        self.backchannels_enabled = True
        self.speaking = False
        self._speak_until = 0.0
        self._mode_task = None
        self.last_frame = None
        self.on_barge = None          # async () -> None : stop the voice when the user cuts in

    async def inject(self, note: str):
        log_line("INJECT", note)
        await self._inject(note)

    async def start(self):
        self.session = ClientSession(timeout=ClientTimeout(total=60))
        if TYGER_URL and self.tyger_enabled:
            try:
                self.tyger = await self.session.ws_connect(TYGER_URL, timeout=3, max_msg_size=4 * 1024 * 1024)
                ready = await self.tyger.receive_json(timeout=5)
                if ready.get("type") != "ready":
                    raise RuntimeError(str(ready))
                self.tyger_task = asyncio.create_task(self._tyger_reader())
                await self.notify({"type": "handoff.turns", "engine": "tyger"})
            except Exception as e:
                self.tyger = None
                await self.notify({"type": "handoff.turns", "engine": "energy",
                                   "why": f"tyger unavailable: {type(e).__name__}"})

    async def configure_tyger(self, **thresholds):
        """Live Tyger thresholds (bc_thr, ep_thr, barge_thr, *_deb) from the page."""
        if thresholds:
            await self._tyger_send({"type": "config", **thresholds})

    async def _tyger_send(self, msg: dict):
        if self.tyger is not None and not self.tyger.closed:
            try:
                await self.tyger.send_str(json.dumps(msg))
            except Exception:
                self.tyger = None

    def feed_agent(self, pcm24k: np.ndarray):
        """Voice playback audio (24 kHz float32) for Tyger's echo-aware barge-in."""
        if self.tyger is not None:
            b64 = base64.b64encode(pcm24k.astype("<f4").tobytes()).decode()
            asyncio.ensure_future(self._tyger_send({"type": "agent", "pcm_b64": b64, "sr": 24000}))

    def set_speaking(self, speaking: bool):
        """The voice's "listen" signal arrives as soon as the model stops generating, but the page is
        still playing queued audio for seconds after. Tyger must stay in speaking mode until that
        audio has actually played, or a barge-in during the tail of a reply is never seen."""
        now = time.monotonic()
        if speaking:
            self._speak_until = max(self._speak_until, now)
            self._apply_mode(True)
        else:
            # Leave speaking mode only once the audio already sent to the page has had time to play.
            delay = max(0.0, self._speak_until - now) + 0.3
            if self._mode_task:
                self._mode_task.cancel()
            self._mode_task = asyncio.ensure_future(self._listen_after(delay))

    def add_playback(self, seconds: float):
        """Extend the playback horizon by a chunk's duration (audio is queued back to back)."""
        now = time.monotonic()
        self._speak_until = max(self._speak_until, now) + seconds

    async def _listen_after(self, delay: float):
        await asyncio.sleep(delay)
        if time.monotonic() >= self._speak_until:
            self._apply_mode(False)

    def stop_playback(self):
        """Barge-in: the page dropped its queue, so playback is over now."""
        self._speak_until = time.monotonic()
        asyncio.ensure_future(self._tyger_send({"type": "flush"}))
        self._apply_mode(False)

    def _apply_mode(self, speaking: bool):
        if speaking != self.speaking:
            self.speaking = speaking
            asyncio.ensure_future(self._tyger_send({"type": "mode", "mode": "speaking" if speaking else "listen"}))

    async def _tyger_reader(self):
        try:
            async for msg in self.tyger:
                if msg.type != WSMsgType.TEXT:
                    break
                ev = json.loads(msg.data)
                t = ev.get("type")
                if t == "endpoint" and self.enabled:
                    task = asyncio.create_task(self._handle(text=ev.get("text", "")))
                    self.busy.add(task); task.add_done_callback(self.busy.discard)
                elif t == "barge" and self.speaking:      # one barge per reply; ignore repeats
                    await self.notify({"type": "handoff.barge", "onset_s": ev.get("onset_s"),
                                       "yield_prob": ev.get("yield_prob")})
                    if self.on_barge:
                        await self.on_barge()
                    self.stop_playback()
                elif t == "backchannel":
                    # Tyger: a "mm-hm" fits now and the user keeps the turn. The page plays a short
                    # clip locally; the voice model is not involved, so it never takes the floor.
                    if self.backchannels_enabled and not self.speaking:
                        partial = ev.get("partial", "") or ""
                        cat = await actions.reaction(partial, self.session)
                        await self.notify({"type": "backchannel", "category": cat, "partial": partial})
                elif t == "frame":
                    self.last_frame = ev
        except Exception:
            pass
        finally:
            self.tyger = None
            # The browser socket may already be gone (call ended); never let this raise.
            try:
                await self.notify({"type": "handoff.turns", "engine": "energy", "why": "tyger disconnected"})
            except Exception:
                pass

    async def close(self):
        for t in list(self.busy):
            t.cancel()
        if self.tyger_task:
            self.tyger_task.cancel()
        if self.tyger is not None and not self.tyger.closed:
            await self.tyger.close()
        if self.session:
            await self.session.close()

    def feed(self, pcm: np.ndarray):
        """Feed one mic chunk (float32, 16 kHz). Cuts utterances by energy."""
        if pcm.size == 0:
            return
        # Tyger needs the mic for barge-in and backchannels even when agent handoff is off.
        if self.tyger is not None:
            b64 = base64.b64encode(pcm.astype("<f4").tobytes()).decode()
            asyncio.ensure_future(self._tyger_send({"type": "user", "pcm_b64": b64}))
            return
        if not self.enabled:
            return
        dur = pcm.size / SR
        rms = float(np.sqrt(np.mean(pcm ** 2)))
        if rms >= SPEECH_RMS:
            self.in_speech = True
            self.silence_s = 0.0
            self.speech_s += dur
            self.buf.append(pcm)
        elif self.in_speech:
            self.silence_s += dur
            self.buf.append(pcm)
            if self.silence_s >= END_SILENCE_S:
                self._flush()
        if self.in_speech and sum(b.size for b in self.buf) / SR >= MAX_UTTER_S:
            self._flush()

    def _flush(self):
        audio = np.concatenate(self.buf) if self.buf else np.zeros(0, np.float32)
        speech = self.speech_s
        self.buf, self.speech_s, self.silence_s, self.in_speech = [], 0.0, 0.0, False
        if speech >= MIN_SPEECH_S:
            t = asyncio.create_task(self._handle(audio))
            self.busy.add(t)
            t.add_done_callback(self.busy.discard)

    async def _transcribe(self, audio: np.ndarray) -> str:
        form = FormData()
        form.add_field("file", _wav_bytes(audio), filename="u.wav", content_type="audio/wav")
        form.add_field("response_format", "json")
        async with self.session.post(STT_URL, data=form) as r:
            if r.status != 200:
                return ""
            return ((await r.json(content_type=None)).get("text") or "").strip()

    async def _route(self, text: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if voice_worker.API_KEY:
            headers["Authorization"] = f"Bearer {voice_worker.API_KEY}"
        body = {"model": ROUTER_MODEL, "max_tokens": 120,
                "messages": [{"role": "system", "content": ROUTER_SYSTEM},
                             {"role": "user", "content": text}]}
        async with self.session.post(voice_worker.GATEWAY, json=body, headers=headers) as r:
            data = await r.json(content_type=None)
        raw = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        start, end = raw.find("{"), raw.rfind("}")
        try:
            return json.loads(raw[start:end + 1]) if start >= 0 else {"handoff": False}
        except json.JSONDecodeError:
            return {"handoff": False}

    async def _handle(self, audio: np.ndarray | None = None, text: str | None = None):
        t0 = time.monotonic()
        try:
            if text is None:
                text = await self._transcribe(audio)
            text = (text or "").strip()
            # An empty or near-empty transcript is not a request (noise, a cough, a cut turn).
            if len(re.sub(r"[^a-z0-9]", "", text.lower())) < 3:
                if text:
                    await self.notify({"type": "handoff.skip", "text": text, "why": "too short"})
                return
            log_line("USER", text)
            await self.notify({"type": "handoff.heard", "text": text})
            # Fast path: everyday device actions (alarm/timer/reminder/cancel) decided by Jev in
            # ~150 ms and executed on the page. No agent, no generation.
            # One Jev request (~150-250 ms) decides both: a quick device action, or whether the
            # agent must look something up. The old Haiku router took ~1 s, so the voice had
            # already improvised an answer before the "checking" note reached it.
            try:
                act = await actions.decide(text, self.session)
            except Exception as e:  # a failed call is an error, not "not an action"
                await self.notify({"type": "action.error", "error": f"{type(e).__name__}: {e}"[:200]})
                act = None
            if act and act.kind != "none" and self.actions_enabled:
                await self.notify({**actions.to_event(act), "text": text,
                                   "seconds": round(time.monotonic() - t0, 2)})
                await self.inject(
                    "SPEAK:DONE FOR THE USER: " + act.say +
                    " Confirm it in one short English sentence with these exact times and numbers.")
                return
            # Jev unavailable -> fall back to the LLM router so handoff still works.
            if act is None:
                decision = await self._route(text)
                wants = bool(decision.get("handoff"))
            else:
                wants = act.needs_lookup >= LOOKUP_THRESHOLD
                decision = {"task": text}
            if not wants:
                await self.notify({"type": "handoff.skip", "text": text,
                                   "seconds": round(time.monotonic() - t0, 2)})
                return
            # Hand the worker the user's own words; it is a capable model and needs no rewrite.
            task = str(decision.get("task") or text)[:300]
            await self.notify({"type": "handoff.start", "task": task,
                               "seconds": round(time.monotonic() - t0, 2)})
            await self.inject(
                "SPEAK:USER ASKED: \"" + text + "\". Your helper is looking this up now. Say one short line "
                "that you're checking, then STOP. Do not answer it yourself and do not guess.")
            result = await voice_worker.run(task)
            elapsed = round(time.monotonic() - t0, 2)
            if result.get("ok"):
                await self.notify({"type": "handoff.result", "task": task,
                                   "answer": result["answer"], "tools": result.get("tools", []),
                                   "seconds": elapsed})
                await self.inject(
                    "SPEAK:HELPER ANSWER to the user's question \"" + text + "\": " + result["answer"] +
                    " Answer the user's question with this now, in one or two English sentences. "
                    "Lead with the answer. Anything you said earlier that disagrees is replaced by this.")
            else:
                await self.notify({"type": "handoff.error", "task": task,
                                   "error": result.get("error", "no answer"), "seconds": elapsed})
                await self.inject(
                    "SPEAK:HELPER FAILED for the user's question \"" + text + "\". Tell the user in one short English sentence "
                    "that you couldn't get that right now.")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never let a handoff failure break the call
            await self.notify({"type": "handoff.error", "error": f"{type(e).__name__}: {e}"[:200]})
