import asyncio
import base64
import time
import json
import sys
from pathlib import Path

import numpy as np
from aiohttp import web, ClientSession, WSMsgType

sys.path.insert(0, str(Path(__file__).parent))
from handoff import Handoff  # noqa: E402

UPSTREAM_DIR = Path("/opt/stacks/minicpm-duplex-poc/browser-demo/static/duplex/lib")
HTML_PATH = Path(__file__).with_name("index.html")
BACKEND_WS = "http://127.0.0.1:19060/backend"
BACKEND_HEALTH = "http://127.0.0.1:19060/health"
import prompts  # noqa: E402
HANDOFF_PROMPT = prompts.PROMPTS[prompts.DEFAULT]


async def proxy_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024, heartbeat=30.0)
    await ws.prepare(request)
    async with ClientSession() as client:
        async with client.ws_connect(BACKEND_WS, max_msg_size=32 * 1024 * 1024) as backend:
            send_lock = asyncio.Lock()

            async def to_browser(event: dict):
                if not ws.closed:
                    try:
                        async with send_lock:
                            await ws.send_str(json.dumps(event))
                    except (ConnectionResetError, RuntimeError):
                        pass

            async def to_backend_text(text: str):
                if not backend.closed:
                    await backend.send_str(json.dumps({"type": "input.text", "text": text}))

            handoff = Handoff(notify=to_browser, inject=to_backend_text)

            async def on_barge():
                # Tyger heard the user cut in: stop the model and flush the page's queued audio.
                if not backend.closed:
                    await backend.send_str(json.dumps({"type": "input.interrupt"}))
                await to_browser({"type": "playback.stop"})
            handoff.on_barge = on_barge
            started = False
            said_buf: list[str] = []

            async def browser_to_backend():
                nonlocal started
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            m = json.loads(msg.data)
                        except json.JSONDecodeError:
                            m = None
                        if isinstance(m, dict):
                            t = m.get("type")
                            # Proxy-only control: toggle agent handoff for this session.
                            if t == "tyger.config":
                                # Live tuning from the page: thresholds and the backchannel switch.
                                if "backchannels" in m:
                                    handoff.backchannels_enabled = bool(m["backchannels"])
                                await handoff.configure_tyger(**{k: v for k, v in m.items()
                                                                 if k.endswith(("_thr", "_deb"))})
                                continue
                            if t == "handoff.config":
                                if "enabled" in m:
                                    handoff.enabled = bool(m["enabled"])
                                if "actions" in m:
                                    handoff.actions_enabled = bool(m["actions"])
                                await to_browser({"type": "handoff.config", "enabled": handoff.enabled,
                                                  "actions": handoff.actions_enabled})
                                continue
                            if t == "session.init":
                                payload = m.setdefault("payload", {})
                                cfg = payload.get("config") or {}
                                if "handoff" in cfg:
                                    handoff.enabled = bool(cfg.pop("handoff"))
                                if "actions" in cfg:
                                    handoff.actions_enabled = bool(cfg.pop("actions"))
                                if "tyger" in cfg:
                                    handoff.tyger_enabled = bool(cfg.pop("tyger"))
                                if "backchannels" in cfg:
                                    handoff.backchannels_enabled = bool(cfg.pop("backchannels"))
                                bc_cfg = cfg.pop("tyger_thresholds", None)
                                if not started:
                                    started = True
                                    await handoff.start()
                                    if bc_cfg:
                                        await handoff.configure_tyger(**bc_cfg)
                                # With handoff on, the voice must defer lookups instead of refusing
                                # them; supply that prompt when the client sends none.
                                # "prompt_variant" picks a named prompt for A/B tests; otherwise the
                                # default handoff prompt fills an empty client prompt.
                                variant = cfg.pop("prompt_variant", None)
                                if variant in prompts.PROMPTS:
                                    payload["system_prompt"] = prompts.PROMPTS[variant]
                                elif handoff.enabled and not (payload.get("system_prompt") or "").strip():
                                    payload["system_prompt"] = HANDOFF_PROMPT
                                msg_data = json.dumps(m)
                            else:
                                msg_data = msg.data
                            if t == "input.append":
                                # Tyger gets the ungated mic when the page sends it; the model gets
                                # the gated stream. The proxy strips the raw copy before forwarding.
                                b64 = m.pop("raw_audio_base64", None) or (m.get("input") or {}).get("audio_base64")
                                msg_data = json.dumps(m)
                                if b64:
                                    try:
                                        handoff.feed(np.frombuffer(base64.b64decode(b64), dtype="<f4"))
                                    except ValueError:
                                        pass
                            await backend.send_str(msg_data)
                        else:
                            await backend.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await backend.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                        break

            async def backend_to_browser():
                async for msg in backend:
                    if msg.type == WSMsgType.TEXT:
                        # Tap the voice's own output for Tyger: playback audio and speaking state.
                        if '"response.output.delta"' in msg.data:
                            try:
                                ev = json.loads(msg.data)
                                kind = ev.get("kind")
                                if kind == "audio" and ev.get("audio"):
                                    pcm = np.frombuffer(base64.b64decode(ev["audio"]), dtype="<f4")
                                    handoff.add_playback(pcm.size / 24000)
                                    handoff.set_speaking(True)
                                    handoff.feed_agent(pcm)
                                elif kind == "listen":
                                    handoff.set_speaking(False)
                                    if said_buf:
                                        transcript_log("VOICE", "".join(said_buf))
                                        said_buf.clear()
                                elif kind == "text" and ev.get("text"):
                                    said_buf.append(ev["text"])
                            except (ValueError, KeyError):
                                pass
                        async with send_lock:
                            await ws.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                        break

            tasks = [asyncio.create_task(browser_to_backend()),
                     asyncio.create_task(backend_to_browser())]
            try:
                _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if said_buf:                      # flush speech cut off by the call ending
                    transcript_log("VOICE", "".join(said_buf))
                await handoff.close()
                # Always release the voice server's single session, even if a helper task failed.
                if not backend.closed:
                    await backend.close()
    return ws


async def index(_request: web.Request) -> web.FileResponse:
    # Never cache the harness: a stale copy silently keeps old client-side audio logic.
    return web.FileResponse(HTML_PATH, headers={"Cache-Control": "no-store"})


async def health(_request: web.Request) -> web.Response:
    async with ClientSession() as client:
        async with client.get(BACKEND_HEALTH) as r:
            body = await r.text()
            return web.Response(text=body, status=r.status, content_type="application/json")


CALL_LOG = Path(__file__).with_name("calls.log")


def transcript_log(who: str, text: str):
    """Append one line per utterance so a bad reply can be traced to what was heard and injected."""
    text = " ".join(text.split())
    if text:
        with CALL_LOG.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {who}: {text}\n")


def make_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/backend", proxy_ws)
    for name in ("audio-player.js", "duplex-utils.js", "capture-processor.js"):
        async def serve_module(_request: web.Request, filename: str = name) -> web.FileResponse:
            return web.FileResponse(UPSTREAM_DIR / filename)
        app.router.add_get(f"/upstream/{name}", serve_module)
    # VAD model + onnxruntime-web files served from the web dir.
    app.router.add_static("/static/", Path(__file__).parent)
    return app


if __name__ == "__main__":
    web.run_app(make_app(), host="127.0.0.1", port=18765)
