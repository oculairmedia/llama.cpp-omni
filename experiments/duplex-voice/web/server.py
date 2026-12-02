import asyncio
import base64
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
HANDOFF_PROMPT = (
    "You are a friendly, relaxed person chatting on a live voice call. Talk casually and warmly, "
    "like a real person, using contractions. Keep every reply to one or two short sentences, then "
    "stop and let the other person talk. Always speak English. You can't see the time, date, "
    "weather, news, or prices yourself, but a background helper looks those up for you: if asked, "
    "say you'll check, then wait for its answer instead of guessing. Never make up facts, numbers, "
    "or names."
)


async def proxy_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024, heartbeat=30.0)
    await ws.prepare(request)
    async with ClientSession() as client:
        async with client.ws_connect(BACKEND_WS, max_msg_size=32 * 1024 * 1024) as backend:
            send_lock = asyncio.Lock()

            async def to_browser(event: dict):
                if not ws.closed:
                    async with send_lock:
                        await ws.send_str(json.dumps(event))

            async def to_backend_text(text: str):
                if not backend.closed:
                    await backend.send_str(json.dumps({"type": "input.text", "text": text}))

            handoff = Handoff(notify=to_browser, inject=to_backend_text)
            await handoff.start()

            async def browser_to_backend():
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            m = json.loads(msg.data)
                        except json.JSONDecodeError:
                            m = None
                        if isinstance(m, dict):
                            t = m.get("type")
                            # Proxy-only control: toggle agent handoff for this session.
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
                                # With handoff on, the voice must defer lookups instead of refusing
                                # them; supply that prompt when the client sends none.
                                if handoff.enabled and not (payload.get("system_prompt") or "").strip():
                                    payload["system_prompt"] = HANDOFF_PROMPT
                                msg_data = json.dumps(m)
                            else:
                                msg_data = msg.data
                            if t == "input.append":
                                b64 = (m.get("input") or {}).get("audio_base64")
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
                await handoff.close()
    return ws


async def index(_request: web.Request) -> web.FileResponse:
    # Never cache the harness: a stale copy silently keeps old client-side audio logic.
    return web.FileResponse(HTML_PATH, headers={"Cache-Control": "no-store"})


async def health(_request: web.Request) -> web.Response:
    async with ClientSession() as client:
        async with client.get(BACKEND_HEALTH) as r:
            body = await r.text()
            return web.Response(text=body, status=r.status, content_type="application/json")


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
