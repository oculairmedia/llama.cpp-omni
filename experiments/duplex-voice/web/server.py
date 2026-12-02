import asyncio
from pathlib import Path
from aiohttp import web, ClientSession, WSMsgType

UPSTREAM_DIR = Path("/opt/stacks/minicpm-duplex-poc/browser-demo/static/duplex/lib")
HTML_PATH = Path(__file__).with_name("index.html")
BACKEND_WS = "http://127.0.0.1:19060/backend"
BACKEND_HEALTH = "http://127.0.0.1:19060/health"


async def proxy_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024, heartbeat=30.0)
    await ws.prepare(request)
    async with ClientSession() as client:
        async with client.ws_connect(BACKEND_WS, max_msg_size=32 * 1024 * 1024) as backend:
            async def relay(src, dst):
                async for msg in src:
                    if msg.type == WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                        break

            tasks = [
                asyncio.create_task(relay(ws, backend)),
                asyncio.create_task(relay(backend, ws)),
            ]
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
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
