"""Background worker for the duplex voice demo.

The on-device voice model hands a request off; this module answers it with a fast hosted
model that can call a small, read-only tool set, then returns one or two spoken sentences.

Tools are deliberately read-only (time, web search). The worker is driven by speech, so a
misheard request must never be able to run commands or change anything.
"""
import asyncio
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from aiohttp import ClientSession, ClientTimeout

GATEWAY = os.environ.get("VOICE_WORKER_GATEWAY", "http://127.0.0.1:4000/v1/chat/completions")
MODEL = os.environ.get("VOICE_WORKER_MODEL", "claude-haiku-5-5")
SEARX = os.environ.get("VOICE_WORKER_SEARCH", "http://127.0.0.1:8287/search")
TZ = os.environ.get("VOICE_WORKER_TZ", "America/Toronto")
API_KEY = os.environ.get("OPENAI_API_KEY", "")

SYSTEM = (
    "You are the background worker behind a live voice assistant. A small on-device voice model "
    "talks to the user; when it needs real work done it hands you the user's words.\n"
    "- Use your tools. Search again with a better query if the first results are thin.\n"
    "- Reply with the answer ONLY: one or two short plain sentences that will be read aloud.\n"
    "- LEAD WITH THE ANSWER. Give your best answer from what you found, with the source if it helps "
    "(\"the Bureau of Meteorology says...\"). Do not open with what you could not confirm.\n"
    "- Only if you truly found nothing relevant, say so in one sentence.\n"
    "- No markdown, lists, URLs, or preamble. Never invent facts or numbers."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "current_time",
        "description": "Current local date and time for the user.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web. Returns titles and snippets of the top results.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query"}},
            "required": ["query"]}}},
]


async def _current_time(_args, _session):
    now = datetime.now(ZoneInfo(TZ))
    return now.strftime(f"%A %B %d %Y, %I:%M %p ({TZ})")


async def _web_search(args, session):
    q = str(args.get("query", "")).strip()[:200]
    if not q:
        return "No query given."
    async with session.get(SEARX, params={"q": q, "format": "json"}) as r:
        if r.status != 200:
            return f"Search failed with HTTP {r.status}."
        data = await r.json(content_type=None)
    hits = data.get("results", [])[:5]
    if not hits:
        return "No results."
    return "\n".join(f"- {h.get('title', '')}: {(h.get('content') or '')[:240]}" for h in hits)


HANDLERS = {"current_time": _current_time, "web_search": _web_search}


async def run(request: str, max_steps: int = 4, timeout_s: float = 45.0) -> dict:
    """Answer one handed-off request. Returns {ok, answer, tools, seconds}."""
    started = time.monotonic()
    # State the date up front: "tomorrow" in a search snippet is relative to when it was written,
    # so the worker must resolve days itself rather than copy a snippet's weekday.
    today = datetime.now(ZoneInfo(TZ)).strftime("%A %B %d %Y, %I:%M %p")
    system = SYSTEM + f"\n- Right now it is {today} ({TZ}). Resolve 'today' and 'tomorrow' from this date."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    used = []
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    try:
        async with ClientSession(timeout=ClientTimeout(total=timeout_s)) as s:
            for step in range(max_steps + 1):
                # Last step, or a previous step returned nothing: no tools, force a spoken answer
                # from what has been gathered. Avoids search loops and empty finishes.
                final = step == max_steps
                body = {"model": MODEL, "messages": messages, "max_tokens": 1000}
                if final:
                    messages.append({"role": "user", "content":
                        "Answer now in one or two short spoken sentences using what you found. "
                        "If it was not enough, say so briefly."})
                else:
                    body["tools"] = TOOLS
                async with s.post(GATEWAY, json=body, headers=headers) as r:
                    data = await r.json(content_type=None)
                if "choices" not in data:
                    return {"ok": False, "answer": "", "error": str(data)[:300],
                            "tools": used, "seconds": round(time.monotonic() - started, 2)}
                choice = data["choices"][0]
                msg = choice["message"]
                if os.environ.get("VOICE_WORKER_DEBUG"):
                    print(f"[worker] step={step} final={final} finish={choice.get('finish_reason')} "
                          f"calls={len(msg.get('tool_calls') or [])} content={str(msg.get('content'))[:120]!r}",
                          flush=True)
                calls = [] if final else (msg.get("tool_calls") or [])
                if not calls:
                    content = msg.get("content") or ""
                    if isinstance(content, list):
                        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                    answer = content.strip()
                    if answer or final:
                        return {"ok": bool(answer), "answer": answer, "tools": used,
                                "error": "" if answer else "empty answer",
                                "seconds": round(time.monotonic() - started, 2)}
                    # Empty finish without tools: jump straight to the forced-answer step.
                    max_steps = step + 1
                    continue
                messages.append({"role": "assistant", "content": msg.get("content") or "",
                                 "tool_calls": calls})
                for c in calls:
                    name = c["function"]["name"]
                    try:
                        args = json.loads(c["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    handler = HANDLERS.get(name)
                    result = await handler(args, s) if handler else f"Unknown tool {name}."
                    used.append(name)
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    except asyncio.TimeoutError:
        return {"ok": False, "answer": "", "error": "timeout", "tools": used,
                "seconds": round(time.monotonic() - started, 2)}
    return {"ok": False, "answer": "", "error": "no answer", "tools": used,
            "seconds": round(time.monotonic() - started, 2)}


if __name__ == "__main__":
    import sys
    print(json.dumps(asyncio.run(run(" ".join(sys.argv[1:]) or "What time is it?")), indent=1))
