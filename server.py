#!/usr/bin/env python3
"""Local chat app backed by Ollama.

Chats are one JSON file each under data/chats/, so nothing is hidden in a database and you can
edit or delete them by hand. Memory is a separate flat list of facts injected into the system
prompt on every turn.

    python3 server.py            # http://127.0.0.1:8080
    python3 server.py --port 9000

Binds to 127.0.0.1 only. No auth, so do not expose it.
"""
import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
CHATS = ROOT / "data" / "chats"
MEMORY_FILE = ROOT / "data" / "memory.json"
SETTINGS_FILE = ROOT / "data" / "settings.json"
OLLAMA = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

CHATS.mkdir(parents=True, exist_ok=True)

DEFAULT_SETTINGS = {
    # 4B at q4 is ~2.6 GB, which leaves room for a real context window on a 6 GB card.
    "model": "qwen3:4b",
    "temperature": 0.7,
    "num_ctx": 8192,
    "system": "You are a concise, direct assistant. Prefer specifics over hedging.",
}

app = FastAPI(title="Chat")


# ---------------------------------------------------------------- storage helpers

def read_json(path: Path, fallback):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def write_json(path: Path, data):
    # write-then-rename so a crash mid-write cannot truncate an existing chat
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def settings():
    return {**DEFAULT_SETTINGS, **read_json(SETTINGS_FILE, {})}


def memory():
    return read_json(MEMORY_FILE, {"facts": []})


def chat_path(cid: str) -> Path:
    # cid comes from the URL; keep it to the shape we generate so it cannot escape the directory
    if not re.fullmatch(r"[0-9a-f]{8,32}", cid):
        raise HTTPException(400, "bad chat id")
    return CHATS / f"{cid}.json"


def load_chat(cid: str):
    data = read_json(chat_path(cid), None)
    if data is None:
        raise HTTPException(404, "no such chat")
    return data


def chat_summary(data):
    return {
        "id": data["id"],
        "title": data.get("title") or "New chat",
        "model": data.get("model"),
        "updated": data.get("updated", 0),
        "count": len(data.get("messages", [])),
    }


# ---------------------------------------------------------------- models

class NewChat(BaseModel):
    model: str | None = None


class Patch(BaseModel):
    title: str | None = None
    model: str | None = None
    system: str | None = None


class Send(BaseModel):
    content: str
    model: str | None = None


class MemoryPut(BaseModel):
    facts: list[str]


class SettingsPut(BaseModel):
    model: str | None = None
    temperature: float | None = None
    num_ctx: int | None = None
    system: str | None = None


# ---------------------------------------------------------------- api

@app.get("/api/models")
async def list_models():
    """Whatever is pulled locally — the UI populates its dropdown from this rather than a
    hardcoded list, so pulling a new model makes it selectable with no code change."""
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{OLLAMA}/api/tags")
            r.raise_for_status()
            tags = r.json().get("models", [])
    except Exception as e:
        return {"models": [], "error": f"{type(e).__name__}: {e}"}
    out = [{"name": m["name"], "size": m.get("size", 0)} for m in tags]
    out.sort(key=lambda m: m["name"])
    return {"models": out}


@app.get("/api/settings")
async def get_settings():
    return settings()


@app.put("/api/settings")
async def put_settings(body: SettingsPut):
    s = settings()
    s.update({k: v for k, v in body.model_dump().items() if v is not None})
    write_json(SETTINGS_FILE, s)
    return s


@app.get("/api/chats")
async def list_chats():
    out = []
    for p in CHATS.glob("*.json"):
        d = read_json(p, None)
        if d:
            out.append(chat_summary(d))
    out.sort(key=lambda c: c["updated"], reverse=True)
    return {"chats": out}


@app.post("/api/chats")
async def create_chat(body: NewChat):
    cid = uuid.uuid4().hex[:16]
    data = {
        "id": cid,
        "title": "",
        "model": body.model or settings()["model"],
        "system": None,          # falls back to global settings when null
        "created": time.time(),
        "updated": time.time(),
        "messages": [],
    }
    write_json(chat_path(cid), data)
    return data


@app.get("/api/chats/{cid}")
async def get_chat(cid: str):
    return load_chat(cid)


@app.patch("/api/chats/{cid}")
async def patch_chat(cid: str, body: Patch):
    data = load_chat(cid)
    for k, v in body.model_dump().items():
        if v is not None:
            data[k] = v
    data["updated"] = time.time()
    write_json(chat_path(cid), data)
    return data


@app.delete("/api/chats/{cid}")
async def delete_chat(cid: str):
    chat_path(cid).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/memory")
async def get_memory():
    return memory()


@app.put("/api/memory")
async def put_memory(body: MemoryPut):
    facts = [f.strip() for f in body.facts if f.strip()]
    write_json(MEMORY_FILE, {"facts": facts})
    return {"facts": facts}


def build_messages(chat, s):
    """System prompt = chat system (or global) + memory block, then the transcript."""
    sys_text = chat.get("system") or s["system"]
    facts = memory().get("facts", [])
    if facts:
        sys_text += "\n\nThings you know about the user:\n" + "\n".join(f"- {f}" for f in facts)
    msgs = [{"role": "system", "content": sys_text}]
    for m in chat["messages"]:
        msgs.append({"role": m["role"], "content": m["content"]})
    return msgs


@app.post("/api/chats/{cid}/messages")
async def send(cid: str, body: Send):
    chat = load_chat(cid)
    if body.model:
        chat["model"] = body.model
    chat["messages"].append({"role": "user", "content": body.content, "ts": time.time()})
    # persist the user turn immediately, so a crash mid-generation doesn't lose what was typed
    chat["updated"] = time.time()
    write_json(chat_path(cid), chat)

    s = settings()
    payload = {
        "model": chat["model"],
        "messages": build_messages(chat, s),
        "stream": True,
        "options": {"temperature": s["temperature"], "num_ctx": s["num_ctx"]},
    }

    async def gen():
        acc = []
        try:
            async with httpx.AsyncClient(timeout=None) as c:
                async with c.stream("POST", f"{OLLAMA}/api/chat", json=payload) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode()[:300]
                        yield sse({"error": f"ollama {r.status_code}: {detail}"})
                        return
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        msg = chunk.get("message") or {}
                        # Reasoning models (qwen3 et al.) stream this separately from content.
                        # Do NOT pass think:false to suppress it — qwen3 then dumps the reasoning
                        # into content instead, which is worse. Surface it as its own channel.
                        think = msg.get("thinking") or ""
                        if think:
                            yield sse({"thinking": think})
                        piece = msg.get("content", "")
                        if piece:
                            acc.append(piece)
                            yield sse({"delta": piece})
                        if chunk.get("done"):
                            yield sse({"done": True,
                                       "eval_count": chunk.get("eval_count"),
                                       "eval_duration": chunk.get("eval_duration")})
        except Exception as e:
            yield sse({"error": f"{type(e).__name__}: {e}"})
        finally:
            # save whatever arrived, even on error or client disconnect — a partial answer is
            # more useful than a silently dropped one
            text = "".join(acc)
            if text:
                d = read_json(chat_path(cid), None)
                if d is not None:
                    d["messages"].append({"role": "assistant", "content": text, "ts": time.time()})
                    d["updated"] = time.time()
                    if not d.get("title"):
                        d["title"] = make_title(d["messages"])
                    write_json(chat_path(cid), d)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def make_title(messages) -> str:
    """First user line, trimmed. Cheaper and more predictable than asking the model."""
    for m in messages:
        if m["role"] == "user":
            t = " ".join(m["content"].split())
            return (t[:48] + "…") if len(t) > 48 else t or "New chat"
    return "New chat"


# ---------------------------------------------------------------- static

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"chat  ->  http://{a.host}:{a.port}   (ollama at {OLLAMA})")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
