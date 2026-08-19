# Chat

Local chat UI over Ollama. Multiple conversations, each a plain JSON file. Persistent memory
injected into every system prompt. Streaming responses, dark UI, no build step, no CDN — works
with the network off.

```bash
./run.sh              # http://127.0.0.1:8080
./run.sh 9000         # different port
```

`run.sh` starts `ollama serve` if it isn't already up. Binds to localhost only, no auth — don't
expose it.

---

## ⚠️ Read this first: your GPU is not being used

Ollama is currently the **snap** package, and snap confinement can't reach
`/usr/lib/wsl/lib/libcuda.so`. Measured:

```
$ ollama ps
NAME        SIZE      PROCESSOR    CONTEXT
qwen3:4b    3.9 GB    100% CPU     8192      <-- should be ~100% GPU

generation speed: ~4.5 tok/s     (expect 35-60 tok/s on the 3060)
```

The CUDA libraries and driver are fine — `nvidia-smi` sees the 3060 and reports driver 572.70.
It's purely the snap sandbox. To fix:

```bash
sudo snap remove ollama
curl -fsSL https://ollama.com/install.sh | sh      # installs to /usr/local/bin
ollama serve &
ollama ps          # PROCESSOR should now say GPU
```

Models already pulled live in `~/.ollama/models` and survive the switch. Everything else in this
app works either way — it just gets ~10x faster.

---

## Models for 6 GB VRAM

Pulled here already:

| Model | Size | Notes |
|---|---|---|
| `qwen3:4b` | 2.5 GB | Current default. Strong for its size. **Reasoning model** — see below. |
| `phi3:mini` | 2.2 GB | Fast, no reasoning overhead. Good when you want a quick answer. |
| `mistral:7b` | 4.4 GB | Fits, but tight alongside an 8k context. |

Worth trying: `gemma3:4b`, `phi4-mini`, `llama3.2:3b`. At 6 GB, stay at or under ~5 GB of weights
so there's headroom for the KV cache — an 8k context on a 4B model is comfortable, 16k will start
spilling to CPU.

The dropdown is populated from `ollama list` at runtime, so `ollama pull <model>` makes it
selectable with no code change.

## Reasoning models

`qwen3` thinks before answering. Ollama streams that on a separate `message.thinking` field, and
the UI shows it as a collapsible **reasoning** panel above each answer.

Do **not** try to suppress it with `"think": false` — tested, and qwen3 then dumps its reasoning
into `content` instead, which is strictly worse. If you want no reasoning overhead, use a
non-reasoning model like `phi3:mini`.

It costs real tokens: "say hi" burns ~230 tokens, nearly all reasoning. On CPU that's ~50s. On GPU
it's a few seconds and not worth caring about.

## What it can't do: current events

A local model only knows what was in its training data. It has **no idea** about today's crypto
prices, Robinhood Gold's current APY, or anything else recent, and it will happily invent
plausible numbers if asked. There's no web access in this app.

If you want live data, the options are to add a search step (Brave/DuckDuckGo API → inject results
into the prompt), or paste the relevant text in yourself. The second is more reliable and free.
Memory is a good place for slow-moving facts ("Robinhood Gold is $5/mo") but don't put anything
volatile in there — it goes stale silently.

## Layout

```
server.py            FastAPI: chat CRUD, SSE streaming proxy, memory, settings
static/index.html    markup
static/styles.css    dark theme
static/app.js        UI + a small self-contained markdown renderer
data/chats/*.json    one file per conversation — grep them, edit them, delete them
data/memory.json     {"facts": [...]}  injected into every system prompt
data/settings.json   default model, temperature, num_ctx, system prompt
```

Chat writes are write-then-rename, so a crash mid-write can't truncate an existing conversation.
Partial responses are saved too — if generation errors or you hit stop, what arrived is kept.

## Keys

| | |
|---|---|
| `Enter` | send |
| `Shift+Enter` | newline |
| `Esc` | close drawer |

Hover a message for **copy**; hover one of your own for **→ memory**, which saves its first line as
a remembered fact. Click the chat title to rename. Token count and tok/s appear under the composer
after each response — handy for confirming the GPU fix landed.
