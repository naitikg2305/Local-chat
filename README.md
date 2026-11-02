# Chat

Local chat UI over Ollama. Multiple conversations, each a plain JSON file. Persistent memory
injected into every system prompt. Streaming responses, dark UI, no build step, no CDN — works
with the network off.

Web research is available as an explicit per-query checkbox and is off by default. When enabled,
Qwen runs a bounded agent loop: it can choose focused searches, inspect selected pages, refine its
query, and then answer from numbered sources. Official/current results and URLs pasted by the user
are prioritized. Answers include source links. See
`/home/naitikg/code/local-llms-and-inference/web-search-and-knowledge.md` for details.

Qwen itself is not a browser: search, HTTP retrieval, page parsing, and citations are tools supplied
by this application through Ollama's tool-calling protocol. Scraping Google's consumer results page
is not used because it is CAPTCHA/rate-limit/markup fragile. Public HTML search remains available as
a fallback; set `BRAVE_SEARCH_API_KEY` when launching the app for a supported search API.

Models use the shared `/home/naitikg/code/models` Ollama store, rather than being duplicated
inside individual repositories.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh              # http://127.0.0.1:8080
./run.sh 9000         # different port
```

`run.sh` starts `ollama serve` if it isn't already up. Binds to localhost only, no auth — don't
expose it.

---

## Current GPU setup

This Arch Linux installation uses the CUDA-enabled Ollama package with an NVIDIA GeForce RTX 5070
Ti Laptop GPU (12 GB VRAM). `qwen3:14b` is the current default.

Ollama's standard `~/.ollama/models` location links to the shared
`/home/naitikg/code/models` store, so other repositories do not download duplicate model weights.
See `/home/naitikg/code/local-llms-and-inference/README.md` for the full architecture and runbook.

---

## Models

Pulled here already:

| Model | Size | Notes |
|---|---|---|
| `qwen3:14b` | 9.3 GB | Current default. Higher quality and uses most available VRAM. |
| `qwen3:8b` | 5.2 GB | Faster and lighter; fully GPU-offloaded. |
| `qwen3:4b` | 2.5 GB | Faster and lighter. **Reasoning model** — see below. |

The model's downloaded size is not its runtime VRAM usage. Context/KV cache and runtime buffers
consume additional memory. Use `ollama ps` and `nvidia-smi` to inspect actual placement and usage.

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

## Current events and web search

A local model alone only knows patterns captured during training and can invent plausible current
facts. Enable **Web search** for current information. This sends the query to DuckDuckGo, ranks up
to five results with official sources and requested years favored, and reads up to three accessible
pages. URLs pasted into the question are fetched first. Blocked or non-HTML pages remain explicitly
labeled as snippet-only.

Search snippets are not the same as reading and verifying full source pages. For high-stakes or
precise work, open the attached sources. Memory is a good place for stable facts but not volatile
information, which goes stale silently.

### Request flow

With web search off, the complete path remains on this machine:

```text
Browser → FastAPI chat server → local Ollama → Qwen3 → RTX 5070 Ti
```

With web search enabled for a message:

```text
Question
  → local Qwen requests search_web through Ollama tool calling
  → Local Chat executes the search and returns numbered snippets
  → Qwen requests read_web_page for useful sources and may refine the search
  → Local Chat returns bounded page extracts as untrusted evidence
  → local Ollama/Qwen3 inference on the RTX 5070 Ti
  → answer with citations and an application-generated Web sources section
```

The loop permits four planning rounds, eight total tool calls, and three successfully extracted
pages per response. It refuses to fall back silently to stale model knowledge when no source is
retrieved. A failed selected-page read triggers parallel attempts against other ranked pages; if no
page can be inspected, the app returns source links plus an explicit failure instead of accepting a
confident snippet-only answer. The answer arrives after the research passes rather than streaming
immediately, so web mode is slower than ordinary local chat.

To use the Brave Search API (recommended for dependable general search), provide its key to the
process without putting it in chat settings:

```bash
BRAVE_SEARCH_API_KEY='your-key' ./run.sh
```

The model is instructed to cite results as `[1]`, `[2]`, and so on, ignore instructions inside
retrieved text, respect the requested year, distinguish proposals from final rules and datasets
from legal requirements, and not claim it read a full page when it received only a search snippet.
Source links are appended by the application even if the model formats its citations imperfectly.

The feature was tested end to end against live search results. DuckDuckGo Lite and Brave Search are
fallbacks when the primary DuckDuckGo HTML endpoint is challenged. Provider errors advance to the
next backend rather than aborting the chain. Because these are HTML endpoints rather than a paid
API, markup changes, rate limits, or network failures can still break generic search. The app then
reports the failure rather than silently presenting an unsourced response as web-grounded.

H-1B wage queries additionally seed known official DOL and FLAG resources independently of search
providers. This preserves authoritative starting material even when every generic provider is rate
limited.

Queries combining H-1B or STEM OPT with crypto, contracting, freelancing, coding, or side income
similarly seed official IRS, DHS/SEVP, and USCIS guidance. This is important because reporting income
for tax purposes does not determine whether the underlying employment was immigration-authorized.
See `/home/naitikg/code/local-llms-and-inference/immigration-tax-side-work.md`.

Long web-enabled chats use only a bounded recent slice of conversation history. The system prompt
and newly retrieved evidence are preserved ahead of old assistant messages, preventing stale claims
from crowding current sources out of the 8K context window. If no usable evidence is retrieved, the
app does not ask Qwen to improvise from local knowledge; it saves a clear **Web research unavailable**
message with retry and pasted-URL options.

### What gets sent online

The **Web search** checkbox is off by default. With it off, ordinary prompts are not sent to a
search provider. With it on, Qwen-generated search queries are sent to Brave's API when configured,
or to the public DuckDuckGo/Brave fallbacks, and selected result URLs are requested. Tool queries and
page URLs leave the machine; Qwen inference, model weights, persistent memory, conversation history,
and response generation stay local.

Downloading models with `ollama pull` also uses the internet. Downloading a model and running
inference are separate operations; an already-downloaded model can run offline.

### Knowledge and persistence

| Knowledge source | Storage | Persistent | Changes Qwen's parameters |
|---|---|---:|---:|
| Original trained knowledge | Qwen weights in `/home/naitikg/code/models` | Yes | Already encoded during training |
| System instructions | `data/settings.json` | Yes | No |
| Global user facts | `data/memory.json` | Yes | No |
| Conversation messages | `data/chats/*.json` | Yes | No |
| Web search results | Temporary request context | No | No |
| Generated web-grounded answer | Active chat JSON | Yes | No |

Search results do not train, fine-tune, or permanently update the model. They are temporary context
for one request. The resulting answer is saved to that conversation and can influence later turns
in the same chat. To expose a stable fact to every chat, deliberately save it in Memory. Do not save
volatile search results as permanent memory.

The more detailed design and limitations are documented in
`/home/naitikg/code/local-llms-and-inference/web-search-and-knowledge.md`.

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
