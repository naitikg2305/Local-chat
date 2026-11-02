/* Local chat UI. No build step, no CDN — the markdown renderer below is deliberately small
   so the app works with no network at all. */

const $ = (s) => document.querySelector(s);
const el = (t, c) => { const n = document.createElement(t); if (c) n.className = c; return n; };

let state = { chats: [], current: null, streaming: false, abort: null, settings: {} };

/* ------------------------------------------------------------------ markdown */

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/** Fenced blocks are pulled out first and re-inserted at the end, so inline rules can never
    mangle code. Everything else is line-based. The placeholder sits on its own line and uses a
    token esc() leaves alone and trimEnd() cannot damage. */
function md(src) {
  const blocks = [];
  let t = src.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    blocks.push(`<pre><button class="copy-btn">copy</button><code data-lang="${lang}">${esc(code.replace(/\n$/, ""))}</code></pre>`);
    return `\n@@CB${blocks.length - 1}@@\n`;
  });

  t = esc(t);

  const inline = (s) => s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|\W)\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');

  const out = [];
  let list = null;                                  // 'ul' | 'ol' | null
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };

  for (const raw of t.split("\n")) {
    const line = raw.trimEnd();
    let m;
    if (/^@@CB\d+@@$/.test(line.trim())) { closeList(); out.push(line.trim()); continue; }
    if (!line.trim()) { closeList(); continue; }
    if ((m = line.match(/^(#{1,4})\s+(.*)$/))) {
      closeList();
      const n = m[1].length;
      out.push(`<h${n}>${inline(m[2])}</h${n}>`);
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { closeList(); out.push("<hr>"); continue; }
    if ((m = line.match(/^\s*[-*+]\s+(.*)$/))) {
      if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
      out.push(`<li>${inline(m[1])}</li>`); continue;
    }
    if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
      out.push(`<li>${inline(m[1])}</li>`); continue;
    }
    if ((m = line.match(/^&gt;\s?(.*)$/))) {
      closeList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue;
    }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  closeList();

  return out.join("\n").replace(/@@CB(\d+)@@/g, (_, i) => blocks[+i]);
}

/* ------------------------------------------------------------------ api */

const api = {
  async get(u) { const r = await fetch(u); if (!r.ok) throw new Error(await r.text()); return r.json(); },
  async send(u, method, body) {
    const r = await fetch(u, {
      method, headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!r.ok) throw new Error(await r.text());
    return r.status === 204 ? null : r.json();
  },
};

/* ------------------------------------------------------------------ chats */

async function refreshChats() {
  const { chats } = await api.get("/api/chats");
  state.chats = chats;
  const list = $("#chat-list");
  list.innerHTML = "";
  for (const c of chats) {
    const item = el("div", "chat-item" + (state.current?.id === c.id ? " active" : ""));
    const t = el("div", "ci-title"); t.textContent = c.title || "New chat";
    const m = el("div", "ci-meta");
    m.textContent = `${c.count} msg · ${c.model || ""}`;
    item.append(t, m);
    item.onclick = () => openChat(c.id);
    list.append(item);
  }
}

async function newChat() {
  const model = $("#model-select").value || undefined;
  const chat = await api.send("/api/chats", "POST", { model });
  await refreshChats();
  await openChat(chat.id);
  $("#input").focus();
}

async function openChat(id) {
  state.current = await api.get(`/api/chats/${id}`);
  $("#chat-title").value = state.current.title || "";
  if (state.current.model) $("#model-select").value = state.current.model;
  render();
  await refreshChats();
  $("#sidebar").classList.remove("open");
}

function render() {
  const box = $("#messages");
  box.innerHTML = "";
  const msgs = state.current?.messages || [];
  if (!msgs.length) {
    const e = el("div"); e.id = "empty";
    e.innerHTML = `<h1>Local chat</h1><p class="muted">Model inference runs on your RTX 5070 Ti. Web search is optional.</p>`;
    box.append(e);
    return;
  }
  msgs.forEach((m, i) => box.append(bubble(m.role, m.content, i)));
  box.scrollTop = box.scrollHeight;
}

function bubble(role, content, idx) {
  const wrap = el("div", `msg ${role}`);
  const av = el("div", "avatar"); av.textContent = role === "user" ? "You" : "AI";
  const b = el("div", "bubble");
  const who = el("div", "who"); who.textContent = role === "user" ? "You" : (state.current?.model || "assistant");
  const body = el("div", "body");
  body.innerHTML = md(content);

  const actions = el("div", "msg-actions");
  const copy = el("button"); copy.textContent = "copy";
  copy.onclick = () => navigator.clipboard.writeText(content).then(() => { copy.textContent = "copied"; setTimeout(() => copy.textContent = "copy", 1200); });
  actions.append(copy);
  if (role === "user") {
    const rem = el("button"); rem.textContent = "→ memory";
    rem.title = "Save this as a remembered fact";
    rem.onclick = () => addToMemory(content);
    actions.append(rem);
  }

  b.append(who, body, actions);
  wrap.append(av, b);
  wireCopyButtons(body);
  return wrap;
}

function wireCopyButtons(scope) {
  scope.querySelectorAll("pre .copy-btn").forEach((btn) => {
    btn.onclick = () => {
      const code = btn.parentElement.querySelector("code");
      navigator.clipboard.writeText(code.textContent).then(() => {
        btn.textContent = "copied"; setTimeout(() => btn.textContent = "copy", 1200);
      });
    };
  });
}

/* ------------------------------------------------------------------ send + stream */

async function send() {
  const input = $("#input");
  const text = input.value.trim();
  if (!text || state.streaming) return;
  if (!state.current) await newChat();

  input.value = ""; autosize();
  const box = $("#messages");
  if ($("#empty")) box.innerHTML = "";
  box.append(bubble("user", text));

  // live assistant bubble, filled as deltas arrive
  const wrap = el("div", "msg assistant");
  const av = el("div", "avatar"); av.textContent = "AI";
  const b = el("div", "bubble");
  const who = el("div", "who"); who.textContent = state.current.model || "assistant";
  const body = el("div", "body");
  body.innerHTML = '<span class="cursor"></span>';
  b.append(who, body); wrap.append(av, b); box.append(wrap);
  box.scrollTop = box.scrollHeight;

  setStreaming(true);
  let acc = "", thoughts = "";
  let details = null;   // created lazily: only reasoning models emit anything here
  const t0 = performance.now();
  state.abort = new AbortController();

  try {
    const r = await fetch(`/api/chats/${state.current.id}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: text,
        model: $("#model-select").value || undefined,
        web: $("#web-search").checked,
      }),
      signal: state.abort.signal,
    });
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let stick = true;
    box.onscroll = () => { stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80; };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const p of parts) {
        const line = p.replace(/^data: /, "").trim();
        if (!line) continue;
        let obj; try { obj = JSON.parse(line); } catch { continue; }
        if (obj.error) { showError(obj.error); continue; }
        if (obj.notice) { $("#hint").textContent = obj.notice; }
        if (obj.thinking) {
          thoughts += obj.thinking;
          if (!details) {
            details = el("details", "thoughts");
            const sm = el("summary"); sm.textContent = "reasoning";
            const pre = el("div", "thought-body");
            details.append(sm, pre);
            b.insertBefore(details, body);
          }
          details.querySelector(".thought-body").textContent = thoughts;
          if (stick) box.scrollTop = box.scrollHeight;
        }
        if (obj.delta) {
          acc += obj.delta;
          body.innerHTML = md(acc) + '<span class="cursor"></span>';
          wireCopyButtons(body);
          if (stick) box.scrollTop = box.scrollHeight;
        }
        if (obj.done) {
          const secs = (performance.now() - t0) / 1000;
          const tps = obj.eval_count ? (obj.eval_count / secs).toFixed(1) : null;
          $("#hint").textContent = tps ? `${obj.eval_count} tokens · ${secs.toFixed(1)}s · ${tps} tok/s` : "";
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") showError(`${e.name}: ${e.message}`);
  } finally {
    body.innerHTML = md(acc || "_(no output)_");
    wireCopyButtons(body);
    setStreaming(false);
    state.current = await api.get(`/api/chats/${state.current.id}`);
    if (!$("#chat-title").value) $("#chat-title").value = state.current.title || "";
    await refreshChats();
  }
}

function setStreaming(on) {
  state.streaming = on;
  $("#send").classList.toggle("hidden", on);
  $("#stop").classList.toggle("hidden", !on);
  $("#input").disabled = on;
}

function showError(msg) {
  const e = el("div", "err");
  e.textContent = msg;
  $("#messages").append(e);
}

/* ------------------------------------------------------------------ memory + settings */

async function loadMemory() {
  const { facts } = await api.get("/api/memory");
  $("#memory-text").value = facts.join("\n");
  $("#mem-count").textContent = facts.length;
}

async function saveMemory() {
  const facts = $("#memory-text").value.split("\n").map((s) => s.trim()).filter(Boolean);
  await api.send("/api/memory", "PUT", { facts });
  $("#mem-count").textContent = facts.length;
  $("#memory-status").textContent = `saved ${facts.length}`;
  setTimeout(() => ($("#memory-status").textContent = ""), 1600);
}

async function addToMemory(text) {
  const { facts } = await api.get("/api/memory");
  const line = text.split("\n")[0].slice(0, 200);
  if (!facts.includes(line)) facts.push(line);
  await api.send("/api/memory", "PUT", { facts });
  $("#mem-count").textContent = facts.length;
  $("#hint").textContent = "saved to memory";
  setTimeout(() => ($("#hint").textContent = ""), 1600);
}

async function loadModels() {
  const { models, error } = await api.get("/api/models");
  const sels = [$("#model-select"), $("#set-model")];
  sels.forEach((s) => (s.innerHTML = ""));
  if (error || !models.length) {
    $("#hint").textContent = error ? `Ollama unreachable — ${error}` : "No models pulled. Try: ollama pull qwen3:4b";
    return;
  }
  for (const m of models) {
    const gb = (m.size / 1e9).toFixed(1);
    sels.forEach((s) => {
      const o = el("option");
      o.value = m.name;
      o.textContent = `${m.name}  (${gb} GB)`;
      s.append(o);
    });
  }
  const want = state.settings.model;
  sels.forEach((s) => { if (want && [...s.options].some((o) => o.value === want)) s.value = want; });
}

async function loadSettings() {
  state.settings = await api.get("/api/settings");
  $("#set-system").value = state.settings.system || "";
  $("#set-temp").value = state.settings.temperature;
  $("#temp-val").textContent = state.settings.temperature;
  $("#set-ctx").value = String(state.settings.num_ctx);
}

async function saveSettings() {
  const body = {
    model: $("#set-model").value || undefined,
    system: $("#set-system").value,
    temperature: parseFloat($("#set-temp").value),
    num_ctx: parseInt($("#set-ctx").value, 10),
  };
  state.settings = await api.send("/api/settings", "PUT", body);
  $("#settings-status").textContent = "saved";
  setTimeout(() => ($("#settings-status").textContent = ""), 1600);
}

/* ------------------------------------------------------------------ misc wiring */

function autosize() {
  const i = $("#input");
  i.style.height = "auto";
  i.style.height = Math.min(i.scrollHeight, 220) + "px";
}

function openDrawer(sel) { $(sel).classList.remove("hidden"); $("#scrim").classList.remove("hidden"); }
function closeDrawers() {
  $("#memory-panel").classList.add("hidden");
  $("#settings-panel").classList.add("hidden");
  $("#scrim").classList.add("hidden");
}

function init() {
  $("#new-chat").onclick = newChat;
  $("#send").onclick = send;
  $("#stop").onclick = () => state.abort?.abort();

  $("#input").addEventListener("input", autosize);
  $("#input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });

  $("#chat-title").addEventListener("change", async () => {
    if (!state.current) return;
    await api.send(`/api/chats/${state.current.id}`, "PATCH", { title: $("#chat-title").value });
    await refreshChats();
  });

  $("#model-select").addEventListener("change", async () => {
    if (!state.current) return;
    await api.send(`/api/chats/${state.current.id}`, "PATCH", { model: $("#model-select").value });
    await refreshChats();
  });

  $("#delete-chat").onclick = async () => {
    if (!state.current || !confirm("Delete this chat?")) return;
    await api.send(`/api/chats/${state.current.id}`, "DELETE");
    state.current = null;
    $("#chat-title").value = "";
    render();
    await refreshChats();
  };

  $("#open-memory").onclick = () => { loadMemory(); openDrawer("#memory-panel"); };
  $("#open-settings").onclick = () => { loadSettings().then(loadModels); openDrawer("#settings-panel"); };
  $("#save-memory").onclick = saveMemory;
  $("#save-settings").onclick = saveSettings;
  $("#set-temp").addEventListener("input", (e) => ($("#temp-val").textContent = e.target.value));
  $("#web-search").addEventListener("change", (e) => {
    $("#web-note").textContent = e.target.checked
      ? "on — query and selected page requests use the internet"
      : "off — model knowledge only";
  });
  document.querySelectorAll(".close-drawer").forEach((b) => (b.onclick = closeDrawers));
  $("#scrim").onclick = closeDrawers;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawers(); });

  (async () => {
    await loadSettings();
    await loadModels();
    await loadMemory();
    await refreshChats();
    if (state.chats.length) await openChat(state.chats[0].id);
    $("#input").focus();
  })();
}

init();
