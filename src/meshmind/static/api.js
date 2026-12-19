// MeshMind studio: API client and live job events. No external scripts, no inline code (CSP default-src 'self').
"use strict";
const TOKEN = document.querySelector('meta[name="meshmind-token"]').content;
const $ = (s, root) => (root || document).querySelector(s);
const $$ = (s, root) => Array.from((root || document).querySelectorAll(s));

class ApiError extends Error {
  constructor(status, code, message) { super(message); this.status = status; this.code = code; }
}

async function api(method, path, body, raw) {
  const opts = { method, headers: {} };
  if (method !== "GET") opts.headers["X-MeshMind-Token"] = TOKEN;
  if (raw) { opts.body = body; opts.headers["Content-Type"] = raw; }
  else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  const isJson = (r.headers.get("content-type") || "").includes("json");
  const data = isJson ? await r.json() : null;
  if (!r.ok) {
    const code = data && (data.code || (data.error && data.error.code));
    const msg = (data && (data.safe_message || (data.error && data.error.safe_message) || data.detail)) || `HTTP ${r.status}`;
    throw new ApiError(r.status, code, typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

// Live job events over SSE with a polling fallback. The server keeps a bounded replay ring; a
// `resync` event means the client fell behind and should reload its snapshot.
const Events = {
  cursor: 0, source: null, listeners: [], onResync: [],
  on(fn) { this.listeners.push(fn); },
  emit(e) { this.listeners.forEach((fn) => { try { fn(e); } catch (err) { console.error(err); } }); },
  start() {
    if (!window.EventSource) { this.poll(); return; }
    const open = () => {
      this.source = new EventSource(`/v1/events?cursor=${this.cursor}&max_seconds=25`);
      this.source.addEventListener("job", (m) => { this.cursor = Number(m.lastEventId) || this.cursor; this.emit(JSON.parse(m.data)); });
      this.source.addEventListener("resync", (m) => { this.cursor = JSON.parse(m.data).cursor; this.onResync.forEach((f) => f()); });
      this.source.onerror = () => { this.source.close(); setTimeout(open, 2000); };
    };
    api("GET", "/v1/events/poll?cursor=0&limit=500").then((b) => { this.cursor = b.cursor; open(); }).catch(() => setTimeout(() => this.start(), 3000));
  },
  async poll() {
    try {
      const b = await api("GET", `/v1/events/poll?cursor=${this.cursor}`);
      if (b.resync) this.onResync.forEach((f) => f());
      this.cursor = b.cursor; b.events.forEach((e) => this.emit(e));
    } catch (err) { console.warn(err); }
    setTimeout(() => this.poll(), 1500);
  },
};

// Wait for one job to reach a final state, driven by events with a slow poll as a safety net.
function waitJob(jobId, onState) {
  return new Promise((resolve) => {
    const done = (j) => ["SUCCEEDED", "FAILED", "CANCELLED"].includes(j.state);
    let finished = false;
    const finish = async () => { if (finished) return; finished = true; resolve(await api("GET", `/v1/jobs/${jobId}`)); };
    Events.on((e) => { if (e.job_id === jobId && !finished) { if (onState) onState(e.state); if (done(e)) finish(); } });
    const tick = async () => { if (finished) return; const j = await api("GET", `/v1/jobs/${jobId}`); if (done(j)) finish(); else setTimeout(tick, 2500); };
    setTimeout(tick, 1200);
  });
}

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "text") e.textContent = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  kids.flat().forEach((c) => { if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : String(c)); });
  return e;
}
function table(headers, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, headers.map((h) => el("th", {}, h)))),
    el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c) => (c instanceof Node ? el("td", {}, c) :
      c && typeof c === "object" ? el("td", { class: c.cls }, c.t) : el("td", {}, c ?? "–")))))));
}
const pill = (text, cls) => el("span", { class: `pill ${cls || ""}` }, text);
const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : typeof x === "number" ? x.toFixed(d) : x);
const shortId = (id) => (id ? id.slice(0, 12) : "–");
