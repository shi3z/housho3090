// Parallel Research page. Everything from the model or the web goes in as text (textContent), never as HTML.
const $ = (id) => document.getElementById(id);
let run = null;
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
};

$("form").addEventListener("submit", async (e) => {
  e.preventDefault(); $("error").textContent = "";
  try {
    const j = await post("/api/research", { goal: $("goal").value, n: +$("n").value, mode: $("mode").value, corpus: $("corpus").checked });
    run = j.id; history.replaceState(null, "", "#" + run);
  } catch (err) { $("error").textContent = err.message; }
});
$("stop").addEventListener("click", () => run && post(`/api/research/${run}/stop`, {}));

const gauge = (label, value, frac) => {
  const g = el("div", undefined, "g"); g.append(el("b", value), el("span", label));
  if (frac !== undefined) { const b = el("div", undefined, "bar"), i = el("i"); i.style.width = Math.min(100, frac * 100) + "%"; b.append(i); g.append(b); }
  return g;
};
const stClass = (s) => "st-" + (s.startsWith("wait") ? "waiting" : s);

function draw(s) {
  $("state").textContent = `${s.status} · ${s.seconds}s`;
  $("stop").hidden = s.status !== "running"; $("start").disabled = s.status === "running";
  const st = s.stats || {}, w = s.web || {}, ev = s.evidence || {}, tk = s.tokens || {};
  const req = (w.requested || 0) + (w.search_requested || 0), net = (w.network || 0) + (w.search_network || 0);
  $("gauges").replaceChildren(
    gauge("KV共有率", Math.round((st.kv_shared || 0) * 100) + "%", st.kv_shared || 0),
    gauge("GPU使用率", (st.gpu_util ?? 0) + "%", (st.gpu_util || 0) / 100),
    gauge("GPUメモリ", ((st.gpu_mem_mib || 0) / 1024).toFixed(1) + " GiB", (st.gpu_mem_mib || 0) / 24576),
    gauge("生成トークン", (st.decode_tokens ?? 0).toLocaleString()),
    gauge("Prefill評価 / KV共有で省略", `${(st.prefill_tokens || 0).toLocaleString()} / ${(st.cached_tokens || 0).toLocaleString()}`),
    gauge("Web要求 → 実通信", `${req} → ${net}`, req ? 1 - net / req : 0),
    gauge("コンテンツ重複", String(w.dup_content || 0)),
    gauge("検証済み事実", `${ev.facts || 0} (確認済み ${ev.confirmed || 0}, 矛盾 ${ev.conflicts || 0})`));
  const tb = $("agents").tBodies[0]; tb.replaceChildren();
  for (const a of s.agents) {
    const tr = el("tr"), t = el("td", a.status, stClass(a.status));
    tr.append(el("td", a.id), el("td", a.name), t, el("td", a.url, "url"), el("td", `${a.facts} (r${a.rounds})`));
    tr.title = a.summary || ""; tb.append(tr);
  }
  $("evsum").textContent = `${ev.sources || 0} 件のソース`;
  $("facts").replaceChildren(...s.facts.slice().reverse().map((f) => { const li = el("li", `${f.subject} · ${f.attribute} = ${f.value} `); li.append(el("em", `(#${f.agent})`)); return li; }));
  $("log").replaceChildren(...s.log.slice().reverse().map((l) => el("li", `${l.t}s ${l.kind} ${l.items ? l.items.join(" / ") : l.text || ""}`)));
  $("error").textContent = s.error || (s.errors && s.errors.length ? s.errors.join(" / ") : "");
  if (s.report) $("report").textContent = s.report;
}

async function tick() {
  try {
    if (!run) { const l = await (await fetch("/api/research")).json(); const last = l[l.length - 1]; if (last) run = last.id; }
    if (run) draw(await (await fetch(`/api/research/${run}`)).json());
  } catch (e) { /* the server restarts now and then */ }
  setTimeout(tick, 1000);
}
if (location.hash.length > 1) run = location.hash.slice(1);
tick();
