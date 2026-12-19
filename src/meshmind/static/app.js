// MeshMind studio: wiring. State lives here; panels and the viewer only render what they are given.
"use strict";
const App = (() => {
  const S = { project: null, asset: null, rev: null, revData: null, role: "lod0", tab: "report", projects: [], assets: [], checks: null, jobs: new Map() };
  const FINAL = ["SUCCEEDED", "FAILED", "CANCELLED"];

  function say(msg, cls) { const s = $("#status"); s.textContent = msg; s.className = cls || ""; }

  // ------------------------------------------------------------------ tabs
  function tabs(group, onChange) {
    const bar = $(`.tabs[data-group="${group}"]`); const panes = $$(".pane", bar.parentElement).filter((p) => p.parentElement === bar.parentElement);
    bar.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-tab]"); if (!b) return;
      $$("button", bar).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-selected", x === b); });
      panes.forEach((p) => (p.hidden = p.dataset.pane !== b.dataset.tab));
      if (onChange) onChange(b.dataset.tab);
    });
  }
  function showTab(group, name) { const b = $(`.tabs[data-group="${group}"] button[data-tab="${name}"]`); if (b) b.click(); }

  // ------------------------------------------------------------------ tree
  function item(label, sub, selected, onPick, extra) {
    const li = el("li", { tabindex: 0, role: "option", "aria-selected": selected, class: selected ? "sel" : "" }, el("span", {}, label), extra || null, sub ? el("small", {}, sub) : null);
    li.addEventListener("click", onPick); li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(); } });
    return li;
  }
  async function loadProjects() {
    S.projects = await api("GET", "/v1/projects");
    if (S.project && !S.projects.some((p) => p.id === S.project)) S.project = null;
    if (!S.project && S.projects.length) S.project = S.projects[0].id;
    $("#projects").replaceChildren(...S.projects.map((p) => item(p.name, p.profile_id, p.id === S.project, () => { S.project = p.id; S.asset = null; S.rev = null; refresh(); })));
    if (!S.projects.length) $("#projects").append(el("li", { class: "muted" }, "No projects yet."));
  }
  async function loadAssets() {
    const ul = $("#assets"); ul.replaceChildren(); if (!S.project) return;
    S.assets = await api("GET", `/v1/assets?project_id=${S.project}`);
    if (S.asset && !S.assets.some((a) => a.id === S.asset)) S.asset = null;
    if (!S.asset && S.assets.length) S.asset = S.assets[0].id;
    S.assets.forEach((a) => ul.append(item(a.title, `v${a.version}${a.active_revision ? " · " + shortId(a.active_revision) : ""}`, a.id === S.asset,
      () => { S.asset = a.id; S.rev = null; refresh(); })));
    if (!S.assets.length) ul.append(el("li", { class: "muted" }, "No assets. Use Create below."));
  }
  async function refresh() {
    await loadProjects(); await loadAssets();
    const a = S.assets.find((x) => x.id === S.asset);
    if (a && !S.rev) S.rev = a.active_revision;
    $("#empty").hidden = !!S.rev;
    if (S.rev) await showRevision(S.rev); else { Viewer.clear(); S.revData = null; updateActions(); $("#rev-label").textContent = "No revision selected"; }
    loadJobs();
  }

  // ------------------------------------------------------------------ revision
  async function showRevision(rid) {
    S.rev = rid; $("#empty").hidden = true;
    const rev = await api("GET", `/v1/revisions/${rid}`); S.revData = rev;
    $("#rev-label").replaceChildren(el("strong", {}, rev.source_kind), ` · ${shortId(rev.id)}`,
      rev.meta.ai_generated === false ? pill("not AI", "muted") : rev.meta.ai_generated ? pill("AI generated", "warn") : null);
    const roles = ["lod0", "lod1", "lod2", "mesh"].filter((r) => rev.artifacts[r]);
    if (!roles.includes(S.role)) S.role = roles[0] || "mesh";
    $("#role").replaceChildren(...roles.map((r) => el("option", { selected: r === S.role }, r)));
    $("#role").disabled = !roles.length;
    S.checks = null;
    showConceptPicker(rev);
    if (roles.length) {
      const m = await Viewer.load(rid, S.role);
      if (m) $("#mesh-stats").textContent = `${m.triangles.toLocaleString()} tris · ${m.vertices.toLocaleString()} verts`;
    } else { Viewer.clear(); $("#mesh-stats").textContent = ""; }
    updateActions(); await renderTab();
  }
  function showConceptPicker(rev) {
    const box = $("#concept-picker"); const grid = $("#concept-grid");
    const show = rev.source_kind === "concept" || rev.source_kind === "conditioning";
    box.hidden = !show; grid.replaceChildren(); if (!show) return;
    if (rev.source_kind === "conditioning") {
      $("h3", box).textContent = "Conditioning image ready. Reconstruct turns it into a mesh.";
      grid.append(el("figure", {}, el("img", { src: `/v1/revisions/${rev.id}/image/image`, alt: "Conditioning image" }), el("figcaption", {}, rev.report && rev.report.brief || "")));
      return;
    }
    $("h3", box).textContent = "Pick a concept to reconstruct";
    [0, 1, 2, 3].filter((i) => rev.artifacts[`concept_${i}`]).forEach((i) => {
      const b = el("button", { class: "concept", title: `Use concept ${i + 1}` }, el("img", { src: `/v1/revisions/${rev.id}/image/concept_${i}`, alt: `Concept ${i + 1}` }), el("span", {}, `Use #${i + 1}`));
      b.addEventListener("click", guard(async () => { const r = await api("POST", `/v1/revisions/${rev.id}/select`, { index: i, size: 512 }); say(`Concept ${i + 1} selected. Reconstructing…`); await showRevision(r.id); await reconstruct(); }));
      grid.append(b);
    });
  }
  function updateActions() {
    const r = S.revData; const kind = r && r.source_kind; const hasMesh = r && ["mesh"].some((x) => r.artifacts[x]);
    const isLod = kind === "lod";
    $("#act-reconstruct").disabled = kind !== "conditioning";
    $("#act-repair").disabled = !hasMesh || isLod;
    $("#act-variant").disabled = !hasMesh || isLod;
    $("#act-optimize").disabled = !hasMesh || isLod;
    $("#act-pipeline").disabled = !hasMesh || isLod;
    ["#act-approve", "#act-reject", "#act-export"].forEach((b) => ($(b).disabled = !isLod));
  }
  async function renderTab() {
    const r = S.revData; if (!r) return;
    try {
      if (S.tab === "report") Panels.report($("#pane-report"), r);
      else if (S.tab === "checks") S.checks = await Panels.checks($("#pane-checks"), r);
      else if (S.tab === "materials") await Panels.materials($("#pane-materials"), r, r.artifacts[S.role] ? S.role : "mesh", materialEdit);
      else if (S.tab === "views") Panels.views($("#pane-views"), r, S.role);
      else if (S.tab === "history") await Panels.history($("#pane-history"), S.asset, S.rev, showRevision, restore);
    } catch (err) { say(err.message, "fail"); }
  }

  // ------------------------------------------------------------------ jobs
  function jobRow(j) {
    const cls = { SUCCEEDED: "pass", FAILED: "fail", CANCELLED: "muted", RUNNING: "run", LEASED: "run", QUEUED: "" }[j.state] || "";
    const li = el("li", { class: cls }, el("span", { class: "dot" }), el("strong", {}, j.stage), el("span", { class: "muted" }, ` ${shortId(j.id)}`),
      el("span", { class: "state" }, j.state.toLowerCase()),
      j.error_message ? el("small", { class: "err" }, j.error_message) : null,
      !FINAL.includes(j.state) ? el("button", { class: "ghost small", onclick: guard(async () => { await api("POST", `/v1/jobs/${j.id}/cancel`); loadJobs(); }) }, "Cancel") : null);
    if (j.result_revision) li.addEventListener("dblclick", () => showRevision(j.result_revision));
    return li;
  }
  async function loadJobs() {
    const list = await api("GET", `/v1/jobs?limit=12${S.asset ? "&asset_id=" + S.asset : ""}`);
    $("#jobs").replaceChildren(...list.map(jobRow));
    if (!list.length) $("#jobs").append(el("li", { class: "muted" }, "No jobs yet."));
  }
  let jobsTimer = null;
  Events.on((e) => { clearTimeout(jobsTimer); jobsTimer = setTimeout(loadJobs, 150); });
  Events.onResync.push(() => refresh());

  async function run(stage, params) {
    if (!S.asset) throw new Error("Pick or add an asset first.");
    say(`${stage}: queued…`);
    const job = await api("POST", "/v1/jobs", { asset_id: S.asset, stage, params });
    const done = await waitJob(job.id, (s) => say(`${stage}: ${s.toLowerCase()}…`));
    if (done.state !== "SUCCEEDED") { say(`${stage} ${done.state.toLowerCase()}: ${done.error_message || done.error_code || ""}`, "fail"); return null; }
    say(`${stage} done.`, "pass"); S.rev = done.result_revision; await loadAssets(); await showRevision(done.result_revision);
    return done;
  }
  function guard(fn) { return async (e) => { if (e && e.preventDefault) e.preventDefault(); try { await fn(e); } catch (err) { say(err.message, "fail"); } }; }
  const profileOf = () => (S.projects.find((p) => p.id === S.project) || {}).profile_id || "lowpoly-prop";

  async function reconstruct() { await run("reconstruct", { parent_revision: S.rev, model: "reference-procedural", seed: 0 }); }
  async function materialEdit(edits) { await run("material_edit", { parent_revision: S.rev, edits }); }
  async function restore(rid, version) {
    const a = await api("POST", `/v1/assets/${S.asset}/restore`, { revision_id: rid, expected_version: version, reason: "restored from studio" });
    say(`Active revision is now ${shortId(a.active_revision)}.`, "pass"); await loadAssets(); await showRevision(rid);
  }

  async function ensureAsset(title) {
    if (!S.project) {
      const p = await api("POST", "/v1/projects", { name: "My props", profile: "lowpoly-prop" }); S.project = p.id;
    }
    const a = await api("POST", "/v1/assets", { project_id: S.project, title: title.slice(0, 120) }); S.asset = a.id; S.rev = null; await loadProjects(); await loadAssets();
    return a;
  }

  // ------------------------------------------------------------------ dialogs
  function ask(title, fields) {
    return new Promise((resolve) => {
      const d = $("#dialog"); const f = $("#dialog-form");
      f.replaceChildren(el("h3", {}, title), ...fields.map((x) => x.type === "textarea"
        ? el("label", {}, x.label, el("textarea", { name: x.name, rows: 3, required: x.required, minlength: x.minlength }))
        : x.type === "check" ? el("label", { class: "check" }, el("input", { type: "checkbox", name: x.name }), x.label)
          : el("label", {}, x.label, el("input", { name: x.name, value: x.value || "", required: x.required, maxlength: 120 }))),
      el("div", { class: "row end" }, el("button", { value: "cancel", formnovalidate: true }, "Cancel"), el("button", { value: "ok", class: "primary" }, "OK")));
      d.onclose = () => resolve(d.returnValue === "ok" ? Object.fromEntries(new FormData(f)) : null);
      d.showModal();
    });
  }

  // ------------------------------------------------------------------ styles and models
  async function loadStyles() {
    const list = await api("GET", "/v1/styles");
    $$(".style-select").forEach((sel) => { const cur = sel.value; sel.replaceChildren(...list.map((s) => el("option", { value: s.id, selected: s.id === cur }, `${s.name}${s.version > 1 ? " v" + s.version : ""}`))); });
  }
  async function loadModels() {
    const list = await api("GET", "/v1/models");
    $$(".model-select").forEach((sel) => sel.replaceChildren(...list.filter((m) => m.stage === sel.dataset.stage || m.id === "reference-procedural")
      .sort((a, b) => Number(b.ready) - Number(a.ready))
      .map((m) => el("option", { value: m.id, selected: m.ready }, `${m.id}${m.ready ? " (ready)" : " (blocked)"}`))));
  }

  // ------------------------------------------------------------------ wiring
  function wire() {
    tabs("create"); tabs("inspect", (t) => { S.tab = t; if (t === "system") Panels.system($("#pane-system")).catch((e) => say(e.message, "fail")); else renderTab(); });
    $("#new-project").addEventListener("submit", guard(async (e) => { const f = new FormData(e.target);
      const p = await api("POST", "/v1/projects", { name: f.get("name"), profile: f.get("profile") }); S.project = p.id; S.asset = null; S.rev = null; e.target.reset(); await refresh(); }));
    $("#project-menu").addEventListener("click", guard(async () => { const p = S.projects.find((x) => x.id === S.project); if (!p) return;
      const r = await ask(`Project "${p.name}"`, [{ name: "name", label: "Name", value: p.name, required: true }, { name: "archive", type: "check", label: "Archive this project" }]);
      if (!r) return; if (r.name && r.name !== p.name) await api("POST", `/v1/projects/${p.id}/rename`, { name: r.name });
      if (r.archive) { await api("POST", `/v1/projects/${p.id}/archive`, { archived: true }); S.project = null; S.asset = null; S.rev = null; } await refresh(); }));
    $("#asset-menu").addEventListener("click", guard(async () => { const a = S.assets.find((x) => x.id === S.asset); if (!a) return;
      const r = await ask(`Asset "${a.title}"`, [{ name: "name", label: "Title", value: a.title, required: true }, { name: "archive", type: "check", label: "Archive this asset" }]);
      if (!r) return; if (r.name && r.name !== a.title) await api("POST", `/v1/assets/${a.id}/rename`, { name: r.name });
      if (r.archive) { await api("POST", `/v1/assets/${a.id}/archive`, { archived: true }); S.asset = null; S.rev = null; } await refresh(); }));

    $("#concept-form").addEventListener("submit", guard(async (e) => { const f = new FormData(e.target); const brief = f.get("brief");
      await ensureAsset(brief); await run("concept", { brief, style: f.get("style"), model: f.get("model"), seeds: [1, 2, 3, 4] }); }));
    $("#reference-form").addEventListener("submit", guard(async (e) => { const f = new FormData(e.target); const file = f.get("file");
      if (!file || !file.size) throw new Error("Choose a PNG or JPEG.");
      await ensureAsset(f.get("brief"));
      const q = new URLSearchParams({ brief: f.get("brief"), rights: f.get("rights"), filename: file.name, size: "512" });
      const r = await api("POST", `/v1/assets/${S.asset}/reference?${q}`, file, file.type || "application/octet-stream");
      say("Reference image stored. Reconstruct turns it into a mesh.", "pass"); await loadAssets(); await showRevision(r.id); }));
    $("#generate-form").addEventListener("submit", guard(async (e) => { const f = new FormData(e.target); const brief = f.get("brief") || "a wooden crate";
      await ensureAsset(brief); await run("generate", { adapter: "procedural", brief, seed: Number(f.get("seed") || 1) }); }));
    $("#import-form").addEventListener("submit", guard(async (e) => { const f = new FormData(e.target); const file = f.get("file"); const fx = f.get("fixture");
      if (!fx && (!file || !file.size)) throw new Error("Pick a fixture or choose a .glb file.");
      if (!S.project) { const p = await api("POST", "/v1/projects", { name: "My props", profile: "lowpoly-prop" }); S.project = p.id; }
      const title = fx ? fx.replace(/_/g, " ") : file.name.replace(/\.glb$/i, "");
      const a = await api("POST", "/v1/assets", { project_id: S.project, title, fixture: fx || null }); S.asset = a.id; S.rev = null;
      if (!fx) { const q = new URLSearchParams({ rights: f.get("rights"), filename: file.name }); const r = await api("POST", `/v1/assets/${a.id}/import?${q}`, file, "model/gltf-binary"); S.rev = r.id; }
      e.target.reset(); await refresh(); }));

    $("#act-reconstruct").addEventListener("click", guard(reconstruct));
    $("#act-repair").addEventListener("click", guard(() => run("repair", { parent_revision: S.rev })));
    $("#act-variant").addEventListener("click", guard(() => run("style_variant", { parent_revision: S.rev, style: $("#style-variant").value })));
    $("#act-optimize").addEventListener("click", guard(() => run("optimize", { parent_revision: S.rev, profile: profileOf(), samples: 2000 })));
    $("#act-pipeline").addEventListener("click", guard(async () => {
      await api("POST", "/v1/pipelines", { asset_id: S.asset, stages: [{ stage: "repair", params: {} }, { stage: "optimize", params: { profile: profileOf(), samples: 2000 } }] });
      say("Pipeline queued: repair, then build LODs. Each step waits for the one before it.");
    }));
    $("#act-approve").addEventListener("click", guard(async () => {
      const c = S.checks || await api("GET", `/v1/revisions/${S.rev}/checks`);
      if (c.qualified) { await api("POST", "/v1/reviews", { revision_id: S.rev, decision: "approve" }); say("Approved.", "pass"); }
      else {
        const r = await ask(`Not qualified: ${c.hard_blockers.join(", ")}. Approve with an override?`, [{ name: "note", type: "textarea", label: "Why is this acceptable? (at least 10 characters, kept in the bundle)", required: true, minlength: 10 }]);
        if (!r) return; await api("POST", "/v1/reviews", { revision_id: S.rev, decision: "approve", override: true, note: r.note }); say("Approved with a recorded override.", "warn");
      }
      await showRevision(S.rev);
    }));
    $("#act-reject").addEventListener("click", guard(async () => { const r = await ask("Reject this revision?", [{ name: "note", type: "textarea", label: "Note (optional)" }]);
      if (!r) return; await api("POST", "/v1/reviews", { revision_id: S.rev, decision: "reject", note: r.note || "" }); say("Rejected.", "warn"); await showRevision(S.rev); }));
    $("#act-export").addEventListener("click", guard(async () => { const x = await api("POST", "/v1/exports", { revision_id: S.rev });
      say(`Export ${x.verification.ok ? "verified" : "FAILED verification"} (${x.verification.checks.length} checks). Downloading…`, x.verification.ok ? "pass" : "fail");
      el("a", { href: `/v1/exports/${x.export_id}/bundle`, download: x.filename }).click(); }));

    $("#role").addEventListener("change", guard(async () => { S.role = $("#role").value; const m = await Viewer.load(S.rev, S.role);
      if (m) $("#mesh-stats").textContent = `${m.triangles.toLocaleString()} tris · ${m.vertices.toLocaleString()} verts`; renderTab(); }));
    $$(".seg button[data-mode]").forEach((b) => b.addEventListener("click", () => { $$(".seg button").forEach((x) => x.classList.toggle("on", x === b)); Viewer.set({ mode: b.dataset.mode }); }));
    $("#wire").addEventListener("change", (e) => Viewer.set({ wire: e.target.checked }));
    $("#tex").addEventListener("change", (e) => Viewer.set({ tex: e.target.checked }));
    $("#reset-view").addEventListener("click", () => Viewer.reset());
    if (!Viewer.ok) say("WebGL is not available in this browser; reports, checks and renders still work.", "warn");
  }

  async function boot() {
    wire();
    try { const h = await api("GET", "/v1/health"); $("#health").textContent = `v${h.version} · local`; $("#health").classList.add("pass"); }
    catch { $("#health").textContent = "offline"; $("#health").classList.add("fail"); }
    await Promise.all([loadStyles(), loadModels()]);
    Events.start();
    await refresh();
  }
  boot().catch((e) => say(e.message, "fail"));
  return { say, loadStyles, refresh, showRevision, state: S };
})();
