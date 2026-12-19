// MeshMind studio: inspector panels (report, checks, materials, views, history, system).
"use strict";
const Panels = (() => {
  const statusCls = (s) => ({ pass: "pass", fail: "fail", unknown: "warn", skip: "muted" }[s] || "");
  const img = (src, alt, cls) => el("img", { src, alt, loading: "lazy", class: cls || "shot" });
  const kv = (pairs) => el("dl", { class: "kv" }, pairs.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v instanceof Node ? v : String(v ?? "–"))]));

  function topologyTable(insp) {
    const t = insp.topology || {}; const uv = insp.uv || {};
    const si = t.self_intersections;
    return table(["Check", "Value"], [
      ["Triangles", insp.triangles],
      ["Topology", { t: t.classification, cls: t.classification === "CLOSED_MANIFOLD" ? "pass" : "warn" }],
      ["Winding", t.consistent_winding ? { t: "consistent", cls: "pass" } : { t: "inconsistent", cls: "fail" }],
      ["Self-intersections", si ? { t: si, cls: si === "none" ? "pass" : si === "found" ? "fail" : "warn" } : "not checked"],
      ["Components", t.components], ["Boundary edges", t.boundary_edges], ["Non-manifold edges", t.nonmanifold_edges],
      ["Duplicate / degenerate faces", `${t.duplicate_faces ?? "–"} / ${t.degenerate_faces ?? "–"}`],
      ["UV seam edges", t.seam_edges],
      ["UV coverage", uv.has_uv ? `${(uv.atlas_coverage * 100).toFixed(1)}%` : "no UVs"],
      ["UV overlap", uv.has_uv ? `${(uv.overlap_fraction_of_covered * 100).toFixed(1)}%` : "–"],
      ["Size (m)", (insp.size_m || []).join(" × ")],
    ]);
  }

  function report(box, rev) {
    box.replaceChildren();
    const rep = rev.report || {};
    const meta = rev.meta || {};
    box.append(kv([["Revision", rev.id], ["Kind", rev.source_kind], ["Parents", (rev.parent_ids || []).map(shortId).join(", ") || "none"],
      ["AI generated", meta.ai_generated === true ? "yes (disclosed)" : meta.ai_generated === false ? "no" : "–"],
      ["Rights", meta.rights || (meta.source && meta.source.rights) || "–"]]));
    if (rev.source_kind === "concept") {
      box.append(el("h3", {}, "Concepts"), el("p", { class: "muted" }, `Adapter ${rep.adapter}. ${rep.ai_generated ? "AI generated." : "Procedural reference renders, not AI."}`),
        img(`/v1/revisions/${rev.id}/image/concept_sheet`, "Concept sheet"));
      if (rep.prompt) box.append(el("p", { class: "small muted" }, `Prompt: ${typeof rep.prompt === "string" ? rep.prompt : rep.prompt.positive}`));
      return;
    }
    if (rev.source_kind === "conditioning") {
      box.append(el("h3", {}, "Conditioning image"), img(`/v1/revisions/${rev.id}/image/image`, "Conditioning image"),
        kv([["Brief", rep.brief], ["Size", rep.size || (rep.output && rep.output.size)], ["Crop", (rep.crop_px || []).join(", ")], ["Note", rep.note]]));
      return;
    }
    if (rep.lod_report) {
      const L = rep.lod_report.levels;
      box.append(el("h3", {}, "Levels of detail"), table(["Level", "Tris / budget", "p95", "IoU", ""], Object.entries(L).map(([k, v]) => [k,
        v.selected ? `${v.selected.triangles} / ${v.budget}` : `– / ${v.budget}`, v.selected ? fmt(v.selected.p95, 4) : "–",
        v.selected ? fmt(v.selected.silhouette_min) : "–", { t: v.status, cls: v.status === "pass" ? "pass" : "fail" }])));
      const b = rep.lod_report.baseline;
      if (b) box.append(el("p", { class: "muted small" }, `Naive clustering baseline: ${b.feasible ? "also passes" : "rejected (" + (b.reasons || []).join("; ") + ")"}.`));
      if (rev.artifacts.preview_lods) box.append(img(`/v1/revisions/${rev.id}/image/preview_lods`, "LOD comparison sheet"));
      box.append(el("h3", {}, "Source (LOD0)"), topologyTable(rep.inspect_lod0 || {}));
    } else if (rep.topology) {
      box.append(el("h3", {}, "Inspection"), topologyTable(rep));
    } else {
      box.append(el("pre", { class: "json" }, JSON.stringify(rep, null, 2).slice(0, 4000)));
    }
    if (rev.reviews && rev.reviews.length) {
      const last = rev.reviews[rev.reviews.length - 1];
      box.append(el("h3", {}, "Review"), el("p", {}, pill(last.decision + (last.override ? " (override)" : ""), last.decision === "approve" ? "pass" : "fail"), " ", last.note || ""));
    }
  }

  async function checks(box, rev) {
    box.replaceChildren();
    if (rev.source_kind !== "lod") { box.append(el("p", { class: "muted" }, "Quality checks run when you build LODs. Pick an optimized revision.")); return null; }
    const c = await api("GET", `/v1/revisions/${rev.id}/checks`);
    const s = c.summary;
    box.append(el("div", { class: "verdict " + (c.qualified ? "ok" : "bad") }, c.qualified ? "Qualified for export" : "Not qualified",
      el("small", {}, `${s.pass || 0} pass · ${s.fail || 0} fail · ${s.unknown || 0} unknown`)));
    if (!c.qualified) box.append(el("p", { class: "small" }, `Hard blockers: ${c.hard_blockers.join(", ")}. Approving needs an override with a written reason.`));
    const group = (sev, title) => {
      const rows = c.checks.filter((x) => x.severity === sev);
      box.append(el("h3", {}, title), table(["Check", "Result"], rows.map((x) => [el("span", { title: x.id }, x.title), { t: `${x.status}${x.detail ? " · " + x.detail : ""}`, cls: statusCls(x.status) }])));
    };
    group("hard", "Hard (block export)"); group("advisory", "Advisory");
    box.append(el("p", { class: "muted small" }, `Registry ${c.registry_version}, hash ${c.registry_hash.slice(0, 12)}. Unknown means the tool was not available here (for example, Blender or Godot is not installed); it never counts as a pass.`));
    return c;
  }

  async function materialsPane(box, rev, role, onEdit) {
    box.replaceChildren();
    if (!["mesh", "lod0"].some((r) => rev.artifacts[r])) { box.append(el("p", { class: "muted" }, "This revision has no mesh.")); return; }
    const mats = await api("GET", `/v1/revisions/${rev.id}/materials?role=${role}`);
    mats.forEach((m) => {
      const ch = m.channels;
      box.append(el("h3", {}, m.name || `material ${m.index}`, " ", pill(m.origin, "muted")),
        table(["Channel", "Source", "Factor / range"], [
          ["Base colour", `${ch.base_color.source} (${ch.base_color.color_space})`, (ch.base_color.factor || []).map((x) => x.toFixed(2)).join(", ")],
          ["Roughness", ch.roughness.source, `${fmt(ch.roughness.factor, 2)}${ch.roughness.range ? " · " + ch.roughness.range.join("–") : ""}`],
          ["Metallic", ch.metallic.source, `${fmt(ch.metallic.factor, 2)}${ch.metallic.range ? " · " + ch.metallic.range.join("–") : ""}`],
          ["Normal", ch.normal.source, ch.normal.note || ""],
        ]));
      if (rev.source_kind === "lod" || !m.opaque) return;
      const f = el("form", { class: "matedit" },
        el("label", {}, "Tint", el("input", { type: "color", name: "tint", value: toHex(ch.base_color.factor) })),
        el("label", {}, "Roughness", el("input", { type: "range", name: "roughness", min: 0, max: 1, step: 0.05, value: ch.roughness.factor })),
        el("label", {}, "Metallic", el("input", { type: "range", name: "metallic", min: 0, max: 1, step: 0.05, value: ch.metallic.factor })),
        el("button", {}, "Save as new revision"));
      f.addEventListener("submit", (e) => { e.preventDefault(); const d = new FormData(f);
        onEdit({ [m.name]: { base_color_factor: [...fromHex(d.get("tint")), 1], roughness_factor: Number(d.get("roughness")), metallic_factor: Number(d.get("metallic")) } }); });
      box.append(f);
    });
    box.append(el("p", { class: "muted small" }, "Edits change material factors only, create a new revision and keep an audit of what changed. Textures are never edited in place."));
  }
  const toHex = (c) => "#" + (c || [0.8, 0.8, 0.8]).slice(0, 3).map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, "0")).join("");
  const fromHex = (h) => [1, 3, 5].map((i) => Math.round((parseInt(h.slice(i, i + 2), 16) / 255) * 1000) / 1000);

  function views(box, rev, role) {
    box.replaceChildren();
    if (!rev.artifacts[role]) { box.append(el("p", { class: "muted" }, "Pick a revision with a mesh to see renders.")); return; }
    const base = `/v1/revisions/${rev.id}`;
    box.append(el("h3", {}, "Turntable"), img(`${base}/turntable?role=${role}&frames=8&size=128`, "Turntable sheet"));
    box.append(el("h3", {}, "Render modes"), el("div", { class: "grid2" },
      ["shaded", "normals", "uv", "roughness"].map((m) => el("figure", {}, img(`${base}/render?role=${role}&mode=${m}&size=192`, `${m} render`), el("figcaption", {}, m)))));
    box.append(el("h3", {}, "UV layout"), img(`${base}/uv-layout?role=${role}&size=384`, "UV layout"));
    if (rev.source_kind === "lod") {
      box.append(el("h3", {}, "LOD silhouettes"), img(`/v1/compare?refs=${rev.id}:lod0,${rev.id}:lod1,${rev.id}:lod2&mode=mask&size=160`, "LOD silhouette comparison"));
    }
    box.append(el("p", { class: "muted small" }, "Renders come from the same CPU rasterizer the quality checks use, so what you see here is what was measured."));
  }

  async function history(box, assetId, activeRev, onSelect, onRestore) {
    box.replaceChildren();
    if (!assetId) { box.append(el("p", { class: "muted" }, "Pick an asset.")); return; }
    const g = await api("GET", `/v1/assets/${assetId}/graph`);
    const parents = {}; g.edges.forEach((e) => (parents[e.to] = (parents[e.to] || []).concat(e.from)));
    const depth = {}; g.nodes.forEach((n) => (depth[n.id] = Math.max(0, ...(parents[n.id] || []).map((p) => (depth[p] ?? 0) + 1))));
    const ol = el("ol", { class: "graph" });
    g.nodes.forEach((n) => {
      const li = el("li", { class: n.id === activeRev ? "sel" : "" },
        el("button", { class: "linklike", onclick: () => onSelect(n.id) }, `${n.source_kind}`),
        el("small", {}, `${shortId(n.id)}${n.triangles ? " · " + n.triangles + " tris" : ""}`),
        n.active ? pill("active", "pass") : el("button", { class: "ghost small", onclick: () => onRestore(n.id, g.asset.version) }, "Make active"),
        n.approved ? pill("approved", "pass") : null);
      li.style.setProperty("--d", depth[n.id]);
      ol.append(li);
    });
    box.append(el("h3", {}, "Revision graph"), ol);
    const h = g.pointer_history.slice(-12).reverse();
    box.append(el("h3", {}, "Active pointer history"), table(["When", "To", "Why"], h.map((p) => [new Date(p.at * 1000).toLocaleTimeString(), shortId(p.to_revision), p.reason])));
    const ex = await api("GET", `/v1/exports`);
    const mine = ex.filter((x) => g.nodes.some((n) => n.id === x.revision_id));
    if (mine.length) box.append(el("h3", {}, "Exports"), table(["Export", "Revision", ""], mine.map((x) => [shortId(x.id), shortId(x.revision_id),
      el("a", { href: `/v1/exports/${x.id}/bundle`, download: `${x.id}.zip` }, "download")])));
  }

  async function system(box) {
    box.replaceChildren();
    const [models, doctor, styleList] = await Promise.all([api("GET", "/v1/models"), api("GET", "/v1/ops/doctor"), api("GET", "/v1/styles")]);
    box.append(el("h3", {}, "Model profiles"), table(["Model", "Stage", "Status"], models.map((m) => [
      el("span", { title: m.model }, m.id), m.stage, m.ready ? { t: "ready", cls: "pass" } : el("details", {}, el("summary", { class: "fail" }, `blocked (${m.blockers.length})`),
        el("ul", { class: "small" }, m.blockers.map((b) => el("li", {}, b.message || b.code || String(b)))))])));
    box.append(el("p", { class: "muted small" }, "Admission refuses a job before it is queued if the model's weights, licence review, GPU or worker are not ready."));
    box.append(el("h3", {}, "Styles"), table(["Style", "Version", "Description"], styleList.map((s) => [s.name, s.version, s.description || ""])));
    const sf = el("form", { class: "inline" }, el("input", { name: "name", placeholder: "new-style-name", required: true, maxlength: 40, pattern: "[a-z0-9][a-z0-9\\-]{0,39}", title: "lower-case letters, digits and dashes" }),
      el("input", { type: "color", name: "tint", value: "#d8cfc0" }), el("button", {}, "Save style"));
    sf.addEventListener("submit", async (e) => { e.preventDefault(); const d = new FormData(sf);
      try { await api("POST", "/v1/styles", { name: d.get("name"), body: { tint: fromHex(d.get("tint")), roughness_bias: 0.05, description: "Saved from the studio." } });
        await App.loadStyles(); system(box); } catch (err) { App.say(err.message, "fail"); } });
    box.append(sf);
    box.append(el("h3", {}, "Doctor"), el("pre", { class: "json" }, JSON.stringify(doctor, null, 2).slice(0, 3000)));
    const fsck = el("button", {}, "Run integrity check (fsck)"); const out = el("pre", { class: "json", hidden: true });
    fsck.addEventListener("click", async () => { out.hidden = false; out.textContent = "checking…"; const r = await api("GET", "/v1/ops/fsck"); out.textContent = JSON.stringify(r, null, 2); });
    const gc = el("button", {}, "Garbage collection (dry run)");
    gc.addEventListener("click", async () => { out.hidden = false; out.textContent = "checking…"; const r = await api("GET", "/v1/ops/gc"); out.textContent = JSON.stringify(r, null, 2); });
    box.append(el("h3", {}, "Operations"), el("div", { class: "row" }, fsck, gc), out);
  }

  return { report, checks, materials: materialsPane, views, history, system };
})();
