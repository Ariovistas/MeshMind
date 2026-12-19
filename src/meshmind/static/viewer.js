// MeshMind studio: dependency-free WebGL viewer with shaded, normals, UV checker and matcap-free unlit modes.
"use strict";
const Viewer = (() => {
  const canvas = $("#view");
  const gl = canvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: true });
  const ext = gl && gl.getExtension("OES_element_index_uint");
  const VS = `attribute vec3 p; attribute vec3 n; attribute vec2 uv; uniform mat4 mvp; varying vec3 vn; varying vec2 vuv;
void main(){ vn=n; vuv=uv; gl_Position=mvp*vec4(p,1.0); }`;
  const FS = `precision mediump float; varying vec3 vn; varying vec2 vuv; uniform sampler2D tex; uniform float useTex;
uniform vec4 base; uniform float mode; uniform vec3 lineCol;
void main(){
  vec3 n = normalize(vn);
  if (mode > 3.5) { gl_FragColor = vec4(lineCol, 1.0); return; }
  if (mode > 2.5) { vec2 c = floor(vuv * 8.0); float k = mod(c.x + c.y, 2.0); gl_FragColor = vec4(mix(vec3(0.25,0.27,0.32), vec3(0.85,0.87,0.9), k), 1.0); return; }
  if (mode > 1.5) { gl_FragColor = vec4(n * 0.5 + 0.5, 1.0); return; }
  vec3 c = mix(base.rgb, texture2D(tex, vuv).rgb * base.rgb, useTex);
  if (mode > 0.5) { gl_FragColor = vec4(c, 1.0); return; }
  float key = max(dot(n, normalize(vec3(0.45, 0.8, 0.4))), 0.0);
  float fill = max(dot(n, normalize(vec3(-0.6, 0.2, -0.5))), 0.0);
  float l = 0.28 + 0.62 * key + 0.18 * fill + 0.08 * (n.y * 0.5 + 0.5);
  gl_FragColor = vec4(c * l, 1.0); }`;
  const MODES = { shaded: 0, albedo: 1, normals: 2, uv: 3 };
  const st = { yaw: 0.7, pitch: 0.35, dist: 2.4, mesh: null, mode: "shaded", wire: false, tex: true, grid: true, info: null };
  let prog = null, gridBuf = null;

  function sh(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  if (gl) {
    prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
  }
  function b64(s, T) { const bin = atob(s); const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i); return new T(u8.buffer); }
  function buf(target, data) { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; }
  function free() {
    if (!st.mesh) return; const M = st.mesh;
    [M.p, M.n, M.uv, M.i, M.l].forEach((b) => gl.deleteBuffer(b)); if (M.texture) gl.deleteTexture(M.texture); st.mesh = null;
  }

  async function load(rid, role) {
    if (!gl) return null;
    const m = await api("GET", `/v1/revisions/${rid}/preview/${role}`);
    free();
    const pos = b64(m.positions, Float32Array), nrm = b64(m.normals, Float32Array), idx = b64(m.indices, Uint32Array);
    const uv = m.uvs ? b64(m.uvs, Float32Array) : new Float32Array((pos.length / 3) * 2);
    const lines = new Uint32Array(idx.length * 2);
    for (let i = 0; i < idx.length; i += 3) { const a = idx[i], b = idx[i + 1], c = idx[i + 2]; lines.set([a, b, b, c, c, a], i * 2); }
    const [lo, hi] = m.bounds; const center = lo.map((v, i) => (v + hi[i]) / 2);
    const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
    let texture = null;
    if (m.texture) {
      const img = await createImageBitmap(await (await fetch(m.texture)).blob());
      texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    st.mesh = { p: buf(gl.ARRAY_BUFFER, pos), n: buf(gl.ARRAY_BUFFER, nrm), uv: buf(gl.ARRAY_BUFFER, uv),
      i: buf(gl.ELEMENT_ARRAY_BUFFER, idx), l: buf(gl.ELEMENT_ARRAY_BUFFER, lines), count: idx.length, lcount: lines.length,
      center, diag, floor: lo[1], texture, base: m.base_color, hasUv: !!m.uvs };
    gridBuf = makeGrid(center, diag, lo[1]);
    draw();
    return m;
  }
  function makeGrid(c, d, y) {
    const pts = []; const s = d * 1.2, n = 10;
    for (let i = -n; i <= n; i++) { const t = (i / n) * s; pts.push(c[0] + t, y, c[2] - s, c[0] + t, y, c[2] + s, c[0] - s, y, c[2] + t, c[0] + s, y, c[2] + t); }
    return { b: buf(gl.ARRAY_BUFFER, new Float32Array(pts)), count: pts.length / 3 };
  }

  const mul = (a, b) => { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; };
  const persp = (f, asp, n, fa) => { const t = 1 / Math.tan(f / 2); return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]); };
  const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
  const look = (e, c) => { const z = norm(sub(e, c)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]); };
  function attr(name, b, size) { const loc = gl.getAttribLocation(prog, name); if (loc < 0) return; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); }
  function off(name) { const loc = gl.getAttribLocation(prog, name); if (loc >= 0) gl.disableVertexAttribArray(loc); }
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2); const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (w && h && (canvas.width !== w || canvas.height !== h)) { canvas.width = w; canvas.height = h; }
  }
  function draw() {
    if (!gl) return; resize();
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0.08, 0.085, 0.1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!st.mesh) return; const M = st.mesh; gl.enable(gl.DEPTH_TEST); gl.useProgram(prog);
    const r = st.dist * M.diag;
    const eye = [M.center[0] + r * Math.cos(st.pitch) * Math.sin(st.yaw), M.center[1] + r * Math.sin(st.pitch), M.center[2] + r * Math.cos(st.pitch) * Math.cos(st.yaw)];
    const mvp = mul(persp(0.75, canvas.width / canvas.height, M.diag * 0.01, M.diag * 30), look(eye, M.center));
    const U = (n) => gl.getUniformLocation(prog, n);
    gl.uniformMatrix4fv(U("mvp"), false, mvp); gl.uniform4fv(U("base"), M.base);
    gl.uniform1f(U("useTex"), M.texture && st.tex ? 1 : 0);
    if (M.texture) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, M.texture); gl.uniform1i(U("tex"), 0); }
    if (st.grid && gridBuf) {
      gl.uniform1f(U("mode"), 4); gl.uniform3fv(U("lineCol"), [0.2, 0.21, 0.24]); off("n"); off("uv"); attr("p", gridBuf.b, 3);
      gl.drawArrays(gl.LINES, 0, gridBuf.count);
    }
    attr("p", M.p, 3); attr("n", M.n, 3); attr("uv", M.uv, 2);
    gl.uniform1f(U("mode"), MODES[st.mode] ?? 0);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    const T = ext ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, M.i); gl.drawElements(gl.TRIANGLES, M.count, T, 0);
    if (st.wire) { gl.uniform1f(U("mode"), 4); gl.uniform3fv(U("lineCol"), [0.42, 0.77, 0.63]); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, M.l); gl.drawElements(gl.LINES, M.lcount, T, 0); }
  }
  let drag = null;
  if (gl) {
    canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointerup", () => (drag = null));
    canvas.addEventListener("pointermove", (e) => { if (!drag) return; st.yaw -= (e.clientX - drag[0]) * 0.01;
      st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY]; draw(); });
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); st.dist = Math.max(0.6, Math.min(8, st.dist * (e.deltaY > 0 ? 1.1 : 0.9))); draw(); }, { passive: false });
    canvas.addEventListener("keydown", (e) => {
      const k = { ArrowLeft: () => (st.yaw += 0.15), ArrowRight: () => (st.yaw -= 0.15), ArrowUp: () => (st.pitch = Math.min(1.45, st.pitch + 0.1)),
        ArrowDown: () => (st.pitch = Math.max(-1.45, st.pitch - 0.1)), "+": () => (st.dist *= 0.9), "-": () => (st.dist *= 1.1), "0": reset }[e.key];
      if (k) { e.preventDefault(); k(); draw(); }
    });
    window.addEventListener("resize", draw);
  }
  function reset() { st.yaw = 0.7; st.pitch = 0.35; st.dist = 2.4; draw(); }
  function set(opts) { Object.assign(st, opts); draw(); }
  function clear() { free(); draw(); }
  return { ok: !!gl, load, draw, set, reset, clear, state: st };
})();
