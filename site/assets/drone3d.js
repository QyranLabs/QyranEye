/* QyranEye · 3D drone: tiny WebGL renderer for one glTF (GLB) model + scroll choreography.
   Model: "ANAFI Parrot" by Wilbruh (sketchfab.com/mirz1911), CC BY-NC-ND 4.0, used unmodified. */
(() => {
'use strict';
const cv = document.getElementById('drone3d'), lab = document.getElementById('d3lab');
if (!cv || !lab) return;
const svg = lab.querySelector('svg');
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const ctxOpt = { antialias: true, alpha: true, premultipliedAlpha: true };
let gl = cv.getContext('webgl2', ctxOpt);
if (!gl) { gl = cv.getContext('webgl', ctxOpt); if (!gl || !gl.getExtension('OES_element_index_uint')) return; }

/* ---------- math (column-major 4x4) ---------- */
const id = () => { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; };
const mul = (a, b) => { const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o; };
const T = (x, y, z) => { const m = id(); m[12] = x; m[13] = y; m[14] = z; return m; };
const S = s => { const m = id(); m[0] = m[5] = m[10] = s; return m; };
const RX = a => { const m = id(), c = Math.cos(a), s = Math.sin(a); m[5] = c; m[6] = s; m[9] = -s; m[10] = c; return m; };
const RY = a => { const m = id(), c = Math.cos(a), s = Math.sin(a); m[0] = c; m[2] = -s; m[8] = s; m[10] = c; return m; };
const RZ = a => { const m = id(), c = Math.cos(a), s = Math.sin(a); m[0] = c; m[1] = s; m[4] = -s; m[5] = c; return m; };
const persp = (fov, asp, n, f) => { const t = 1 / Math.tan(fov / 2), m = new Float32Array(16);
  m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f); return m; };
const pt = (m, p) => { const [x, y, z] = p, w = m[3] * x + m[7] * y + m[11] * z + m[15];
  return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / w, (m[1] * x + m[5] * y + m[9] * z + m[13]) / w, (m[2] * x + m[6] * y + m[10] * z + m[14]) / w]; };
const dir = (m, d) => [m[0] * d[0] + m[4] * d[1] + m[8] * d[2], m[1] * d[0] + m[5] * d[1] + m[9] * d[2], m[2] * d[0] + m[6] * d[1] + m[10] * d[2]];
function inv(a) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11,
    b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30,
    b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06; if (!det) return id(); det = 1 / det;
  return new Float32Array([
    (a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det, (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
    (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det, (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
    (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det, (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
    (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det, (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det]);
}
function trs(t = [0, 0, 0], q = [0, 0, 0, 1], s = [1, 1, 1]) {
  const [x, y, z, w] = q, m = id();
  m[0] = (1 - 2 * (y * y + z * z)) * s[0]; m[1] = 2 * (x * y + w * z) * s[0]; m[2] = 2 * (x * z - w * y) * s[0];
  m[4] = 2 * (x * y - w * z) * s[1]; m[5] = (1 - 2 * (x * x + z * z)) * s[1]; m[6] = 2 * (y * z + w * x) * s[1];
  m[8] = 2 * (x * z + w * y) * s[2]; m[9] = 2 * (y * z - w * x) * s[2]; m[10] = (1 - 2 * (x * x + y * y)) * s[2];
  m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; return m;
}
const norm = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };

/* ---------- shaders ---------- */
const VS = `
attribute vec3 aP;attribute vec3 aN;attribute vec4 aT;attribute vec2 aUV;
uniform mat4 uM,uVP;uniform mat3 uNM;
varying vec3 vN,vW;varying vec4 vT;varying vec2 vUV;
void main(){vec4 w=uM*vec4(aP,1.);vW=w.xyz;vN=uNM*aN;vT=vec4(uNM*aT.xyz,aT.w);vUV=aUV;gl_Position=uVP*w;}`;
const FS = `
precision highp float;
uniform sampler2D uBase,uMR,uNorm;uniform vec4 uBaseF;uniform float uMet,uRough,uSpec,uHasTex,uHasNM,uGlow;uniform vec3 uEye;
varying vec3 vN,vW;varying vec4 vT;varying vec2 vUV;
vec3 aces(vec3 x){return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
vec3 light(vec3 N,vec3 V,vec3 L,vec3 lc,vec3 diff,vec3 F0,float r){
  vec3 H=normalize(L+V);float NL=max(dot(N,L),0.),NH=max(dot(N,H),0.),NV=max(dot(N,V),.001);
  float a=r*r,a2=a*a,d=NH*NH*(a2-1.)+1.,D=a2/(3.14159*d*d),k=(r+1.)*(r+1.)/8.;
  float G=(NL/(NL*(1.-k)+k))*(NV/(NV*(1.-k)+k));vec3 F=F0+(1.-F0)*pow(1.-max(dot(H,V),0.),5.);
  return (diff*(1.-F)/3.14159+D*G*F/(4.*NL*NV+.001))*lc*NL;}
void main(){
  vec4 bc=uBaseF;float r=uRough,met=uMet;
  if(uHasTex>.5){vec4 t=texture2D(uBase,vUV);bc*=vec4(pow(t.rgb,vec3(2.2)),t.a);vec4 mr=texture2D(uMR,vUV);r*=mr.g;met*=mr.b;}
  r=clamp(r,.05,1.);
  vec3 N=normalize(vN);if(!gl_FrontFacing)N=-N;
  if(uHasNM>.5){vec3 t=vT.xyz-N*dot(N,vT.xyz);if(dot(t,t)>1e-8){vec3 Tn=normalize(t);vec3 B=cross(N,Tn)*(vT.w<0.?-1.:1.);vec3 tn=texture2D(uNorm,vUV).xyz*2.-1.;N=normalize(mat3(Tn,B,N)*tn);}}
  vec3 V=normalize(uEye-vW);float NV=max(dot(N,V),.001);
  vec3 F0=mix(vec3(.08*uSpec),bc.rgb,met),diff=bc.rgb*(1.-met);
  vec3 c=light(N,V,normalize(vec3(3.,6.,7.)),vec3(2.4),diff,F0,r)+light(N,V,normalize(vec3(-5.,3.,-4.)),vec3(1.2,1.5,.4),diff,F0,r)+light(N,V,normalize(vec3(-3.,-1.,4.)),vec3(.5),diff,F0,r);
  vec3 R=reflect(-V,N),sky=vec3(.62,.64,.58),gnd=vec3(.05,.06,.045);
  vec3 envS=mix(gnd,sky,smoothstep(-.2,.45,R.y))+vec3(1.6)*smoothstep(.82,.98,dot(R,normalize(vec3(.35,.8,.5))))*(1.-r)+vec3(.55,.75,.1)*smoothstep(.85,.99,dot(R,normalize(vec3(-.7,.3,-.6))))*(1.-r);
  vec3 envD=mix(gnd*1.5,sky*.75,N.y*.5+.5),envR=mix(envS,envD*1.1,r*r);
  vec3 Fe=F0+(max(vec3(1.-r),F0)-F0)*pow(1.-NV,5.);
  c+=diff*envD*.85+envR*Fe;
  c+=vec3(.83,1.,.25)*uGlow*(.25+.75*pow(1.-NV,2.));
  c=pow(aces(c*1.05),vec3(1./2.2));
  gl_FragColor=vec4(c*bc.a,bc.a);}`;
function prog() {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
  const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
  ['aP', 'aN', 'aT', 'aUV'].forEach((n, i) => gl.bindAttribLocation(p, i, n)); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}; ['uM', 'uVP', 'uNM', 'uBase', 'uMR', 'uNorm', 'uBaseF', 'uMet', 'uRough', 'uSpec', 'uHasTex', 'uHasNM', 'uGlow', 'uEye'].forEach(n => u[n] = gl.getUniformLocation(p, n));
  return { p, u };
}
let P; try { P = prog(); } catch (e) { return; }

/* ---------- GLB ---------- */
async function loadGLB(url) {
  const base = url.slice(0, url.lastIndexOf('/') + 1);
  const j = await (await fetch(url)).json();
  const bu = j.buffers[0].uri, b64 = bu.slice(bu.indexOf(',') + 1), raw = atob(b64), bin = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bin[i] = raw.charCodeAt(i);
  const idxViews = new Set(); j.meshes.forEach(m => m.primitives.forEach(p => { if (p.indices != null) idxViews.add(j.accessors[p.indices].bufferView); }));
  const glb = {};
  const viewBuf = i => { if (glb[i]) return glb[i]; const v = j.bufferViews[i], tgt = idxViews.has(i) ? gl.ELEMENT_ARRAY_BUFFER : gl.ARRAY_BUFFER;
    const b = gl.createBuffer(); gl.bindBuffer(tgt, b); gl.bufferData(tgt, bin.subarray(v.byteOffset || 0, (v.byteOffset || 0) + v.byteLength), gl.STATIC_DRAW); return glb[i] = b; };
  const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
  const attr = a => { const ac = j.accessors[a]; return { buf: viewBuf(ac.bufferView), size: SIZE[ac.type], stride: j.bufferViews[ac.bufferView].byteStride || 0, off: ac.byteOffset || 0, min: ac.min, max: ac.max }; };
  const texCache = {};
  const tex = (ti, srgb) => { if (ti == null) return null; if (texCache[ti]) return texCache[ti];
    const im = j.images[j.textures[ti].source];
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 255, 255]));
    const img = new Image(); const u = base + im.uri;
    texCache[ti] = { t, p: new Promise(res => { img.onload = () => { gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const an = gl.getExtension('EXT_texture_filter_anisotropic'); if (an) gl.texParameterf(gl.TEXTURE_2D, an.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(an.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      res(); }; img.onerror = () => res(); img.src = u; }) };
    return texCache[ti]; };
  const mats = j.materials.map(m => { const pb = m.pbrMetallicRoughness || {}; return {
    name: m.name, base: tex(pb.baseColorTexture && pb.baseColorTexture.index), mr: tex(pb.metallicRoughnessTexture && pb.metallicRoughnessTexture.index), nm: tex(m.normalTexture && m.normalTexture.index),
    bf: pb.baseColorFactor || [1, 1, 1, 1], met: pb.metallicFactor == null ? 1 : pb.metallicFactor, rough: pb.roughnessFactor == null ? 1 : pb.roughnessFactor,
    spec: (m.extensions && m.extensions.KHR_materials_specular && m.extensions.KHR_materials_specular.specularFactor) || .5, blend: m.alphaMode === 'BLEND' }; });
  const meshes = j.meshes.map(m => m.primitives.map(p => { const a = p.attributes, ia = j.accessors[p.indices];
    return { P: attr(a.POSITION), N: a.NORMAL != null ? attr(a.NORMAL) : null, T: a.TANGENT != null ? attr(a.TANGENT) : null, UV: a.TEXCOORD_0 != null ? attr(a.TEXCOORD_0) : null,
      ib: viewBuf(ia.bufferView), count: ia.count, ioff: ia.byteOffset || 0, itype: ia.componentType, mat: mats[p.material] }; }));
  const nodes = j.nodes.map(n => ({ name: n.name || '', base: n.matrix ? new Float32Array(n.matrix) : trs(n.translation, n.rotation, n.scale), kids: n.children || [], mesh: n.mesh, off: [0, 0, 0], spin: 0, hidden: false, glow: 0, world: id(), parent: null }));
  nodes.forEach(n => n.kids.forEach(k => nodes[k].parent = n));
  await Promise.all(Object.values(texCache).map(t => t.p));
  return { nodes, roots: j.scenes[j.scene || 0].nodes.map(i => nodes[i]), meshes, nodeList: j.nodes };
}

/* ---------- scene ---------- */
let W = 0, H = 0, DPR = 1, VP = id(), model = null, ready = false, view = 'oblique';
const FOV = 26 * Math.PI / 180, EYE = [0, 0, 10];
const upp = () => 2 * 10 * Math.tan(FOV / 2) / H;
function size() { W = innerWidth; H = innerHeight; DPR = Math.min(devicePixelRatio || 1, 1.75);
  cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR); VP = mul(persp(FOV, W / H, .1, 100), T(0, 0, -10)); }
size(); addEventListener('resize', size);
document.querySelectorAll('#views button').forEach(b => b.addEventListener('click', () => view = b.dataset.v));

function updateWorld(n, pm) {
  let l = n.base;
  if (n.off[0] || n.off[1] || n.off[2]) l = mul(T(n.off[0], n.off[1], n.off[2]), l);
  if (n.spin) l = mul(l, RZ(n.spin));
  n.world = mul(pm, l); n.kids.forEach(k => updateWorld(model.nodes[k], n.world));
}
const subtree = n => [n, ...n.kids.flatMap(k => subtree(model.nodes[k]))];
function boxOf(list) { const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  list.forEach(n => { if (n.mesh == null || n.hidden) return; model.meshes[n.mesh].forEach(pr => { const a = pr.P.min, b = pr.P.max;
    for (let i = 0; i < 8; i++) { const p = pt(n.world, [i & 1 ? b[0] : a[0], i & 2 ? b[1] : a[1], i & 4 ? b[2] : a[2]]); for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], p[k]); mx[k] = Math.max(mx[k], p[k]); } } }); });
  return { mn, mx, c: [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2], s: [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]] }; }

let NORM = id(); const parts = [], props = [], labels = [];
loadGLB('assets/3d/anafi_parrot.gltf.json').then(m => {
  model = m;
  model.nodes.forEach(n => { if (/^lens_flare/.test(n.name)) n.hidden = true; });
  model.roots.forEach(r => updateWorld(r, id()));
  const bb = boxOf(model.nodes), span = Math.max(...bb.s);
  NORM = mul(S(1 / span), T(-bb.c[0], -bb.c[1], -bb.c[2]));
  model.roots.forEach(r => updateWorld(r, NORM));
  const get = name => model.nodes.find(n => n.name === name);
  const ctr = n => boxOf(subtree(n)).c;
  const hz = v => norm([v[0], 0, v[2]]);
  const setE = (n, Wv) => { const pi = inv(n.parent.world); n.e = dir(pi, Wv); parts.push(n); };
  const wings = ['RF_wing', 'RF_wing.001', 'RR_wing', 'RR_wing.001'].map(get).filter(Boolean);
  const body = get('body'), gim = get('arm'), camN = get('cam');
  ['prop', 'prop.001', 'prop.002', 'prop.003'].map(get).filter(Boolean).forEach(p => props.push(p));
  wings.forEach(w => { const d = hz(ctr(w)); setE(w, [d[0] * .27, .04, d[2] * .27]); });
  props.forEach(p => setE(p, [0, .13, 0]));
  if (gim) { const d = hz(ctr(gim)); setE(gim, [d[0] * .12, -.3, d[2] * .12]); }
  if (camN) { const d = hz(ctr(camN)); setE(camN, [d[0] * .3, -.12, d[2] * .3]); }
  if (body) setE(body, [0, .1, 0]);
  const mk = (n, txt, k) => { if (!n) return; const c = ctr(n), loc = pt(inv(n.world), c);
    const el = document.createElement('div'); el.className = 'd3l'; el.textContent = txt; lab.appendChild(el);
    const ln = document.createElementNS('http://www.w3.org/2000/svg', 'line'), dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    dot.setAttribute('r', 3.5); svg.appendChild(ln); svg.appendChild(dot); labels.push({ n, loc, el, ln, dot, k }); };
  const EN = document.documentElement.lang === 'en';
  mk(camN, EN ? '4K camera' : 'Камера 4K', 'cam'); mk(gim, EN ? 'Gimbal · 30–60°' : 'Подвес · 30–60°', 'gimbal'); mk(props[0], EN ? 'Props ×4' : 'Винты ×4', 'props'); mk(body, EN ? 'Body · only films' : 'Корпус · только снимает', 'body');
  ready = true; document.body.classList.add('has3d'); cv.classList.add('on');
}).catch(() => {});

function draw(root) {
  gl.viewport(0, 0, cv.width, cv.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.useProgram(P.p); const u = P.u;
  gl.uniformMatrix4fv(u.uVP, false, VP); gl.uniform3fv(u.uEye, EYE); gl.uniform1i(u.uBase, 0); gl.uniform1i(u.uMR, 1); gl.uniform1i(u.uNorm, 2);
  model.roots.forEach(r => updateWorld(r, root));
  const list = [];
  model.nodes.forEach(n => { if (n.mesh == null || n.hidden) return; let h = n, hid = false; while (h) { if (h.hidden) hid = true; h = h.parent; } if (!hid) model.meshes[n.mesh].forEach(pr => list.push([n, pr])); });
  const bind = (loc, a, def) => { if (a) { gl.enableVertexAttribArray(loc); gl.bindBuffer(gl.ARRAY_BUFFER, a.buf); gl.vertexAttribPointer(loc, a.size, gl.FLOAT, false, a.stride, a.off); } else { gl.disableVertexAttribArray(loc); gl.vertexAttrib4f(loc, ...def); } };
  for (const pass of [false, true]) {
    if (pass) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); } else { gl.disable(gl.BLEND); gl.depthMask(true); }
    for (const [n, pr] of list) { const mt = pr.mat; if (mt.blend !== pass) continue;
      const w = n.world, nm = new Float32Array([w[0], w[1], w[2], w[4], w[5], w[6], w[8], w[9], w[10]]);
      gl.uniformMatrix4fv(u.uM, false, w); gl.uniformMatrix3fv(u.uNM, false, nm);
      gl.uniform4fv(u.uBaseF, mt.bf); gl.uniform1f(u.uMet, mt.met); gl.uniform1f(u.uRough, mt.rough); gl.uniform1f(u.uSpec, mt.spec);
      let g = 0, h = n; while (h) { g = Math.max(g, h.glow || 0); h = h.parent; } gl.uniform1f(u.uGlow, g);
      const ht = !!(mt.base && mt.mr); gl.uniform1f(u.uHasTex, ht ? 1 : 0); gl.uniform1f(u.uHasNM, mt.nm && pr.T ? 1 : 0);
      [[0, mt.base], [1, mt.mr], [2, mt.nm]].forEach(([i, t]) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t ? t.t : null); });
      bind(0, pr.P, [0, 0, 0, 1]); bind(1, pr.N, [0, 1, 0, 0]); bind(2, pr.T, [1, 0, 0, 1]); bind(3, pr.UV, [0, 0, 0, 0]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pr.ib); gl.drawElements(gl.TRIANGLES, pr.count, pr.itype, pr.ioff); }
  }
  gl.depthMask(true); gl.disable(gl.BLEND);
}

/* ---------- scroll choreography ---------- */
const $ = s => document.querySelector(s), clamp = (v, a, b) => Math.max(a, Math.min(b, v)), ss = t => t * t * (3 - 2 * t), lerp = (a, b, t) => a + (b - a) * t;
let KF = [], secs = {};
function build() {
  secs = { prob: $('#problem'), st: $('#states'), pi: $('#pipeline'), dr: $('#drone'), stage: $('#droneStage'), parts: $('#parts') };
  if (!secs.prob || !secs.stage || !secs.parts) return;
  const top = e => e.getBoundingClientRect().top + scrollY, mob = W < 901, Sz = x => mob ? x * 1.9 : x;
  KF = [
    { y: 0, x: mob ? .62 : .75, yy: mob ? .3 : .36, s: Math.min(Sz(.34) * W, 640), yaw: -.75, pit: .42 },
    { y: top(secs.prob) - H * .25, x: mob ? .8 : .1, yy: mob ? .1 : .15, s: Sz(.1) * W, yaw: .35, pit: .38 },
    { y: top(secs.st), x: mob ? .82 : .9, yy: mob ? .12 : .2, s: Sz(.11) * W, yaw: 1.3, pit: .34 },
    { y: top(secs.st) + secs.st.offsetHeight - H, x: mob ? .82 : .9, yy: mob ? .12 : .2, s: Sz(.11) * W, yaw: 1.3 + Math.PI * 2, pit: .34 },
    { y: top(secs.pi), x: mob ? .82 : .9, yy: mob ? .12 : .13, s: Sz(.11) * W, yaw: 1.3 + Math.PI * 2.4, pit: .3 },
    { y: top(secs.pi) + secs.pi.offsetHeight - H, x: mob ? .2 : .64, yy: mob ? .12 : .13, s: Sz(.1) * W, yaw: 1.3 + Math.PI * 3.1, pit: .3 },
  ];
  secs.drTop = top(secs.dr); secs.drEnd = secs.drTop + secs.dr.offsetHeight;
}
build(); addEventListener('resize', build); addEventListener('load', build); setTimeout(build, 1500); setTimeout(build, 4000);

const cur = { x: W * .75, y: H * .36, s: 300, yaw: -.75, pit: .42, e: 0 }, mouse = { x: 0, y: 0 };
addEventListener('mousemove', e => { mouse.x = e.clientX / W - .5; mouse.y = e.clientY / H - .5; }, { passive: true });
let last = performance.now(), active = -1;
function target() {
  const sy = scrollY, k = KF; let Tg;
  const sr = secs.stage.getBoundingClientRect(), stg = { x: (sr.left + sr.width / 2) / W, yy: (sr.top + sr.height * .47) / H, s: sr.width * .6 };
  const enter = secs.drTop - H * .35, endYaw = Math.PI * 4 - .6;
  if (sy <= k[0].y) Tg = { ...k[0] };
  else if (sy < k[k.length - 1].y) { let i = 0; while (i < k.length - 2 && sy >= k[i + 1].y) i++;
    const a = k[i], b = k[i + 1], t = ss(clamp((sy - a.y) / Math.max(1, b.y - a.y), 0, 1));
    Tg = { x: lerp(a.x, b.x, t), yy: lerp(a.yy, b.yy, t), s: lerp(a.s, b.s, t), yaw: lerp(a.yaw, b.yaw, t), pit: lerp(a.pit, b.pit, t) }; }
  else if (sy < enter) { const a = k[k.length - 1], t = ss(clamp((sy - a.y) / Math.max(1, enter - a.y), 0, 1));
    Tg = { x: lerp(a.x, stg.x, t), yy: lerp(a.yy, stg.yy, t), s: lerp(a.s, stg.s, t), yaw: lerp(a.yaw, endYaw, t), pit: lerp(a.pit, .5, t) }; }
  else Tg = { ...stg, yaw: endYaw, pit: .5 };
  let e = 0; active = -1; const pe = secs.parts.querySelectorAll('.part');
  if (W >= 901) { const r0 = pe[0].getBoundingClientRect(), r1 = pe[pe.length - 1].getBoundingClientRect();
    const p = (H * .55 - r0.top) / Math.max(1, r1.bottom - r0.top);
    e = ss(clamp((p + .08) / .22, 0, 1)); active = p < 0 ? -1 : clamp(Math.floor(p * pe.length), 0, pe.length - 1);
    pe.forEach((el, i) => el.classList.toggle('on', i === active || (active < 0 && i === 0)));
    if (p > 1) e = ss(clamp(1 - (p - 1) / .25, 0, 1));
  } else { const p = (H * .8 - sr.top) / (H * .8); e = ss(clamp(p, 0, 1)); pe.forEach(el => el.classList.add('on'));
    if (sr.bottom < H * .1) e = ss(clamp(sr.bottom / (H * .1), 0, 1)); }
  Tg.e = e; secs.stage.style.setProperty('--rp', (1 - e * .85).toFixed(3));
  const leave = secs.drEnd - H * .55;
  if (sy > leave) { const t = clamp((sy - leave) / (H * .7), 0, 1); Tg.yy = lerp(Tg.yy, -.4, ss(t)); Tg.x = lerp(Tg.x, .85, ss(t)); Tg.s = lerp(Tg.s, Tg.s * .5, t); Tg.yaw += t * 1.5; }
  if (view === 'nadir' && sy >= enter - H * .2 && sy < leave) Tg.pit = 1.25;
  return Tg;
}
const hotKey = () => { const pe = secs.parts.querySelectorAll('.part'); return active >= 0 && pe[active] ? pe[active].dataset.p : ''; };
const glowMap = { cam: 'cam', gimbal: 'arm', props: 'prop', body: 'body' };
function frame(now) {
  const dt = Math.min(.05, (now - last) / 1000); last = now;
  if (ready && KF.length) {
    const Tg = target(), f = RM ? 1 : 1 - Math.exp(-dt * 5.5), px = cur.x;
    cur.x = lerp(cur.x, Tg.x * W, f); cur.y = lerp(cur.y, Tg.yy * H, f); cur.s = lerp(cur.s, Tg.s, f); cur.yaw = lerp(cur.yaw, Tg.yaw, f); cur.pit = lerp(cur.pit, Tg.pit, f);
    cur.e = lerp(cur.e, Tg.e, RM ? 1 : 1 - Math.exp(-dt * 4));
    const gone = cur.y < -cur.s * .6; cv.style.visibility = gone ? 'hidden' : 'visible';
    if (!gone) {
      const vx = (cur.x - px) / Math.max(dt, .001) / W, tt = now / 1000, u = upp();
      const bob = RM ? 0 : Math.sin(tt * 1.6) * 6 * (1 - cur.e), roll = clamp(-vx * .9, -.5, .5) + (RM ? 0 : Math.sin(tt * 1.1) * .04);
      const root = mul(mul(mul(mul(mul(T((cur.x - W / 2) * u, -(cur.y + bob - H / 2) * u, 0), S(cur.s * u)), RX(cur.pit + mouse.y * .12)), RY(cur.yaw + mouse.x * .35)), RZ(roll)), NORM);
      parts.forEach(n => { n.off = [n.e[0] * cur.e, n.e[1] * cur.e, n.e[2] * cur.e]; });
      const sp = RM ? 0 : lerp(38, 5, cur.e) * dt; props.forEach(p => p.spin += sp);
      const hk = hotKey(), gk = glowMap[hk];
      model.nodes.forEach(n => n.glow = 0);
      if (gk && cur.e > .5) model.nodes.forEach(n => { if (gk === 'prop' ? /^prop/.test(n.name) && n.mesh == null : n.name === gk) n.glow = .35; });
      draw(root);
      const on = cur.e > .55, op = on ? clamp((cur.e - .55) / .3, 0, 1) : 0;
      labels.forEach(L => { const w = pt(L.n.world, L.loc), c = pt(VP, w), x = (c[0] + 1) / 2 * W, y = (1 - c[1]) / 2 * H;
        let dx = x - cur.x, dy = y - cur.y; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
        const lx = x + dx * cur.s * .22, ly = y + dy * cur.s * .16, w2 = L.el.offsetWidth, hh = L.el.offsetHeight;
        const ox = clamp(dx < 0 ? lx - w2 : lx, 8, W - w2 - 8), oy = clamp(ly - hh / 2, 64, H - hh - 8);
        L.el.style.transform = `translate(${ox}px,${oy}px)`; L.el.style.opacity = op; L.el.classList.toggle('hot', hk === L.k);
        L.ln.setAttribute('x1', x); L.ln.setAttribute('y1', y); L.ln.setAttribute('x2', lx); L.ln.setAttribute('y2', ly); L.ln.style.opacity = op;
        L.dot.setAttribute('cx', x); L.dot.setAttribute('cy', y); L.dot.style.opacity = op; });
    }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
})();
