/* VoiceTypo · real-time 3D dolls (yellow + pink), drawn live with three.js over the Cycles stage plate.
   Data from band5/export_rt.py (web/rt/<doll>.json + .bin): decimated body + bone weights, rigid parts,
   every yarn strand (3-ply twisted, built on the GPU from its simulated centre line), knots, physics constants.
   The motion comes from the same performer as the image version (window.__perf.P: yaw, A, bounce, trem) — so
   every move (start bow, pitch bend, 8-vowel directions, glide curve, bounce, tremble, end bow) is the same,
   but answered on the very next frame. */
import * as THREE from 'three';

const QS = new URLSearchParams(location.search);
const LOW = QS.get('q') === 'low' || (QS.get('q') !== 'high' && (innerWidth < 760 || /Android|iPhone|iPad/.test(navigator.userAgent)));
const Q = LOW ? { NU: 32, NV: 6, fuzz: 80, shells: 7, dpr: 1.5 } : { NU: 44, NV: 8, fuzz: 220, shells: 10, dpr: 2 };
const DOLLS = ['yellow', 'pink'];

/* ---------------------------------------------------------------- looks (from the Blender materials) */
const LOOK = {
  pink:   { furEff: [.84, .05, .135], yarnGain: 1.8, yarnCol: [1, .068, .0015], mott: .3, under: [.55, .0218, .0761], fur: [1, .0395, .1384], furLen: .04, furRoot: .55, furRand: [.86, 1.1], yarn: [1, .0844, .0024], fuzz: [1, .0776, .0022], sheen: .22, sheenTint: [1, .6, .3] },
  yellow: { furEff: [.84, .40, .007], yarnGain: 3.25, mott: .22, under: [.85, .44, .01],     fur: [1, .7529, .0232], furLen: .039, furRoot: .8, furRand: [.94, 1.08], yarn: [.5457, .2086, .5972], fuzz: [.5457, .2086, .5972], sheen: .06, sheenTint: [.92, .78, 1] },
};
const lin = c => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.LinearSRGBColorSpace);

/* ---------------------------------------------------------------- loading */
async function loadDoll(id) {
  const [meta, buf] = await Promise.all([fetch(`rt/${id}.json?v=7`).then(r => r.json()), fetch(`rt/${id}.bin?v=7`).then(r => r.arrayBuffer())]);
  const A = d => { const C = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array, uint8: Uint8Array }[d.dtype]; return new C(buf, d.off, d.n); };
  return { id, meta, A };
}

/* ---------------------------------------------------------------- rig: the same pose as pose_grid.pose() */
// bone i world matrix with an identity rest orientation:  C0 = T(h0) Rz(yaw) Rx(a0),  Ci = C(i-1) T(hi - h(i-1)) Rx(ai)
function poseBones(rig, yaw, A, out, soft) {
  const fwd = 180 - A, FS = rig.fold.reduce((s, v) => s + v, 0);
  const m = new THREE.Matrix4(), t = new THREE.Matrix4(), r = new THREE.Matrix4();
  for (let i = 0; i < rig.heads.length; i++) {
    const a = THREE.MathUtils.degToRad(fwd * rig.fold[i] / FS + (soft ? soft.b[i] : 0));
    if (i === 0) { m.makeTranslation(rig.heads[0]); m.multiply(r.makeRotationZ(THREE.MathUtils.degToRad(yaw))); }
    else m.multiply(t.makeTranslation(rig.heads[i].clone().sub(rig.heads[i - 1])));
    if (a) m.multiply(r.makeRotationX(a));
    if (soft && i) { m.multiply(r.makeRotationZ(THREE.MathUtils.degToRad(soft.t[i]))); m.multiply(r.makeRotationY(THREE.MathUtils.degToRad(soft.r[i]))); }
    out[i].copy(m);
  }
  return out;
}

/* ---------------------------------------------------------------- GLSL helpers injected into three's materials */
const SKIN_HEAD = /* glsl */`
uniform mat4 uBones[6]; uniform vec4 uFloor; uniform float uFloorZ;
attribute vec4 aJ; attribute vec4 aW;
mat4 skinM() { return uBones[int(aJ.x)] * aW.x + uBones[int(aJ.y)] * aW.y + uBones[int(aJ.z)] * aW.z + uBones[int(aJ.w)] * aW.w; }`;
function skinned(mat, extra = {}) {
  const key = 'skin|' + (extra.head || '') + (extra.normal || '') + (extra.pos || '') + (extra.frag ? extra.frag('#include <common>#include <color_fragment>#include <alphatest_fragment>') : '');
  mat.customProgramCacheKey = () => key;
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, mat.userData.uni);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + SKIN_HEAD + (extra.head || ''))
      .replace('#include <beginnormal_vertex>', 'mat4 sk = skinM(); vec3 objectNormal = normalize(mat3(sk) * normal);' + (extra.normal || ''))
      .replace('#include <begin_vertex>', 'vec3 transformed = (sk * vec4(position, 1.0)).xyz;' + (extra.pos || ''));
    if (extra.frag) sh.fragmentShader = extra.frag(sh.fragmentShader);
  };
  return mat;
}
function skinnedDepth(uni, extraPos = '') {
  const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  m.customProgramCacheKey = () => 'skindepth|' + extraPos;
  m.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, uni);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + SKIN_HEAD)
      .replace('#include <begin_vertex>', 'mat4 sk = skinM(); vec3 transformed = (sk * vec4(position, 1.0)).xyz;' + extraPos);
  };
  return m;
}

// yarn: the strand's centre line is the same clamped cubic B-spline Blender's Curve modifier follows, evaluated here on
// the GPU from the simulated control points (uCP); uFrames holds, per output sample, the spline parameter for an even
// arc-length step, the arc length and a parallel-transported normal (computed on the CPU at a few points per span)
const YARN_HEAD = /* glsl */`
uniform sampler2D uFrames; uniform sampler2D uCP; uniform float uR, uD;
attribute float aS; attribute float aU; attribute float aV; attribute float aP; attribute float aTw; attribute float aPh;
varying float vAO; varying vec3 vY; varying vec3 vYT;  // x: arc length, z: angle from ply 0; vYT: yarn tangent
vec3 cpt(int s, int c) { return texelFetch(uCP, ivec2(c, s), 0).xyz; }
float kn(int j, float n) { return clamp(float(j - 3), 0.0, n - 3.0); }
float al(float u, int a, int b, float n) { float k0 = kn(a, n); return (u - k0) / max(1e-6, kn(b, n) - k0); }
vec3 bsp(int s, float n, float u) {
  int i = int(min(floor(u), n - 4.0));
  vec3 d0 = cpt(s, i), d1 = cpt(s, i + 1), d2 = cpt(s, i + 2), d3 = cpt(s, i + 3);
  d3 = mix(d2, d3, al(u, i + 3, i + 6, n)); d2 = mix(d1, d2, al(u, i + 2, i + 5, n)); d1 = mix(d0, d1, al(u, i + 1, i + 4, n));
  d3 = mix(d2, d3, al(u, i + 3, i + 5, n)); d2 = mix(d1, d2, al(u, i + 2, i + 4, n));
  return mix(d2, d3, al(u, i + 3, i + 4, n));
}
vec3 yarnPoint(out vec3 n) {
  int s = int(aS);
  vec4 F = texelFetch(uFrames, ivec2(int(aU), s * 2), 0); vec3 N0 = texelFetch(uFrames, ivec2(int(aU), s * 2 + 1), 0).xyz;
  float nn = F.z, u = F.x, top = nn - 3.0;
  vec3 C = bsp(s, nn, u);
  vec3 T = normalize(bsp(s, nn, min(u + 0.02, top)) - bsp(s, nn, max(u - 0.02, 0.0)) + 1e-7);
  vec3 N = normalize(N0 - T * dot(N0, T) + 1e-7), B = cross(T, N);
  vec4 P = vec4(C, F.y);
  float th = aTw * P.w + aPh;
  n = cos(aV) * N + sin(aV) * B;
  vY = vec3(P.w, 0.0, aV - th);          // z: angle around the yarn measured from ply 0 (twists along the yarn)
  vYT = T;
  float ci = u / max(top, 1e-6) * (nn - 1.0); int c0 = int(floor(ci)), c1 = min(c0 + 1, int(nn) - 1);
  vAO = mix(texelFetch(uCP, ivec2(c0, s), 0).w, texelFetch(uCP, ivec2(c1, s), 0).w, fract(ci));
  return P.xyz + (uD + uR) * 1.28 * n;
}`;

/* ---------------------------------------------------------------- one doll */
class Doll {
  constructor(d, scene, look) {
    this.id = d.id; const M = d.meta, A = d.A; this.M = M; this.look = look;
    this.rig = { heads: M.bones.map(b => new THREE.Vector3(...b.head)), tails: M.bones.map(b => new THREE.Vector3(...b.tail)), fold: M.fold };
    this.C = M.bones.map(() => new THREE.Matrix4()); this.restInv = this.rig.heads.map(h => new THREE.Matrix4().makeTranslation(h).invert());
    { const a = M.yarn.amp, b = M.bones[0].head; this.floorU = { value: new THREE.Vector4(a.x[0] + .03, a.x[1] - .03, a.y[0] + .03, a.y[1]) }; this.floorZ = { value: b[2] >= .5 ? Math.min(b[2], a.top) - .002 : a.top }; }
    this.boneU = { value: M.bones.map(() => new THREE.Matrix4()) };
    this.group = new THREE.Group(); scene.add(this.group);
    this.buildBody(A); this.buildParts(A); this.buildYarn(A); this.buildKnots(A);
    if (M.occluder) this.buildOccluder(A);
    { const z = () => new Float64Array(6); this.soft = { t: z(), b: z(), r: z(), tv: z(), bv: z(), rv: z(), y0: 180, a0: 180, r0: 0, vy: 0, va: 0, vr: 0 }; }
    this.rootM = new THREE.Matrix4(); this.yaw = 0; this.A = 180; this.pose(180, 180, true);
  }
  /* body + fur shells, skinned in the shader */
  buildBody(A) {
    const B = this.M.body, g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(A(B.P), 3)); g.setAttribute('normal', new THREE.BufferAttribute(A(B.N), 3));
    g.setAttribute('aJ', new THREE.BufferAttribute(new Float32Array(A(B.J)), 4)); g.setAttribute('aW', new THREE.BufferAttribute(A(B.W), 4));
    g.setAttribute('aAO', new THREE.BufferAttribute(B.ao ? A(B.ao) : new Uint8Array(A(B.P).length / 3).fill(255), 1, true));
    const T = A(B.T), Mi = A(B.M);
    // split by material: under-fur skin, mouth inside, wig cap … (sorted index buffer + groups)
    const order = [...Mi.keys()].sort((a, b) => Mi[a] - Mi[b]); const idx = new Uint32Array(T.length); order.forEach((t, k) => idx.set(T.subarray(t * 3, t * 3 + 3), k * 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    let start = 0; for (let m = 0; m < B.mats.length; m++) { const n = order.filter(t => Mi[t] === m).length; if (n) g.addGroup(start * 3, n * 3, m); start += n; }
    const L = this.look, uni = { uBones: this.boneU, uFloor: this.floorU, uFloorZ: this.floorZ, uFurCol: { value: lin(L.furEff) }, uMott: { value: L.mott }, uAOb: { value: L.aoB ?? .75 } };
    // plush: at this camera a pixel is ~5 mm, so single fibres are below a pixel — what shows is the velvet sheen,
    // the soft clumps/mottling (Curves Info random × root darkening) and a fuzzy silhouette (the shells)
    const NOISE = /* glsl */`
      uniform vec3 uFurCol; uniform float uMott; uniform float uAOb; varying float vAO;
      float aoF() { return mix(1.0 - uAOb, 1.0, pow(clamp(vAO, 0.0, 1.0), 1.3)) * mix(.5, 1.0, smoothstep(-.01, .2, vRest.z - .8)); }
      float h3(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
      float vn(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(mix(h3(i), h3(i + vec3(1,0,0)), f.x), mix(h3(i + vec3(0,1,0)), h3(i + vec3(1,1,0)), f.x), f.y),
                   mix(mix(h3(i + vec3(0,0,1)), h3(i + vec3(1,0,1)), f.x), mix(h3(i + vec3(0,1,1)), h3(i + vec3(1,1,1)), f.x), f.y), f.z); }
      float mott(vec3 p) { return 0.6 * vn(p * 20.0) + 0.4 * vn(p * 52.0); }`;
    // hairline: the cap's own edge is a staircase of faces; a smooth line just inside it decides where fur ends and hair begins
    const capI = B.mats.findIndex(n => /^wig_cap/.test(n || '')), smoothCap = this.id === 'yellow' && capI >= 0, hc = this.M.bones[5].head;
    uni.uCapC = { value: new THREE.Vector2(hc[0], hc[1]) };
    const HAIRLINE = /* glsl */`
      uniform vec2 uCapC;
      float hairline(vec3 p) { vec2 c = p.xy - uCapC; float an = abs(atan(c.x, -c.y)); return mix(3.30, 2.775, smoothstep(1.78, 2.55, an)) + 0.012 * abs(sin(an * 13.0)); }`;
    const surf = name => {
      const c = this.M.materials[name] || { color: [.5, .5, .5], rough: .8 }; const isSkin = /_under|_fur/.test(name || '');
      const m = new THREE.MeshPhysicalMaterial(isSkin
        ? { color: 0xffffff, roughness: 1, metalness: 0, specularIntensity: 0, sheen: .45, sheenColor: lin(L.furEff), sheenRoughness: .42 }
        : { color: lin(c.color), roughness: c.rough, metalness: 0, specularIntensity: c.spec ?? .5, clearcoat: c.coat || 0 });
      m.userData.uni = uni;
      if (/^wig_cap/.test(name || '')) return skinned(m, { head: 'attribute float aAO; varying float vAO; varying vec3 vRest;', pos: 'vRest = position; vAO = aAO;',
        frag: f => f.replace('#include <common>', '#include <common>\nvarying vec3 vRest;' + NOISE + HAIRLINE).replace('#include <color_fragment>', `#include <color_fragment>
            { vec2 cq = vRest.xy - uCapC; float an = atan(cq.y, cq.x) * 13.0, st = abs(sin(an)), tw = 0.5 + 0.5 * sin(vRest.z * 95.0 + length(cq) * -95.0 + an * 2.0);
              diffuseColor.rgb *= mix(0.30, 0.80, smoothstep(0.0, 0.75, st)) * mix(0.72, 1.0, tw);
              ${smoothCap ? 'float hl = hairline(vRest); diffuseColor.rgb = mix(uFurCol * mix(1.0 - uMott, 1.0 + uMott * .45, mott(vRest)) * 0.86 * aoF(), diffuseColor.rgb, smoothstep(-0.004, 0.004, vRest.z - hl));' : ''} }`) });
      return isSkin ? skinned(m, {
        head: 'attribute float aAO; varying float vAO; varying vec3 vRest;', pos: 'vRest = position; vAO = aAO; if (transformed.x > uFloor.x && transformed.x < uFloor.y && transformed.y > uFloor.z && transformed.y < uFloor.w) transformed.z = max(transformed.z, uFloorZ + 0.0);',
        frag: f => f.replace('#include <common>', '#include <common>\nvarying vec3 vRest;' + NOISE)
          .replace('#include <color_fragment>', `#include <color_fragment>
            diffuseColor.rgb = uFurCol * mix(1.0 - uMott, 1.0 + uMott * .45, mott(vRest)) * 0.86 * aoF();`),
      }) : skinned(m);
    };
    const mats = B.mats.map(surf);
    this.body = new THREE.Mesh(g, mats); this.body.instanceCount = 1; g.instanceCount = 1;
    this.body.frustumCulled = false; this.body.castShadow = true; this.body.receiveShadow = true;
    this.body.customDepthMaterial = skinnedDepth(uni);
    this.group.add(this.body);
    // fur shells over the skin: soft fibre tufts (≈ pixel-size noise, thinning with height) → fuzzy edge, depth, root shadow
    const sg = new THREE.InstancedBufferGeometry(); sg.index = new THREE.BufferAttribute(idx.subarray(0, (order.filter(t => /_under|_fur/.test(B.mats[Mi[t]] || '') || (smoothCap && Mi[t] === capI)).length) * 3), 1);
    for (const k of ['position', 'normal', 'aJ', 'aW', 'aAO']) sg.setAttribute(k, g.getAttribute(k));
    const lay = new Float32Array(Q.shells); for (let i = 0; i < Q.shells; i++) lay[i] = (i + 1) / Q.shells;
    sg.setAttribute('aL', new THREE.InstancedBufferAttribute(lay, 1)); sg.instanceCount = Q.shells;
    const fm = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 1, sheen: .45, sheenColor: lin(L.furEff), sheenRoughness: .4, specularIntensity: 0, transparent: true, depthWrite: false });
    fm.userData.uni = Object.assign({ uFurLen: { value: L.furLen }, uRoot: { value: L.furRoot } }, uni);
    skinned(fm, {
      head: `attribute float aL; attribute float aAO; varying float vAO; uniform float uFurLen; varying float vL; varying vec3 vRest;`,
      pos: `vL = aL; vAO = aAO; vRest = position; transformed += objectNormal * aL * uFurLen * 0.8 + vec3(0.0, 0.0, -0.45) * aL * aL * uFurLen; if (transformed.x > uFloor.x && transformed.x < uFloor.y && transformed.y > uFloor.z && transformed.y < uFloor.w) transformed.z = max(transformed.z, uFloorZ + 0.004);`,
      frag: f => f.replace('#include <common>', `#include <common>
        varying float vL; varying vec3 vRest; uniform float uRoot;` + NOISE + (smoothCap ? HAIRLINE : ''))
        .replace('#include <alphatest_fragment>', `
        vec3 q = vRest + vec3(0.0, 0.0, 0.012) * vL;                    // fibres lean, so neighbouring layers line up into strands
        float tuft = vn(q * 210.0) * 0.5 + vn(q * 105.0) * 0.22 + vn(q * 44.0) * 0.28;
        float a = smoothstep(vL * 0.78 - 0.02, vL * 0.78 + 0.34, tuft) * (1.0 - 0.5 * vL * vL);
        ${smoothCap ? 'if (vRest.z > hairline(vRest)) discard;' : ''}
        if (a < 0.03) discard; diffuseColor.a = a;`)
        .replace('#include <color_fragment>', `#include <color_fragment>
        diffuseColor.rgb = uFurCol * mix(1.0 - uMott, 1.0 + uMott * .45, mott(vRest)) * mix(uRoot, 1.04, clamp(vL * 1.4, 0.0, 1.0)) * aoF();`),
    });
    this.fur = new THREE.Mesh(sg, fm); this.fur.frustumCulled = false; this.fur.receiveShadow = false; this.fur.castShadow = false;
    this.group.add(this.fur);
  }
  /* glasses, teeth, gum, hair ties, slit: ride on their bone */
  buildParts(A) {
    this.parts = [];
    for (const p of this.M.parts) {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(A(p.P), 3)); g.setAttribute('normal', new THREE.BufferAttribute(A(p.N), 3)); g.setIndex(new THREE.BufferAttribute(A(p.T), 1));
      const c = this.M.materials[p.mats[0]] || { color: [.1, .1, .1], rough: .5 };
      const m = new THREE.MeshPhysicalMaterial({ color: lin(c.color), roughness: c.rough, metalness: c.metal || 0, clearcoat: c.coat || 0, specularIntensity: c.spec ?? .5, side: THREE.DoubleSide });
      const mesh = new THREE.Mesh(g, m); mesh.matrixAutoUpdate = false; mesh.castShadow = true; mesh.receiveShadow = true;
      mesh.userData.bone = this.M.bones.findIndex(b => b.name === p.bone); this.group.add(mesh); this.parts.push(mesh);
    }
  }
  /* yarn: physics state + the GPU ply tubes + fuzz */
  buildYarn(A) {
    const Y = this.M.yarn, NS = Y.n, K = Y.K; this.Y = Y; this.NS = NS; this.K = K;
    this.X0 = A(Y.X0); this.aoY = Y.ao ? Float32Array.from(A(Y.ao), v => v / 255) : new Float32Array(NS * K).fill(1); this.seg = A(Y.seg); this.pinned = A(Y.pinned); this.kshape = A(Y.kshape); this.clear = A(Y.clear);
    this.counts = Y.counts;
    const h5 = this.rig.heads[5]; this.Xh = new Float32Array(this.X0.length);
    for (let i = 0; i < this.X0.length; i += 3) { this.Xh[i] = this.X0[i] - h5.x; this.Xh[i + 1] = this.X0[i + 1] - h5.y; this.Xh[i + 2] = this.X0[i + 2] - h5.z; }
    this.X = this.X0.slice(); this.V = new Float32Array(this.X.length); this.Tt = new Float32Array(this.X.length);
    // per-strand look
    const S = Y.strands; const twist = S.map(s => s.twist || 60), len = S.map(s => s.len || 1);
    const pr = S.filter(s => s.ply_r > 0).map(s => s.ply_r), pd = S.filter(s => s.ply_d > 0).map(s => s.ply_d);
    const med = a => a.slice().sort((x, y) => x - y)[a.length >> 1];
    this.plyR = med(pr); this.plyD = med(pd); this.len = len;
    // frame texture: width NU+1, 2 rows per strand (param, arc, n | normal); control points: width K, a row per strand
    const W = Q.NU + 1; this.frameData = new Float32Array(W * NS * 2 * 4);
    this.frameTex = new THREE.DataTexture(this.frameData, W, NS * 2, THREE.RGBAFormat, THREE.FloatType); this.frameTex.needsUpdate = true;
    this.cpData = new Float32Array(K * NS * 4);
    this.cpTex = new THREE.DataTexture(this.cpData, K, NS, THREE.RGBAFormat, THREE.FloatType); this.cpTex.needsUpdate = true;
    // geometry: one tube per strand, NV+1 ring vertices (seam duplicated)
    const NV = Q.NV, R1 = NV + 1, per = W * R1;
    const aS = new Float32Array(NS * per), aU = new Float32Array(NS * per), aV = new Float32Array(NS * per), aP = new Float32Array(NS * per), aTw = new Float32Array(NS * per), aPh = new Float32Array(NS * per);
    const idx = new Uint32Array(NS * (W - 1) * NV * 6); let o = 0, ii = 0;
    for (let s = 0; s < NS; s++) {
      const ph = (s * 2.399963) % 6.2832, base = o;
      for (let u = 0; u < W; u++) for (let v = 0; v <= NV; v++) { aS[o] = s; aU[o] = u; aV[o] = v / NV * 6.2832; aTw[o] = twist[s]; aPh[o] = ph; o++; }
      for (let u = 0; u < W - 1; u++) for (let v = 0; v < NV; v++) {
        const a = base + u * R1 + v, b = a + 1, c = a + R1, d = b + R1;
        idx[ii++] = a; idx[ii++] = c; idx[ii++] = b; idx[ii++] = b; idx[ii++] = c; idx[ii++] = d;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * per * 3), 3));   // unused (shader builds it), keeps three happy
    for (const [k, v] of Object.entries({ aS, aU, aV, aP, aTw, aPh })) g.setAttribute(k, new THREE.BufferAttribute(v, 1));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const L = this.look, uni = { uFrames: { value: this.frameTex }, uCP: { value: this.cpTex }, uR: { value: this.plyR }, uD: { value: this.plyD }, uAOy: { value: L.aoY ?? .8 } };
    const m = new THREE.MeshPhysicalMaterial({ color: lin(L.yarnCol || L.yarn).multiplyScalar(L.yarnGain), roughness: .97, specularIntensity: .02, sheen: L.sheen, sheenColor: lin(L.sheenTint), sheenRoughness: .7 });
    m.customProgramCacheKey = () => 'yarn3';
    m.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, uni);
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + YARN_HEAD)
        .replace('#include <beginnormal_vertex>', 'vec3 yN; vec3 yP = yarnPoint(yN); vec3 objectNormal = yN;')
        .replace('#include <begin_vertex>', 'vec3 transformed = yP;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
        varying vec3 vY; varying vec3 vYT; varying float vAO; uniform float uR, uD; uniform float uAOy;
        float h1(float x) { return fract(sin(x * 127.1) * 43758.5453); }
        float n1(float x) { float i = floor(x), f = fract(x); return mix(h1(i), h1(i + 1.0), f * f * (3.0 - 2.0 * f)); }
        float plyPsi() { const float L = 2.0943951; return mod(vY.z, L) - 0.5 * L; }
        float plyAmp() { float f = fwidth(vY.z) / 2.0943951; return 1.0 - smoothstep(0.22, 0.55, f); }   // fade the carved plies where they get smaller than ~2 px`)
        .replace('#include <color_fragment>', `#include <color_fragment>
        { float psi = plyPsi(), ply = floor(vY.z / 2.0943951);
          float fib = n1(vY.x * 900.0 / 6.2832 * 6.0 + psi * 9.0 + ply * 17.0 + 3.0 * n1(vY.x * 160.0));
          diffuseColor.rgb *= mix(0.93, 1.04, fib) * mix(1.0 - uAOy, 1.0, pow(clamp(vAO, 0.0, 1.0), 1.4));
          float amp = plyAmp(); diffuseColor.rgb *= mix(0.86, mix(1.0, 0.62, smoothstep(0.5, 1.0, abs(psi) / 1.0471976)), amp); }`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        diffuseColor.rgb *= mix(0.5, 1.0, smoothstep(0.05, 0.7, abs(dot(normal, normalize(vViewPosition)))));   // cord sides fall into the neighbours' shadow
        { float psi = plyPsi(); vec3 tv = normalize((viewMatrix * vec4(vYT, 0.0)).xyz);
          vec3 circ = normalize(cross(tv, normal));
          float tilt = asin(clamp(uD / uR * sin(psi) * 0.9, -0.95, 0.95)) * 0.85 * plyAmp();
          normal = normalize(normal * cos(tilt) + circ * sin(tilt)); }`);
    };
    const mesh = new THREE.Mesh(g, m); mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true;
    const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
    dm.customProgramCacheKey = () => 'yarndepth';
    dm.onBeforeCompile = sh => { Object.assign(sh.uniforms, uni); sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + YARN_HEAD).replace('#include <begin_vertex>', 'vec3 yN; vec3 transformed = yarnPoint(yN);'); };
    mesh.customDepthMaterial = dm; this.group.add(mesh); this.yarnMesh = mesh;
    // fuzz: short fibres standing off the plies (two lengths, like the two particle systems)
    const F = Q.fuzz, nF = NS * F, fa = { aS: new Float32Array(nF * 2), aU: new Float32Array(nF * 2), aV: new Float32Array(nF * 2), aP: new Float32Array(nF * 2), aTw: new Float32Array(nF * 2), aPh: new Float32Array(nF * 2), aE: new Float32Array(nF * 2), aLen: new Float32Array(nF * 2), aRnd: new Float32Array(nF * 2 * 3) };
    let q = 0; const rnd = mulberry(7 + this.id.length);
    for (let s = 0; s < NS; s++) {
      const ph = (s * 2.399963) % 6.2832;
      for (let f = 0; f < F; f++) {
        const u = Math.floor(rnd() * (W - 1)), v = rnd() * 6.2832, p = Math.floor(rnd() * 3), long = rnd() < .12, ln = (long ? .026 : .0112) * (.5 + rnd() * .8);
        const r3 = [rnd() - .5, rnd() - .5, rnd() - .5];
        for (let e = 0; e < 2; e++) { fa.aS[q] = s; fa.aU[q] = u; fa.aV[q] = v; fa.aP[q] = p; fa.aTw[q] = twist[s]; fa.aPh[q] = ph; fa.aE[q] = e; fa.aLen[q] = ln; fa.aRnd.set(r3, q * 3); q++; }
      }
    }
    const fg = new THREE.BufferGeometry(); fg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nF * 2 * 3), 3));
    for (const [k, v] of Object.entries(fa)) fg.setAttribute(k, new THREE.BufferAttribute(v, k === 'aRnd' ? 3 : 1));
    const fz = new THREE.ShaderMaterial({
      uniforms: Object.assign({ uCol: { value: lin(L.fuzz).multiplyScalar(L.yarnGain * .8) }, uLight: { value: new THREE.Vector3(-.5, -.6, .7).normalize() }, uGain: { value: 1 } }, uni),
      vertexShader: YARN_HEAD + `
        attribute float aE; attribute float aLen; attribute vec3 aRnd; varying float vE; varying float vSh;
        uniform vec3 uLight;
        void main() { vec3 n; vec3 p = yarnPoint(n); vec3 dir = normalize(n + aRnd * 1.6); p += dir * aLen * aE; vE = aE;
          vSh = 0.45 + 0.55 * max(dot(n, uLight), 0.0);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0); }`,
      fragmentShader: `uniform vec3 uCol; uniform float uGain; varying float vE; varying float vSh;
        void main() { gl_FragColor = vec4(uCol * vSh * uGain, 0.16 * (1.0 - 0.7 * vE)); }`,
      transparent: true, depthWrite: false,
    });
    this.fuzz = new THREE.LineSegments(fg, fz); this.fuzz.frustumCulled = false; this.group.add(this.fuzz);
    // scratch for frames: a few samples per span (position, arc length, parameter, transported normal)
    const G = 4 * K + 1; this.gP = new Float32Array(G * 3); this.gL = new Float32Array(G); this.gU = new Float32Array(G); this.gN = new Float32Array(G * 3);
  }
  /* knots: rigid with the head + the displacement of the yarn point each cluster is bound to (GPU: one texel per cluster) */
  buildKnots(A) {
    this.knots = [];
    for (const k of this.M.knots) {
      const P = A(k.P), lab = A(k.lab), bind = A(k.bind), ok = A(k.ok); const nc = bind.length / 2, TW = 1024, TH = Math.ceil(nc / TW);
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.BufferAttribute(A(k.N), 3)); g.setIndex(new THREE.BufferAttribute(A(k.T), 1));
      g.setAttribute('aC', new THREE.BufferAttribute(new Float32Array(lab), 1));
      const disp = new Float32Array(TW * TH * 4), tex = new THREE.DataTexture(disp, TW, TH, THREE.RGBAFormat, THREE.FloatType); tex.needsUpdate = true;
      const uni = { uHead: { value: this.boneU.value[5] }, uDisp: { value: tex } };
      const m = new THREE.MeshStandardMaterial({ color: lin(this.look.yarn), roughness: 1, side: THREE.DoubleSide });
      const head = 'uniform mat4 uHead; uniform sampler2D uDisp; attribute float aC;\nvec3 kDisp() { int c = int(aC); return texelFetch(uDisp, ivec2(c % 1024, c / 1024), 0).xyz; }';
      m.customProgramCacheKey = () => 'knot';
      m.onBeforeCompile = sh => { Object.assign(sh.uniforms, uni);
        sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + head)
          .replace('#include <beginnormal_vertex>', 'vec3 objectNormal = mat3(uHead) * normal;')
          .replace('#include <begin_vertex>', 'vec3 transformed = (uHead * vec4(position, 1.0)).xyz + kDisp();'); };
      const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); dm.customProgramCacheKey = () => 'knotdepth';
      dm.onBeforeCompile = sh => { Object.assign(sh.uniforms, uni);
        sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + head).replace('#include <begin_vertex>', 'vec3 transformed = (uHead * vec4(position, 1.0)).xyz + kDisp();'); };
      const mesh = new THREE.Mesh(g, m); mesh.customDepthMaterial = dm; mesh.castShadow = true; mesh.receiveShadow = true; mesh.frustumCulled = false; mesh.visible = false; this.group.add(mesh);
      this.knots.push({ mesh, bind, ok, nc, disp, tex });
    }
  }
  buildOccluder(A) {
    const o = this.M.occluder, g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(A(o.P), 3)); g.setIndex(new THREE.BufferAttribute(A(o.T), 1));
    const m = new THREE.MeshBasicMaterial({ colorWrite: false }); const mesh = new THREE.Mesh(g, m); mesh.renderOrder = -1; this.group.add(mesh);
    // slide the mic toward the camera along the view rays: same outline on screen, but a bowing body always passes behind it
    const cm = this.M.camera.m, k = .7, e = [cm[0][3], cm[1][3], cm[2][3]]; mesh.scale.setScalar(k); mesh.position.set(e[0] * (1 - k), e[1] * (1 - k), e[2] * (1 - k)); mesh.frustumCulled = false;
  }
  /* plush is soft: when the base turns, bends or rocks, the upper body follows late, overshoots a little and settles.
     Each bone carries three damped springs (twist, bend, side) driven by the change of the base's speed (inertia);
     at rest they are all zero, so the pose the voice asks for is reached exactly. */
  soften(yaw, A, rock, dt) {
    const S = this.soft; if (!(dt > 0)) return;
    const vy = (yaw - S.y0) / dt, va = (A - S.a0) / dt, vr = (rock - S.r0) / dt, dy = clampN(vy - S.vy, 900), da = clampN(va - S.va, 700), dr = clampN(vr - S.vr, 600);
    S.y0 = yaw; S.a0 = A; S.r0 = rock; S.vy = vy; S.va = va; S.vr = vr;
    const n = Math.max(1, Math.ceil(dt * 240)), h = dt / n;
    for (let i = 1; i < 6; i++) {
      const g = i / 15, f = 2 * Math.PI * (4.1 - .28 * i), k = f * f, c = 2 * .3 * f;
      S.tv[i] -= dy * g * .55; S.bv[i] += da * g * .5; S.rv[i] -= dr * g * .5;
      for (let q = 0; q < n; q++) {
        S.tv[i] += (-k * S.t[i] - c * S.tv[i]) * h; S.t[i] = clampN(S.t[i] + S.tv[i] * h, 11);
        S.bv[i] += (-k * S.b[i] - c * S.bv[i]) * h; S.b[i] = clampN(S.b[i] + S.bv[i] * h, 6);
        S.rv[i] += (-k * S.r[i] - c * S.rv[i]) * h; S.r[i] = clampN(S.r[i] + S.rv[i] * h, 3);
      }
    }
  }
  /* pose the rig; on the first call put the yarn at rest */
  pose(yaw, A, reset) {
    poseBones(this.rig, yaw, A, this.C, this.soft); for (const c of this.C) c.premultiply(this.rootM);
    for (let i = 0; i < this.C.length; i++) this.boneU.value[i].multiplyMatrices(this.C[i], this.restInv[i]);
    for (const p of this.parts) p.matrix.copy(this.boneU.value[Math.max(0, p.userData.bone)]);
    if (reset) { this.X.set(this.X0); this.V.fill(0); }
  }
  /* yarn physics, exactly the update of pose_grid.simulate(), at dt = 1/120 s */
  step(yaw0, A0, yaw1, A1, dtTotal) {
    const n = Math.min(3, Math.max(1, Math.ceil(dtTotal * 90 - .01))), dt = Math.min(dtTotal / n, 1 / 60), NS = this.NS, K = this.K;
    const G = this.Y.G, damp = this.Y.damp, X = this.X, V = this.V, T = this.Tt, Xh = this.Xh, ks = this.kshape, pin = this.pinned, seg = this.seg, clr = this.clear;
    const amp = this.Y.amp, heads = [], tails = [];
    for (let s = 1; s <= n; s++) {
      const f = s / n; this.pose(yaw0 + (yaw1 - yaw0) * f, A0 + (A1 - A0) * f);
      const Hm = this.boneU.value[5].elements, C5 = this.C[5].elements;   // C5: rotation part = head rotation (rest is identity)
      const r00 = C5[0], r10 = C5[1], r20 = C5[2], r01 = C5[4], r11 = C5[5], r21 = C5[6], r02 = C5[8], r12 = C5[9], r22 = C5[10], tx = C5[12], ty = C5[13], tz = C5[14];
      const gx = G[0] - (r02 * G[2]), gy = G[1] - (r12 * G[2]), gz = G[2] - (r22 * G[2]);
      for (let b = 0; b < 6; b++) { heads[b] = this.rig.heads[b].clone().applyMatrix4(this.boneU.value[b]); tails[b] = this.rig.tails[b].clone().applyMatrix4(this.boneU.value[b]); }
      const N3 = NS * K * 3;
      for (let i = 0, p = 0; i < N3; i += 3, p++) {
        const hx = Xh[i], hy = Xh[i + 1], hz = Xh[i + 2];
        const Tx = r00 * hx + r01 * hy + r02 * hz + tx, Ty = r10 * hx + r11 * hy + r12 * hz + ty, Tz = r20 * hx + r21 * hy + r22 * hz + tz;
        // carried by the head like a wig: the root end follows almost rigidly, only the tips trail behind (fast live turns must not fling the hair off)
        if (this.carried && !pin[p]) { const c = .97 - .4 * (p % K) / (K - 1); X[i] += c * (Tx - T[i]); X[i + 1] += c * (Ty - T[i + 1]); X[i + 2] += c * (Tz - T[i + 2]); }
        T[i] = Tx; T[i + 1] = Ty; T[i + 2] = Tz;
        const k = ks[p];
        V[i] += (k * (Tx - X[i]) + gx - damp * V[i]) * dt; V[i + 1] += (k * (Ty - X[i + 1]) + gy - damp * V[i + 1]) * dt; V[i + 2] += (k * (Tz - X[i + 2]) + gz - damp * V[i + 2]) * dt;
        if (pin[p]) { X[i] = Tx; X[i + 1] = Ty; X[i + 2] = Tz; }
        else { X[i] += V[i] * dt; X[i + 1] += V[i + 1] * dt; X[i + 2] += V[i + 2] * dt; }
      }
      // inextensible: walk each strand from the root
      for (let st = 0; st < NS; st++) {
        const o = st * K;
        for (let j = 2; j < K; j++) {
          const a = (o + j - 1) * 3, c = (o + j) * 3, L = seg[o + j - 1];
          let dx = X[c] - X[a], dy = X[c + 1] - X[a + 1], dz = X[c + 2] - X[a + 2]; const d = hyp3(dx, dy, dz) + 1e-9;
          X[c] = X[a] + dx / d * L; X[c + 1] = X[a + 1] + dy / d * L; X[c + 2] = X[a + 2] + dz / d * L;
        }
      }
      // body capsules (one per bone) and the amp top
      const NP = NS * K;
      for (let b = 0; b < 6; b++) {
        const ax = heads[b].x, ay = heads[b].y, az = heads[b].z, ex = tails[b].x - ax, ey = tails[b].y - ay, ez = tails[b].z - az, ee = ex * ex + ey * ey + ez * ez, cb = b * NP;
        for (let p = 0, i = 0; p < NP; p++, i += 3) {
          if (pin[p]) continue;
          let t = ((X[i] - ax) * ex + (X[i + 1] - ay) * ey + (X[i + 2] - az) * ez) / ee; t = t < 0 ? 0 : t > 1 ? 1 : t;
          const cx = ax + ex * t, cy = ay + ey * t, cz = az + ez * t, dx = X[i] - cx, dy = X[i + 1] - cy, dz = X[i + 2] - cz, r = clr[cb + p];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < r * r) { const d = Math.sqrt(d2) + 1e-9, s2 = r / d; X[i] = cx + dx * s2; X[i + 1] = cy + dy * s2; X[i + 2] = cz + dz * s2; }
        }
      }
      for (let p = 0, i = 0; p < NP; p++, i += 3) {
        const on = X[i] > amp.x[0] - .05 && X[i] < amp.x[1] + .05 && X[i + 1] > amp.y[0] - .05 && X[i + 1] < amp.y[1] + .05;
        const fl = on ? amp.top + .01 : .01; if (X[i + 2] < fl) X[i + 2] = fl;
        const sp = hyp3(V[i], V[i + 1], V[i + 2]); if (sp > 40) { const k = 40 / sp; V[i] *= k; V[i + 1] *= k; V[i + 2] *= k; }
      }
    }
    this.carried = true; this.yaw = yaw1; this.A = A1;
  }
  /* centre lines → textures: control points for the GPU spline, and per output sample the parameter of an even
     arc-length step + a parallel-transported normal (from 4 samples per span) */
  frames() {
    const NS = this.NS, K = this.K, W = Q.NU + 1, X = this.X, out = this.frameData, cpd = this.cpData;
    const gP = this.gP, gL = this.gL, gU = this.gU, gN = this.gN;
    const aoY = this.aoY; for (let i = 0, n = NS * K; i < n; i++) { cpd[i * 4] = X[i * 3]; cpd[i * 4 + 1] = X[i * 3 + 1]; cpd[i * 4 + 2] = X[i * 3 + 2]; cpd[i * 4 + 3] = aoY[i]; }
    for (let s = 0; s < NS; s++) {
      const n = this.counts[s], o = s * K * 3, top = n - 3, G = 3 * top;
      for (let g = 0; g <= G; g++) { const u = g / G * top; gU[g] = u; deBoor(X, o, n, u, gP, g * 3); }
      gL[0] = 0;
      for (let g = 1; g <= G; g++) gL[g] = gL[g - 1] + hyp3(gP[g * 3] - gP[g * 3 - 3], gP[g * 3 + 1] - gP[g * 3 - 2], gP[g * 3 + 2] - gP[g * 3 - 1]);
      // parallel transport of a normal along the samples
      let nx = 0, ny = 0, nz = 0;
      for (let g = 0; g <= G; g++) {
        const a = Math.max(0, g - 1), b = Math.min(G, g + 1);
        let tx = gP[b * 3] - gP[a * 3], ty = gP[b * 3 + 1] - gP[a * 3 + 1], tz = gP[b * 3 + 2] - gP[a * 3 + 2]; const tl = hyp3(tx, ty, tz) + 1e-12; tx /= tl; ty /= tl; tz /= tl;
        if (g === 0) { const ux = Math.abs(tz) > .9 ? 1 : 0, uz = 1 - ux; nx = ty * uz; ny = tz * ux - tx * uz; nz = -ty * ux; }
        const d = nx * tx + ny * ty + nz * tz; nx -= tx * d; ny -= ty * d; nz -= tz * d; const nl = hyp3(nx, ny, nz) + 1e-12; nx /= nl; ny /= nl; nz /= nl;
        gN[g * 3] = nx; gN[g * 3 + 1] = ny; gN[g * 3 + 2] = nz;
      }
      const Ltot = Math.min(gL[G], this.len[s] || gL[G]);
      let j = 0;
      for (let u = 0; u < W; u++) {
        const want = u / (W - 1) * Ltot; while (j < G - 1 && gL[j + 1] < want) j++;
        const f = Math.min(1, Math.max(0, (want - gL[j]) / Math.max(1e-9, gL[j + 1] - gL[j])));
        const r0 = ((s * 2) * W + u) * 4, r1 = ((s * 2 + 1) * W + u) * 4;
        out[r0] = gU[j] + (gU[j + 1] - gU[j]) * f; out[r0 + 1] = want; out[r0 + 2] = n;
        out[r1] = gN[j * 3] + (gN[j * 3 + 3] - gN[j * 3]) * f; out[r1 + 1] = gN[j * 3 + 1] + (gN[j * 3 + 4] - gN[j * 3 + 1]) * f; out[r1 + 2] = gN[j * 3 + 2] + (gN[j * 3 + 5] - gN[j * 3 + 2]) * f;
      }
    }
    this.frameTex.needsUpdate = true; this.cpTex.needsUpdate = true;
    // knots follow the yarn point they are bound to (displacement from where the head alone would carry it)
    const e = this.boneU.value[5].elements, X0 = this.X0;
    for (const k of this.knots) {
      const D = k.disp;
      for (let c = 0; c < k.nc; c++) {
        if (!k.ok[c]) continue;
        const i = (k.bind[c * 2] * K + k.bind[c * 2 + 1]) * 3, x = X0[i], y = X0[i + 1], z = X0[i + 2];
        D[c * 4] = X[i] - (e[0] * x + e[4] * y + e[8] * z + e[12]); D[c * 4 + 1] = X[i + 1] - (e[1] * x + e[5] * y + e[9] * z + e[13]); D[c * 4 + 2] = X[i + 2] - (e[2] * x + e[6] * y + e[10] * z + e[14]);
      }
      k.tex.needsUpdate = true;
    }
  }
}
// clamped uniform cubic B-spline (Blender NURBS order 4, endpoint on, weights 1) at parameter u in [0, n-3]
function deBoor(X, o, n, u, out, w) {
  const i = Math.min(Math.floor(u), n - 4), top = n - 3, c = o + i * 3;
  const k1 = Math.max(i - 2, 0), k2 = Math.max(i - 1, 0), k3 = i, k4 = Math.min(i + 1, top), k5 = Math.min(i + 2, top), k6 = Math.min(i + 3, top);   // knots i+1 .. i+6
  let x0 = X[c], y0 = X[c + 1], z0 = X[c + 2], x1 = X[c + 3], y1 = X[c + 4], z1 = X[c + 5], x2 = X[c + 6], y2 = X[c + 7], z2 = X[c + 8], x3 = X[c + 9], y3 = X[c + 10], z3 = X[c + 11], t;
  t = (u - k3) / Math.max(1e-6, k6 - k3); x3 = x2 + (x3 - x2) * t; y3 = y2 + (y3 - y2) * t; z3 = z2 + (z3 - z2) * t;
  t = (u - k2) / Math.max(1e-6, k5 - k2); x2 = x1 + (x2 - x1) * t; y2 = y1 + (y2 - y1) * t; z2 = z1 + (z2 - z1) * t;
  t = (u - k1) / Math.max(1e-6, k4 - k1); x1 = x0 + (x1 - x0) * t; y1 = y0 + (y1 - y0) * t; z1 = z0 + (z1 - z0) * t;
  t = (u - k3) / Math.max(1e-6, k5 - k3); x3 = x2 + (x3 - x2) * t; y3 = y2 + (y3 - y2) * t; z3 = z2 + (z3 - z2) * t;
  t = (u - k2) / Math.max(1e-6, k4 - k2); x2 = x1 + (x2 - x1) * t; y2 = y1 + (y2 - y1) * t; z2 = z1 + (z2 - z1) * t;
  t = (u - k3) / Math.max(1e-6, k4 - k3); out[w] = x2 + (x3 - x2) * t; out[w + 1] = y2 + (y3 - y2) * t; out[w + 2] = z2 + (z3 - z2) * t;
}
function clampN(x, m) { return x > m ? m : x < -m ? -m : x; }
function hyp3(a, b, c) { return Math.sqrt(a * a + b * b + c * c); }
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

/* ---------------------------------------------------------------- scene: Blender camera + lights over the plate */
// Each doll is drawn in its own pass with only its own lights + the stage lights — exactly how the Cycles pose frames were lit
// (pose_grid: stage lights ×1.5, the doll's key/top/fill/rim, nothing from the neighbour). Area lights become point lights
// of the same power (matte plush and yarn: the size of the source shows only in the shadow softness, which the key's soft
// shadow map gives); the key is a spot light that casts a soft shadow.
export async function start(canvas, opts = {}) {
  window.__rtBg = true;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
  let dpr = Math.min(Q.dpr, LOW ? devicePixelRatio || 1 : Math.max(1.5, devicePixelRatio || 1)); const dprMax = dpr;    // a normal screen is drawn 1.5x finer and scaled down: smooth yarn and fur
  renderer.setPixelRatio(dpr);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace('vec3 CustomToneMapping( vec3 color ) { return color; }',
    'vec3 CustomToneMapping( vec3 color ) { float m = max(max(color.r, color.g), color.b); const float k = 0.72; if (m <= k) return color; float n = k + (1.0 - k) * (1.0 - exp(-(m - k) / (1.0 - k))); return color * (n / m); }');
  renderer.toneMapping = THREE.CustomToneMapping; renderer.toneMappingExposure = 1;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.setClearColor(0xc8c6c8, 1); renderer.autoClear = false;
  const data = await Promise.all(DOLLS.map(loadDoll));
  // camera exactly as cam_band (Blender: vertical sensor fit, shift)
  const cm = data[0].meta.camera, cam = new THREE.PerspectiveCamera(), aspect = cm.res[0] / cm.res[1];
  cam.matrixAutoUpdate = false; cam.matrixWorld.fromArray(cm.m.flat()).transpose(); cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
  const sens = cm.fit === 'VERTICAL' ? (cm.sensor_h || 24) : cm.sensor / aspect, fovV = 2 * Math.atan(sens / 2 / cm.lens);   // VERTICAL fit uses sensor_height
  cam.fov = THREE.MathUtils.radToDeg(fovV); cam.aspect = aspect; cam.near = .1; cam.far = 100; cam.updateProjectionMatrix();
  { const v = cm.fit === 'VERTICAL'; cam.projectionMatrix.elements[9] += 2 * cm.shift[1] * (v ? 1 : aspect); cam.projectionMatrix.elements[8] += 2 * cm.shift[0] / (v ? aspect : 1); }   // Blender shift: units of the fitted side
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  const EXPO = Math.pow(2, cm.exposure), G = { gain: opts.gain || 1, key: .3, stage: 1.5, floor: .32 };
  const WORLD = [.6308 * .28, .624 * .28, .6584 * .28];        // Blender world background (Color × Strength)
  // Lighting = the Blender lights themselves: every area light becomes an emitting panel of the same size, place and
  // radiance (P / (π·A)) in a small environment around the doll, pre-filtered (PMREM) into diffuse + glossy light.
  // That keeps the very soft wrap of the 4–16 m area lights. A share of the key light is a real spot light, for shadows.
  const pmrem = new THREE.PMREMGenerator(renderer);
  const scenes = [], lights = [], envs = [];
  function buildEnv(d) {
    const b = d.meta.bones, c = new THREE.Vector3(...b[3].head), es = new THREE.Scene();
    es.background = lin(WORLD).multiplyScalar(EXPO * G.gain);
    const floor = new THREE.Mesh(new THREE.CircleGeometry(30, 32), new THREE.MeshBasicMaterial({ color: lin([G.floor, G.floor, G.floor]).multiplyScalar(EXPO * G.gain * 8), side: THREE.DoubleSide }));
    floor.position.set(0, 0, -c.z + .01); es.add(floor);
    for (const L of d.meta.lights) {
      if (!(L.name.endsWith('_' + d.id) || L.name.endsWith('_stage'))) continue;
      const M = new THREE.Matrix4().fromArray(L.m.flat()).transpose(), w = L.size, h = L.shape === 'RECTANGLE' || L.shape === 'ELLIPSE' ? L.size_y : L.size;
      const share = L.name.startsWith('key_') ? 1 - G.key : 1, k = L.name.endsWith('_stage') ? G.stage : 1;
      const rad = L.energy * k * share / (Math.PI * w * h) * EXPO * G.gain;
      const pm = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: lin(L.color).multiplyScalar(rad), side: THREE.DoubleSide }));
      pm.matrixAutoUpdate = false; pm.matrix.copy(M); pm.matrix.elements[12] -= c.x; pm.matrix.elements[13] -= c.y; pm.matrix.elements[14] -= c.z; es.add(pm);
    }
    const rt = pmrem.fromScene(es, 0, .05, 60); return rt.texture;
  }
  const dolls = data.map(d => {
    const sc = new THREE.Scene();
    for (const L of d.meta.lights) {
      if (L.name !== 'key_' + d.id) continue;
      const M = new THREE.Matrix4().fromArray(L.m.flat()).transpose(), pos = new THREE.Vector3().setFromMatrixPosition(M);
      const l = new THREE.SpotLight(lin(L.color), 0, 0, THREE.MathUtils.degToRad(17), .35, 2);
      l.castShadow = true; const ms = LOW ? 768 : 1024; l.shadow.mapSize.set(ms, ms); l.shadow.radius = 7; l.shadow.blurSamples = 10; l.shadow.bias = -.0003; l.shadow.normalBias = .015;
      l.shadow.camera.near = 4; l.shadow.camera.far = 22; l.shadow.focus = .6;
      const b = d.meta.bones; l.position.copy(pos); l.target.position.set((b[0].head[0] + b[5].head[0]) / 2, (b[0].head[1] + b[5].head[1]) / 2, (b[0].head[2] + b[5].head[2]) / 2 - .2); sc.add(l.target);
      l.userData.base = L.energy / Math.PI; sc.add(l); lights.push(l);
    }
    sc.environment = buildEnv(d); envs.push(sc.environment);
    const doll = new Doll(d, sc, LOOK[d.id]);
    // the doll's shadow on its amp top (the plate was rendered without dolls)
    // soft contact shadow under the body + the real cast shadow, both fading out before the amp's edges
    const a = doll.Y.amp, f0 = doll.rig.heads[0], pg = new THREE.PlaneGeometry(a.x[1] - a.x[0], a.y[1] - a.y[0]), sm = new THREE.ShadowMaterial({ opacity: .42 });
    const U = { uC: { value: new THREE.Vector2(f0.x, f0.y) }, uR: { value: new THREE.Vector4(a.x[0] + .06, a.x[1] - .06, a.y[0] + .04, a.y[1] - .1) }, uUp: { value: 0 } }; doll.contact = U.uUp;
    sm.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, U);
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vW;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = (modelMatrix * vec4(position, 1.0)).xyz;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vW; uniform vec2 uC; uniform vec4 uR; uniform float uUp;')
        .replace('gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );', `
          float d = length(vW.xy - uC), con = (1.0 - smoothstep(0.30, 0.62 + uUp * 2.0, d)) * 0.78 / (1.0 + uUp * 14.0);
          vec2 e = smoothstep(vec2(0.0), vec2(0.13, 0.10), vW.xy - uR.xz) * smoothstep(vec2(0.0), vec2(0.13, 0.22), uR.yw - vW.xy);
          float cst = opacity * (1.0 - getShadowMask());
          gl_FragColor = vec4(vec3(0.012, 0.010, 0.014), (1.0 - (1.0 - con) * (1.0 - cst)) * e.x * e.y);`);
    };
    const pm = new THREE.Mesh(pg, sm); pm.position.set((a.x[0] + a.x[1]) / 2, (a.y[0] + a.y[1]) / 2, doll.floorZ.value - .001); pm.receiveShadow = true; sc.add(pm);
    scenes.push(sc); return doll;
  });
  function applyLights(rebuildEnv) {
    for (const l of lights) l.intensity = l.userData.base * G.key * EXPO * G.gain;
    if (rebuildEnv) dolls.forEach((d, i) => { scenes[i].environment.dispose(); scenes[i].environment = buildEnv(data[i]); });
  }
  applyLights();

  // backdrop pass: plate + still dolls as screen-space quads in the 2000×1030 frame
  const bg = new THREE.Scene(), bgCam = new THREE.OrthographicCamera(0, cm.res[0], cm.res[1], 0, -10, 10), tl = new THREE.TextureLoader();
  const quad = async (src, x, y, w, h, z) => {
    const tex = await tl.loadAsync(src); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: tex, transparent: true, toneMapped: false, depthWrite: false, depthTest: false }));
    m.position.set(x + w / 2, cm.res[1] - (y + h / 2), z); m.renderOrder = z; bg.add(m);
  };
  // demo stage: only yellow + pink. The plate is stretched outwards from its edges so any window shape is filled.
  const pt = await tl.loadAsync('plate_duo.jpg?v=10'); pt.colorSpace = THREE.SRGBColorSpace; pt.anisotropy = 4;
  const PAD = 4000, pgeo = new THREE.PlaneGeometry(2000 + 2 * PAD, 1030 + 2 * PAD), uv = pgeo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) ? 1 + PAD / 2000 : -PAD / 2000, uv.getY(i) ? 1 + PAD / 1030 : -PAD / 1030);
  const pmat = new THREE.MeshBasicMaterial({ map: pt, toneMapped: false, depthWrite: false, depthTest: false });
  const ct = await tl.loadAsync('plate_bg.png?v=10'); ct.colorSpace = THREE.SRGBColorSpace;
  pmat.onBeforeCompile = sh => { sh.uniforms.uClean = { value: ct }; sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D uClean;').replace('#include <map_fragment>', `
      vec2 ins = min(vMapUv, 1.0 - vMapUv) * vec2(2000.0, 1030.0), q = smoothstep(vec2(0.0), vec2(90.0, 24.0), ins);
      vec2 st = clamp(vMapUv, vec2(0.004), vec2(0.996)); vec3 pc = mix(texture2D(uClean, st).rgb, texture2D(map, st).rgb, q.x * q.y);
      diffuseColor.rgb *= pc;`).replace('#include <dithering_fragment>', '#include <dithering_fragment>\ngl_FragColor.rgb += (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0 * 1.6;'); };
  const pmesh = new THREE.Mesh(pgeo, pmat); pmesh.position.set(1000, 515, 0); bg.add(pmesh);
  // amps + mic stand: separate sharp renders (4 px per unit) laid exactly over the plate
  const PROPS = { yellow: [8, 780, 470, 1004, 365], pink: [700, 470, 1230, 1014, 333] };
  await Promise.all(Object.entries(PROPS).map(async ([id, [x0, y0, x1, y1, dx]]) => {
    const tx = await tl.loadAsync(`prop_${id}.jpg?v=11`); tx.colorSpace = THREE.SRGBColorSpace; tx.anisotropy = 4;
    const pmm = new THREE.MeshBasicMaterial({ map: tx, toneMapped: false, depthWrite: false, depthTest: false });
    pmm.onBeforeCompile = sh => { sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>', 'diffuseColor.rgb *= texture2D(map, vMapUv, -0.5).rgb;'); };
    const q = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0), pmm); q.position.set((x0 + x1) / 2 + dx, 1030 - (y0 + y1) / 2, 1); q.renderOrder = 1; bg.add(q);
  }));

  // framing: 2000×1030 units = the Blender camera frame; each doll's frame is slid sideways by DX so the two stand side by side
  const DX = { yellow: 365, pink: 333 }, P0 = cam.projectionMatrix.clone(), cams = dolls.map(() => { const c = cam.clone(); c.matrixAutoUpdate = false; c.matrixWorldAutoUpdate = false; c.matrixWorld.copy(cam.matrixWorld); c.matrixWorldInverse.copy(cam.matrixWorldInverse); return c; });
  function resize() {
    const r = canvas.getBoundingClientRect(), W = Math.max(1, r.width), H = Math.max(1, r.height); renderer.setSize(W, H, false);
    const I = window.__rtInset || { side: 0, bottom: 0 }, Hf = H - I.bottom;      // room left beside / above the cards
    const s = Math.min((W - 2 * I.side) / (I.side ? 1400 : 1420), Hf / 1190), vw = W / s, vh = H / s, cx = 1000, top = 1030 + 80 + (Hf / s - 1190) * .5, bot = top - vh;   // units, y up
    bgCam.left = cx - vw / 2; bgCam.right = cx + vw / 2; bgCam.top = top; bgCam.bottom = bot; bgCam.updateProjectionMatrix();
    dolls.forEach((d, i) => {
      const ax = 2000 / vw, ay = 1030 / vh, ox = (1000 + DX[d.id] - cx) * 2 / vw, oy = (515 - (top + bot) / 2) * 2 / vh;
      const C = new THREE.Matrix4().set(ax, 0, 0, ox, 0, ay, 0, oy, 0, 0, 1, 0, 0, 0, 0, 1);
      cams[i].projectionMatrix.multiplyMatrices(C, P0); cams[i].projectionMatrixInverse.copy(cams[i].projectionMatrix).invert();
    });
  }
  addEventListener('resize', resize); addEventListener('rt-layout', resize); resize();

  let last = performance.now(), fpsN = 0, fpsT = last, fps = 60, slow = 0, fast = 0;
  const prev = dolls.map(() => ({ yaw: 180, A: 180 }));
  const api = { renderer, scenes, bg, bgCam, cam, dolls, Q, G, applyLights, fps: () => fps, dpr: () => dpr, lights };
  let this_cap = 0;                                            // a resolution that proved too slow is not tried again
  let hopT = 0, tick = 0; for (const l of lights) { l.shadow.autoUpdate = false; l.shadow.needsUpdate = true; }
  const scM = new THREE.Matrix4(), rootM = new THREE.Matrix4(), tmpM = new THREE.Matrix4();
  const recLate = () => { const I = window.__demo && window.__demo.IN; return !!I && I.from === 'team' && I.lag > 120; };
  function frame(now) {
    const dt = Math.min(.05, (now - last) / 1000); last = now;
    const P = window.__rtPose || (window.__perf && window.__perf.P) || { yaw: 180, A: 180, bounce: 0, trem: 0 };
    const t = now / 1000;
    // bounce and tremble move the whole rig about the feet (same numbers as the image version), so the yarn swings with them
    // a hop has weight: it springs off, flies, lands and squashes; the volume stays the same (wider when flatter)
    const bn = P.bounce || 0; hopT = bn > .02 ? hopT + dt * 2.4 : 0; const ph = hopT % 1, AIR = .7;
    const up = ph < AIR ? bn * .1 * 4 * (ph / AIR) * (1 - ph / AIR) : 0, gr = ph < AIR ? 0 : Math.sin(Math.PI * (ph - AIR) / (1 - AIR));
    const sz = 1 + bn * (ph < AIR ? .03 * Math.sin(Math.PI * ph / AIR) : -.085 * gr), sx = 1 / Math.sqrt(sz);
    const rock = THREE.MathUtils.degToRad((P.trem || 0) * 3.2 * Math.sin(t * 2 * Math.PI * 8.5) + (P.trem || 0) * 1.2 * Math.sin(t * 2 * Math.PI * 13.1));
    window.__rtNow = { up, sz, rock: rock * 57.2958 };
    tick++; renderer.clear(); renderer.render(bg, bgCam); renderer.clearDepth();
    dolls.forEach((d, i) => {
      const foot = d.rig.heads[0];
      d.rootM.makeTranslation(foot.x, foot.y, foot.z + up).multiply(tmpM.makeRotationY(rock)).multiply(scM.makeScale(sx, sx, sz)).multiply(rootM.makeTranslation(-foot.x, -foot.y, -foot.z));
      d.contact.value = up; d.soften(P.yaw, P.A, rock * 57.2958, dt);
      d.step(prev[i].yaw, prev[i].A, P.yaw, P.A, dt); prev[i].yaw = P.yaw; prev[i].A = P.A;
      d.frames();
      lights[i].shadow.needsUpdate = (tick + i) % 2 === 0;      // shadows: the two dolls take turns, half the work
      renderer.render(scenes[i], cams[i]);
    });
    // keep it fluid: lower the resolution a little when frames get slow, raise it back when there is room
    const ms = performance.now() - now;
    fpsN++; if (now - fpsT > 1000) { fps = fpsN * 1000 / (now - fpsT); fpsN = 0; fpsT = now;
      if (document.hidden || fps < 5) { /* hidden tab: not a speed problem */ }
      else if ((fps < 45 || recLate()) && dpr > .75) { this_cap = dpr - .01; dpr = Math.max(.75, dpr - .25); renderer.setPixelRatio(dpr); resize(); }
      else if (fps > 53 && dpr < dprMax && !(this_cap && dpr + .25 > this_cap)) { fast++; if (fast > 2) { dpr = Math.min(dprMax, dpr + .25); renderer.setPixelRatio(dpr); resize(); fast = 0; } } }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  return api;
}
