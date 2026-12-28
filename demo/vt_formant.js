/* ---- team recogniser (02_formant port, from live_part2.js) ---- */
const VT = {
  KEYS: ['a', 'e', 'i', 'o', 'u', 'eu', 'eo'], HANGUL: ['아', '에', '이', '오', '우', '으', '어'],
  // (F1 μ, σ, F2 μ, σ, F3 μ, σ) Hz — vowel_classifier._REFS
  REFS: {
    female: [[978, 100, 1397, 175, 2600, 260], [548, 100, 2125, 185, 2980, 270], [352, 78, 2787, 250, 3180, 265], [487, 88, 840, 148, 2680, 230],
      [367, 78, 660, 121, 2270, 225], [435, 90, 1404, 217, 2720, 245], [671, 109, 1212, 178, 2640, 235]],
    male: [[831, 88, 1145, 143, 2158, 215], [466, 88, 1743, 152, 2474, 224], [299, 68, 2285, 205, 2639, 220], [414, 78, 689, 121, 2224, 191],
      [312, 68, 541, 100, 1884, 186], [370, 79, 1151, 178, 2258, 203], [570, 95, 994, 146, 2191, 195]] },
  PARAMS: { male: { nf: 5, win: .030, f1: [100, 900], f2: [380, 2800], f3: [1500, 4000] },
    female: { nf: 4, win: .050, f1: [280, 1100], f2: [380, 3200], f3: [1800, 4800] } },
  MAX_BW: [0, 600, 900, 1300], CEIL: 5500, CHUNK: .30, POS: [.25, .5, .75], W_F3: .30,
  VALID: { a: [500, 1300, 800, 1900], e: [250, 800, 1400, 2700], i: [150, 550, 1800, 3400], o: [250, 700, 400, 1200], u: [150, 550, 330, 950], eu: [200, 650, 800, 1900], eo: [350, 900, 700, 1600] },
};
const V = { f1: 0, f2: 0, f3: 0, cur: -1, disp: -1, ema: new Float64Array(7), buf: [], ewm: 0, nf0: 0, type: 'female', user: null, last: 0, big: null, chunk: null, cal: null };
const bark = f => 13 * Math.atan(.00076 * f) + 3.5 * Math.atan((f / 7500) ** 2);
// band-limited resample (windowed sinc) of the last CHUNK seconds to 2 × ceiling
function vtResample(x, sr, fs) {
  const r = sr / fs, n = Math.floor(x.length / r), y = new Float64Array(n), fc = (fs / 2) / sr * .95, W = Math.ceil(4 * r);
  for (let i = 0; i < n; i++) {
    const c = i * r, k0 = Math.max(0, Math.ceil(c - W)), k1 = Math.min(x.length - 1, Math.floor(c + W)); let s = 0;
    for (let k = k0; k <= k1; k++) { const t = k - c, w = .5 + .5 * Math.cos(Math.PI * t / W), a = 2 * Math.PI * fc * t; s += x[k] * w * (t ? Math.sin(a) / (Math.PI * t) : 2 * fc); }
    y[i] = s;
  }
  return y;
}
// Burg's method (as in Praat's "To Formant (burg)")
function vtBurg(x, m) {
  const n = x.length, a = new Float64Array(m + 1), b1 = Float64Array.from(x), b2 = Float64Array.from(x), aa = new Float64Array(m + 1);
  a[0] = 1; let p = 0; for (let j = 0; j < n; j++) p += x[j] * x[j]; if (p <= 0) return null;
  const ef = Float64Array.from(x), eb = Float64Array.from(x);
  for (let i = 1; i <= m; i++) {
    let num = 0, den = 0; for (let j = i; j < n; j++) { num += ef[j] * eb[j - 1]; den += ef[j] * ef[j] + eb[j - 1] * eb[j - 1]; }
    if (den <= 0) return null; const k = -2 * num / den;
    aa.set(a); for (let j = 1; j < i; j++) a[j] = aa[j] + k * aa[i - j]; a[i] = k;
    for (let j = n - 1; j >= i; j--) { const f = ef[j], bb = eb[j - 1]; ef[j] = f + k * bb; eb[j] = bb + k * f; }
  }
  return a;
}
// polynomial roots (Durand–Kerner) of z^m + a1 z^(m-1) + … + am
function vtRoots(a) {
  const m = a.length - 1, re = new Float64Array(m), im = new Float64Array(m);
  for (let i = 0; i < m; i++) { const t = 2 * Math.PI * i / m + .4; re[i] = .9 * Math.cos(t); im[i] = .9 * Math.sin(t); }
  for (let it = 0; it < 200; it++) {
    let moved = 0;
    for (let i = 0; i < m; i++) {
      let pr = 1, pi = 0; for (let j = 1; j <= m; j++) { const r2 = pr * re[i] - pi * im[i] + a[j], i2 = pr * im[i] + pi * re[i]; pr = r2; pi = i2; }
      let dr = 1, di = 0; for (let j = 0; j < m; j++) if (j !== i) { const xr = re[i] - re[j], xi = im[i] - im[j], r2 = dr * xr - di * xi; di = dr * xi + di * xr; dr = r2; }
      const d2 = dr * dr + di * di || 1e-30, qr = (pr * dr + pi * di) / d2, qi = (pi * dr - pr * di) / d2;
      re[i] -= qr; im[i] -= qi; moved = Math.max(moved, Math.abs(qr) + Math.abs(qi));
    }
    if (moved < 1e-10) break;
  }
  return [re, im];
}
function vtFrameFormants(y, fs, center, P) {
  const N = Math.round(2 * P.win * fs), st = Math.round(center * fs - N / 2);
  if (st < 0 || st + N > y.length) return null;
  const x = new Float64Array(N), edge = Math.exp(-12);
  for (let i = 0; i < N; i++) { const u = (i + .5) / N - .5; x[i] = y[st + i] * (Math.exp(-48 * u * u) - edge) / (1 - edge); }
  const a = vtBurg(x, 2 * P.nf); if (!a) return null;
  const [re, im] = vtRoots(a), out = [];
  for (let i = 0; i < re.length; i++) {
    if (im[i] <= 0) continue;
    const r = Math.hypot(re[i], im[i]), f = Math.atan2(im[i], re[i]) * fs / (2 * Math.PI), bw = -Math.log(Math.min(r, .999999)) * fs / Math.PI;
    if (f > 50 && f < fs / 2 - 50) out.push([f, bw]);
  }
  return out.sort((p, q) => p[0] - q[0]);
}
function vtWMedian(v, w) { const o = v.map((x, i) => [x, w[i]]).sort((p, q) => p[0] - q[0]), tot = w.reduce((s, x) => s + x, 0); let c = 0; for (const [x, ww] of o) { c += ww; if (c >= tot / 2) return x; } return o[o.length - 1][0]; }
function vtFormants(chunk, sr, gender) {
  const P = VT.PARAMS[gender], fs = 2 * VT.CEIL;
  let mean = 0; for (const s of chunk) mean += s; mean /= chunk.length;
  const y = vtResample(chunk.map(s => s - mean), sr, fs), al = Math.exp(-2 * Math.PI * 50 / fs);
  for (let i = y.length - 1; i > 0; i--) y[i] -= al * y[i - 1];
  const fv = [[], [], [], []], bv = [[], [], [], []], R = [0, P.f1, P.f2, P.f3];
  for (const pos of VT.POS) {
    const fr = vtFrameFormants(y, fs, VT.CHUNK * pos, P); if (!fr) continue;
    for (let n = 1; n <= 3; n++) { const q = fr[n - 1]; if (q && q[1] > 0 && q[1] < VT.MAX_BW[n] && q[0] >= R[n][0] && q[0] <= R[n][1]) { fv[n].push(q[0]); bv[n].push(q[1]); } }
  }
  if (!fv[1].length || !fv[2].length) return null;
  const pick = n => fv[n].length ? vtWMedian(fv[n], bv[n].map(b => 1 / (b + 1e-6))) : null;
  return { f1: pick(1), f2: pick(2), f3: pick(3), bw1: bv[1].reduce((s, x) => s + x, 0) / bv[1].length };
}
function vtClassify(f1, f2, f3, gender) {
  if (!f1 || !f2 || f1 < 100 || f2 < 200) return [-1, 0];
  const refs = V.user || VT.REFS[gender], b1 = bark(f1), b2 = bark(f2), u3 = f3 && f3 > 1500 && f3 < 4500, b3 = u3 ? bark(f3) : 0;
  let best = -1, bd = 1e9, sd = 1e9;
  refs.forEach(([m1, s1, m2, s2, m3, s3], i) => {
    const bm1 = bark(m1), bm2 = bark(m2), bs1 = Math.max(bark(m1 + s1) - bm1, .05), bs2 = Math.max(bark(m2 + s2) - bm2, .05);
    let d = ((b1 - bm1) / bs1) ** 2 + ((b2 - bm2) / bs2) ** 2;
    if (u3) { const bm3 = bark(m3), bs3 = Math.max(bark(m3 + s3) - bm3, .05); d = (1 - VT.W_F3) * d + VT.W_F3 * ((b3 - bm3) / bs3) ** 2; }
    d = Math.sqrt(d); if (d < bd) { sd = bd; bd = d; best = i; } else if (d < sd) sd = d;
  });
  if (bd > 4) return [-1, 0];
  const EU = 5, EO = 6;
  if ((best === EU || best === EO) && sd - bd < .8) {
    const mid = V.user ? (refs[EU][0] + refs[EO][0]) / 2 : gender === 'female' ? 553 : 470;
    if (f1 > mid + 40) best = EO; else if (f1 < mid - 40) best = EU;
  }
  return [best, .7 * Math.max(0, 1 - bd / 4) + .3 * Math.min(1, (sd - bd) / 1.5)];
}
function vtCalStart() {
  V.cal = { i: 0, buf: VT.KEYS.map(() => []), t: performance.now(), msg: '' }; V.user = null; vtCalShow();
}
function vtCalFeed(fm) {
  const c = V.cal; if (!fm.f3 || !(fm.f1 > 100 && fm.f1 < 1500 && fm.f2 > 200 && fm.f2 < 4000 && fm.f3 > 1000 && fm.f3 < 5000)) return;
  c.buf[c.i].push([fm.f1, fm.f2, fm.f3]);
  if (c.buf[c.i].length >= 8) {
    const med = (a, k) => { const s = a.map(x => x[k]).sort((p, q) => p - q); return s[s.length >> 1]; };
    const [l1, h1, l2, h2] = VT.VALID[VT.KEYS[c.i]], m1 = med(c.buf[c.i], 0), m2 = med(c.buf[c.i], 1);
    if (!(m1 >= l1 && m1 <= h1 && m2 >= l2 && m2 <= h2)) { c.buf[c.i] = []; c.msg = `다시 한 번 (F1≈${m1 | 0}, F2≈${m2 | 0})`; }
    else { c.i++; c.msg = ''; if (c.i >= 7) return vtCalDone(); }
  }
  vtCalShow();
}
function vtCalDone() {
  const SDF = [60, 100, 150];
  V.user = V.cal.buf.map(arr => {
    const r = []; for (let k = 0; k < 3; k++) {
      const s = arr.map(x => x[k]).sort((p, q) => p - q), md = s[s.length >> 1], mu = s.reduce((a, b) => a + b, 0) / s.length;
      const sd = Math.sqrt(s.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(1, s.length - 1)); r.push(md, Math.max(sd, SDF[k]));
    } return r; });
  V.cal = null; vtCalShow(true);
}

