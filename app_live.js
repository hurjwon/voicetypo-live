/* VoiceTypo Live – the Blender (Cycles) renders themselves, driven by the voice.
   Each doll's motor pose was rendered in Blender through its own rig (render_poses.py);
   the page picks / blends the frame that matches the motor position. Korean monophthongs are recognised from formants. */
const $ = s => document.querySelector(s);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
/* ------------------------------------------------------------------ audio features (same as the 2D page) */
const FEAT = [
  ['level', '크기', '#f3c623'], ['pitch', '음높이', '#8bd17c'], ['bright', '밝기(높은 소리)', '#ff5c8a'],
  ['onset', '리듬(소리 시작)', '#ff8a3d'], ['noise', '거칠기(ㅅ·ㅊ·ㅎ)', '#5fc4c0'],
  ['b0', '대역1 저음', '#b3a6ff'], ['b1', '대역2', '#b3a6ff'], ['b2', '대역3', '#b3a6ff'], ['b3', '대역4', '#b3a6ff'], ['b4', '대역5 고음', '#b3a6ff'],
];
const F = Object.fromEntries(FEAT.map(f => [f[0], 0])); F.hz = 0; F.voiced = 0;
const BANDS = [[80, 250], [250, 600], [600, 1500], [1500, 4000], [4000, 10000]];
let ctx, analyser, srcNode, stream, demo, fileEl, tbuf, fbuf, prevSpec, levelHist = [];
const agc = { level: .2, bands: [.1, .1, .1, .1, .1], flux: .1 };
let onsetCooldown = 0, onsetCount = 0;
function ensureCtx() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = ctx.createAnalyser(); analyser.fftSize = 2048; analyser.smoothingTimeConstant = 0;
    tbuf = new Float32Array(analyser.fftSize); fbuf = new Float32Array(analyser.frequencyBinCount); prevSpec = new Float32Array(analyser.frequencyBinCount);
  }
  if (ctx.state === 'suspended') ctx.resume();
}
function stopSource() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (demo) { demo.stop(); demo = null; }
  if (fileEl) { fileEl.pause(); fileEl = null; }
  if (srcNode) { try { srcNode.disconnect(); } catch (e) {} srcNode = null; }
  $('#btnMic').classList.remove('on'); $('#btnMic span').textContent = '마이크 켜기'; $('#btnStop').disabled = true;
}
async function startMic() {
  ensureCtx(); stopSource();
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
  catch (e) { setStatus('마이크를 쓸 수 없어요: ' + (e.name === 'NotAllowedError' ? '권한이 거부됐어요' : e.message)); return; }
  srcNode = ctx.createMediaStreamSource(stream); srcNode.connect(analyser);
  $('#btnMic').classList.add('on'); $('#btnMic span').textContent = '마이크 듣는 중'; $('#btnStop').disabled = false; setStatus('마이크 입력 중');
}
function startFile(f) {
  ensureCtx(); stopSource();
  fileEl = new Audio(URL.createObjectURL(f)); fileEl.loop = true; fileEl.play();
  srcNode = ctx.createMediaElementSource(fileEl); srcNode.connect(analyser); srcNode.connect(ctx.destination);
  $('#btnStop').disabled = false; setStatus('파일: ' + f.name);
}
function setStatus(s) { $('#status').textContent = s; }
function pitchYin(buf, sr) {
  const N = 1024, maxT = Math.floor(sr / 70), minT = Math.floor(sr / 650);
  const d = new Float32Array(maxT + 1);
  for (let tau = minT - 1; tau <= maxT; tau++) { let s = 0; for (let i = 0; i < N; i++) { const x = buf[i] - buf[i + tau]; s += x * x; } d[tau] = s; }
  let run = 0, best = -1, bv = 1;
  for (let tau = minT; tau <= maxT; tau++) {
    run += d[tau]; const c = d[tau] * (tau - minT + 1) / (run || 1);
    if (c < .18) { while (tau + 1 <= maxT && d[tau + 1] < d[tau]) tau++; best = tau; bv = c; break; }
    if (c < bv) { bv = c; best = tau; }
  }
  if (best < 0 || bv > .35) return [0, 0];
  const a = d[best - 1] || d[best], b = d[best], c = d[best + 1] || d[best]; const sh = (a - c) / (2 * (a - 2 * b + c) || 1);
  return [sr / (best + sh), 1 - bv];
}
const env = (cur, target, up, down) => cur + (target - cur) * (target > cur ? up : down);
function analyse(dt) {
  if (!analyser || !srcNode) { for (const k in F) F[k] = env(F[k], 0, .1, .05); return; }
  const sens = +$('#sens').value, gate = +$('#gate').value;
  analyser.getFloatTimeDomainData(tbuf); analyser.getFloatFrequencyData(fbuf);
  const sr = ctx.sampleRate, bin = sr / analyser.fftSize;
  let rms = 0, zc = 0; for (let i = 0; i < tbuf.length; i++) { rms += tbuf[i] * tbuf[i]; if (i && (tbuf[i] > 0) !== (tbuf[i - 1] > 0)) zc++; }
  rms = Math.sqrt(rms / tbuf.length);
  const db = 20 * Math.log10(rms + 1e-9); let lv = clamp((db + 62) / 50) * sens; lv = clamp((lv - gate) / (1 - gate));
  let num = 0, den = 0, flux = 0, lg = 0, ar = 0, cnt = 0; const be = [0, 0, 0, 0, 0];
  for (let i = 2; i < fbuf.length; i++) {
    const f = i * bin; if (f > 11000) break;
    const m = Math.pow(10, fbuf[i] / 20); num += f * m; den += m;
    const df = m - prevSpec[i]; if (df > 0) flux += df; prevSpec[i] = m;
    lg += Math.log(m + 1e-9); ar += m; cnt++;
    for (let b = 0; b < 5; b++) if (f >= BANDS[b][0] && f < BANDS[b][1]) be[b] += m * m;
  }
  const centroid = den > 0 ? num / den : 0, flat = Math.exp(lg / cnt) / (ar / cnt + 1e-12);
  const on = lv > .02;
  F.level = env(F.level, lv, .6, .12);
  for (let b = 0; b < 5; b++) {
    const e = Math.sqrt(be[b]); agc.bands[b] = Math.max(e, agc.bands[b] * .9985, 1e-4);
    F['b' + b] = env(F['b' + b], on ? clamp(Math.pow(e / agc.bands[b], .8) * sens * .9) : 0, .55, .12);
  }
  F.bright = env(F.bright, on ? clamp((Math.log2(Math.max(centroid, 300)) - Math.log2(600)) / (Math.log2(6000) - Math.log2(600))) : 0, .3, .08);
  F.noise = env(F.noise, on ? clamp((flat - .08) / .35 + (zc / tbuf.length - .08) * 3) : 0, .4, .1);
  const [hz, conf] = on ? pitchYin(tbuf, sr) : [0, 0];
  if (hz > 0 && conf > .6) { F.hz = hz; F.voiced = env(F.voiced, 1, .5, .5); F.pitch = env(F.pitch, clamp(Math.log2(hz / 80) / Math.log2(600 / 80)), .35, .35); }
  else { F.voiced = env(F.voiced, 0, .3, .08); F.pitch = env(F.pitch, F.pitch * .985, 1, .02); }
  agc.flux = Math.max(flux, agc.flux * .997, 1e-4);
  const fn = flux / agc.flux; onsetCooldown -= dt;
  if (on && fn > .45 && onsetCooldown <= 0 && lv > .08) { F.onset = 1; onsetCooldown = .12; onsetCount++; onOnset(); }
  else F.onset = env(F.onset, 0, 1, .16);
  levelHist.push(F.level); if (levelHist.length > 240) levelHist.shift();
}

/* demo: sung Korean monophthongs 아 어 오 우 으 이 에 애 – a glottal pulse through three vocal-tract resonances in series,
   one ready-made chain per vowel (IIR resonators), switched on in turn */
function startDemo() {
  ensureCtx(); stopSource();
  const sr = ctx.sampleRate, out = ctx.createGain(); out.gain.value = .9; out.connect(analyser); out.connect(ctx.destination);
  const osc = ctx.createOscillator(); osc.type = 'sawtooth'; osc.start();
  const res = (fc, bw) => { const r = Math.exp(-Math.PI * bw / sr), th = 2 * Math.PI * fc / sr, b0 = (1 - r) * Math.sqrt(1 - 2 * r * Math.cos(2 * th) + r * r);
    return ctx.createIIRFilter([b0], [1, -2 * r * Math.cos(th), r * r]); };
  const gates = VOWELS.map(v => {
    const a = res(v[2], 90), b = res(v[3], 110), c = res(2700, 160), g = ctx.createGain(); g.gain.value = 0;
    osc.connect(a); a.connect(b); b.connect(c); c.connect(g); g.connect(out); return g;
  });
  let t = ctx.currentTime + .1, alive = true, k = 0;
  function schedule() {
    if (!alive) return;
    while (t < ctx.currentTime + 1.5) {
      const g = gates[k % 8].gain, n = 1 + (k % 3 === 2), p = [150, 175, 131, 196][k % 4];
      for (let s = 0; s < n; s++) {
        const d = n === 1 ? .9 : .42;
        osc.frequency.setValueAtTime(p * (1 + .06 * s), t); osc.frequency.linearRampToValueAtTime(p * (1.03 + .06 * s), t + d);
        g.setValueAtTime(0, t); g.linearRampToValueAtTime(3, t + .05); g.setValueAtTime(3, t + d - .07); g.linearRampToValueAtTime(0, t + d);
        t += d + .08;
      }
      t += .45; k++;
    }
    setTimeout(schedule, 300);
  }
  schedule();
  demo = { stop() { alive = false; osc.stop(); out.disconnect(); } }; srcNode = out;
  $('#btnStop').disabled = false; setStatus('데모: 아 어 오 우 으 이 에 애');
}

/* ------------------------------------------------------------------ Korean monophthongs from formants (LPC) */
// [key, letter, F1, F2] adult male averages for standard Korean (ㅔ/ㅐ are close in today's speech)
const VOWELS = [['a', 'ㅏ', 740, 1300], ['eo', 'ㅓ', 580, 1000], ['o', 'ㅗ', 400, 760], ['u', 'ㅜ', 340, 900],
  ['eu', 'ㅡ', 370, 1450], ['i', 'ㅣ', 300, 2200], ['e', 'ㅔ', 450, 1950], ['ae', 'ㅐ', 600, 1800]];
const VOW_COL = ['#f3c623', '#f3c623', '#ff4f8b', '#ff4f8b', '#e8cfa6', '#3fc1b8', '#9ccf3c', '#9ccf3c'];
for (const v of VOWELS) F['v_' + v[0]] = 0;
const V = { f1: 0, f2: 0, cur: -1, cand: -1, n: 0 };
function lpcFormants(buf, sr) {
  const q = Math.max(1, Math.round(sr / 11025)), fs = sr / q, N = Math.floor(1024 / q) * 1;
  const x = new Float64Array(N); let prev = 0;
  for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < q; j++) s += buf[i * q + j]; s /= q; x[i] = s - .94 * prev; prev = s; }
  for (let i = 0; i < N; i++) x[i] *= .54 - .46 * Math.cos(2 * Math.PI * i / (N - 1));
  const P = 14, r = new Float64Array(P + 1);
  for (let k = 0; k <= P; k++) { let s = 0; for (let i = k; i < N; i++) s += x[i] * x[i - k]; r[k] = s; }
  if (r[0] <= 0) return null; r[0] *= 1.0001;
  let a = new Float64Array(P + 1), e = r[0]; a[0] = 1;
  for (let i = 1; i <= P; i++) {
    let acc = r[i]; for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
    const k = -acc / e, na = a.slice(); for (let j = 1; j < i; j++) na[j] = a[j] + k * a[i - j]; na[i] = k; a = na; e *= 1 - k * k;
    if (e <= 0) return null;
  }
  const M = 300, fmax = Math.min(4000, fs / 2), env = new Float64Array(M);
  for (let m = 0; m < M; m++) {
    const w = 2 * Math.PI * (m / M * fmax) / fs; let re = 0, im = 0;
    for (let j = 0; j <= P; j++) { re += a[j] * Math.cos(w * j); im -= a[j] * Math.sin(w * j); }
    env[m] = -Math.log(re * re + im * im + 1e-12);
  }
  const pk = [];
  for (let m = 1; m < M - 1; m++) if (env[m] > env[m - 1] && env[m] >= env[m + 1]) {
    const y0 = env[m - 1], y1 = env[m], y2 = env[m + 1], d = (y0 - y2) / (2 * (y0 - 2 * y1 + y2) || 1);
    pk.push([(m + d) / M * fmax, y1]);
  }
  const p1 = pk.filter(p => p[0] > 220 && p[0] < 1000);
  if (!p1.length) return null;
  // F2 = the strongest resonance above F1 (weak bumps between harmonics are skipped)
  const F1 = p1[0][0], p2 = pk.filter(p => p[0] > F1 + 180 && p[0] < 3000).sort((x, y) => y[1] - x[1]);
  return [F1, p2.length ? p2[0][0] : F1 + 300];
}
function vowelStep() {
  const ok = analyser && srcNode && F.level > .05 && F.voiced > .5;
  let win = -1;
  if (ok) {
    const fm = lpcFormants(tbuf, ctx.sampleRate);
    if (fm) {
      V.f1 = env(V.f1 || fm[0], fm[0], .5, .5); V.f2 = env(V.f2 || fm[1], fm[1], .5, .5);
      const s = F.hz > 260 ? 1.3 : F.hz > 165 ? 1.15 : 1;          // children / women have higher formants
      let best = 1e9;
      VOWELS.forEach((v, i) => { const d = (Math.log(V.f1 / (v[2] * s))) ** 2 * 1.4 + (Math.log(V.f2 / (v[3] * s))) ** 2; if (d < best) { best = d; win = i; } });
      if (best > .25) win = -1;
    }
  }
  // a vowel has to hold for ~4 frames before it counts (consonant transitions are ignored)
  if (win === V.cand) V.n++; else { V.cand = win; V.n = 0; }
  if (V.n >= 3 || win < 0 && !ok) V.cur = ok ? V.cand : -1;
  VOWELS.forEach((v, i) => F['v_' + v[0]] = env(F['v_' + v[0]], i === V.cur ? 1 : 0, .5, .12));
}

/* ------------------------------------------------------------------ mapping */
let dolls = [];
const MOTIONS = [['bend', '허리 접기'], ['bounce', '통통 뛰기'], ['tilt', '고개 숙이기'], ['neck', '목 늘이기'], ['vibe', '진동']];
const MNAME = Object.fromEntries(MOTIONS);
const OWN = { yellow: 'bend', green: 'bounce', pink: 'tilt', beige: 'vibe', teal: 'neck' };
const MOTOR = { bend: { max: .38, speed: 4.5 }, tilt: { max: .32, speed: 7 }, neck: { max: .24 }, bounce: { h: .3 }, vibe: { amp: .035 } };
let turn = 0, keyDoll = -1;
function onOnset() { turn = (turn + 1) % 5; }
const histAt = s => levelHist[Math.max(0, levelHist.length - 1 - Math.round(s * 60))] || 0;
const own = i => MNAME[OWN[dolls[i].id]];
const vs = k => F['v_' + k] * clamp(.45 + F.level);
const ALL_FEAT = () => FEAT.concat(VOWELS.map((v, i) => ['v_' + v[0], '모음 ' + v[1], VOW_COL[i]]));
const MODES = [
  { id: 'vowel', row: ['ㅏ ㅓ', 'ㅔ ㅐ', 'ㅗ ㅜ', 'ㅡ', 'ㅣ'], name: '단모음 8개', desc: '우리말 단모음 8개(ㅏ ㅓ ㅗ ㅜ ㅡ ㅣ ㅔ ㅐ)를 알아듣고 맡은 인형이 움직여요. ㅏ는 노랑이 오른쪽, ㅓ는 왼쪽으로 허리를 크게 접어요(소리가 이어지는 동안 매달려 있다가 멈추면 튕겨 올라와요). ㅔ는 초록이 작게, ㅐ는 크게 뛰어요. ㅗ는 분홍이 왼쪽, ㅜ는 오른쪽으로 크게 숙여 포니테일을 쏟아요. ㅡ는 베이지가 떨고, ㅣ는 청록이 목을 늘여요',
    map: () => [
      { d: Math.max(vs('a'), vs('eo')), dir: F.v_a >= F.v_eo ? 1 : -1, tag: 'ㅏ ㅓ → 허리' },
      { d: Math.max(vs('ae'), vs('e') * .6), tag: 'ㅔ ㅐ → 뛰기' },
      { d: Math.max(vs('o'), vs('u')), dir: F.v_o >= F.v_u ? -1 : 1, tag: 'ㅗ ㅜ → 고개' },
      { d: vs('eu'), tag: 'ㅡ → 진동' }, { d: vs('i'), tag: 'ㅣ → 목' }] },
  { id: 'motion', row: ['허리', '뛰기', '고개', '진동', '목'], name: '모터 5종 · 소리 크기', desc: '"아~" 하면 인형마다 안에 넣을 모터 하나씩이 움직여요: 노랑은 허리를 크게 접고, 초록은 뛰고, 분홍은 크게 숙이고, 베이지는 떨고, 청록은 목을 늘여요. 털실은 블렌더에서 한 올씩 중력과 관성으로 계산했어요',
    map: () => dolls.map((_, i) => ({ d: F.level, tag: own(i) })) },
  { id: 'feature', row: ['음높이', '리듬', '크기', '거칠기', '밝기'], name: '음성 요소 5개 = 다섯 마리', desc: '노랑은 음높이(낮으면 왼쪽, 높으면 오른쪽으로 허리를 굽혀요), 초록은 리듬에 맞춰 뛰고, 분홍은 크기만큼 고개를 갸웃, 베이지는 거칠기만큼 떨고, 청록은 밝기만큼 목을 늘여요',
    map: () => [{ d: F.level > .04 ? Math.max(.35, F.level) * F.voiced : 0, dir: (F.pitch - .42) * 3, tag: '음높이 → 허리' }, { d: Math.max(F.onset, F.level * .45), tag: '리듬 → 뛰기' },
      { d: F.level, tag: '크기 → 고개' }, { d: F.noise, tag: '거칠기 → 진동' }, { d: F.level > .04 ? F.bright : 0, tag: '밝기 → 목' }] },
  { id: 'bands', row: ['저음', '중저음', '중음', '중고음', '고음'], name: '주파수 5대역 = 다섯 마리', desc: '왼쪽이 낮은 소리, 오른쪽이 높은 소리. 이퀄라이저처럼 맡은 대역에서만 움직여요',
    map: () => dolls.map((_, i) => ({ d: F['b' + i], tag: ['저음', '중저음', '중음', '중고음', '고음'][i] + ' · ' + own(i) })) },
  { id: 'keys', row: ['낮은음', '', '', '', '높은음'], name: '음높이 건반', desc: '목소리 높이에 해당하는 한 마리만 움직여요. 낮게 "아~" 하면 왼쪽, 높게 하면 오른쪽',
    map: () => { const k = F.voiced > .4 && F.level > .05 ? Math.min(4, Math.floor(F.pitch * 5)) : -1; if (k >= 0) keyDoll = k; return dolls.map((_, i) => ({ d: i === keyDoll ? F.level : 0, tag: (i + 1) + '구간 · ' + own(i), dim: keyDoll >= 0 && i !== keyDoll })); } },
  { id: 'wave', row: ['0초', '+.15', '+.30', '+.45', '+.60'], name: '파도 · 돌림노래', desc: '소리가 왼쪽부터 오른쪽으로 0.15초씩 늦게 전해져요',
    map: () => dolls.map((_, i) => ({ d: histAt(i * .15), tag: (i ? '+' + (i * .15).toFixed(2) + '초 · ' : '지금 · ') + own(i) })) },
  { id: 'turn', row: ['1', '2', '3', '4', '5'], name: '차례로 말하기', desc: '소리가 새로 시작될 때마다(음절마다) 다음 인형이 이어받아요',
    map: () => dolls.map((_, i) => ({ d: i === turn ? F.level : 0, tag: (i === turn ? '말하는 중 · ' : '') + own(i), dim: i !== turn })) },
  { id: 'custom', row: ['직접', '직접', '직접', '직접', '직접'], name: '직접 고르기', desc: '인형마다 소리 요소(모음 포함)를 직접 짝지어 봐요. 움직임은 인형 안에 넣을 모터 그대로예요', map: null },
];
let mode = MODES[0];
const custom = [['v_a', 'bend'], ['v_ae', 'bounce'], ['v_o', 'tilt'], ['v_eu', 'vibe'], ['v_i', 'neck']];

/* ------------------------------------------------------------------ motors (same physics as before) → Blender-rendered frames */
function newState() { return { A: 0, th: 0, thv: 0, ph: 0, phv: 0, ne: 0, nev: 0, lift: 0, liftv: 0, sq: 1, sqv: 0, vx: 0, vr: 0, dir: 1, lastOn: 0, dim: 0 }; }
function servo(x, v, target, k, c, vmax, dt) { const a = k * (target - x) - c * v; v = clamp(v + a * dt, -vmax, vmax); return [x + v * dt, v]; }
const spring = (x, v, target, k, c, dt) => { const a = k * (target - x) - c * v; v += a * dt; return [x + v * dt, v]; };
const G = 9.8 * 2.8 / .3;
function stepMotor(d, item, dt) {
  const m = d.m, amt = +$('#amt').value, drive = clamp(item.d), motion = d.motion;
  m.A = env(m.A, drive, .55, .14);
  const A = Math.min(1.2, m.A * amt);
  if (onsetCount !== m.lastOn) { m.lastOn = onsetCount; m.dir = -m.dir; }
  const dir = item.dir !== undefined ? clamp(item.dir, -1, 1) : m.dir, on = k => motion === k;
  [m.th, m.thv] = servo(m.th, m.thv, on('bend') ? dir * A * MOTOR.bend.max : 0, 160, 15, MOTOR.bend.speed, dt);
  [m.ph, m.phv] = servo(m.ph, m.phv, on('tilt') ? dir * A * MOTOR.tilt.max : 0, 220, 16, MOTOR.tilt.speed, dt);
  [m.ne, m.nev] = servo(m.ne, m.nev, on('neck') ? A * MOTOR.neck.max : 0, 260, 14, 3, dt);
  if (m.lift > 0 || m.liftv > 0) {
    m.liftv -= G * dt; m.lift += m.liftv * dt;
    if (m.lift <= 0) { m.lift = 0; m.sqv += m.liftv * .07; m.liftv = 0; m.rest = .14; }
  } else if ((m.rest = (m.rest || 0) - dt) <= 0 && on('bounce') && A > .1) m.liftv = Math.sqrt(2 * G * MOTOR.bounce.h * Math.min(1.2, A));
  [m.sq, m.sqv] = spring(m.sq, m.sqv, 1, 420, 11, dt);
  const va = on('vibe') ? A * MOTOR.vibe.amp : 0, tn = performance.now();
  m.vx = va * (Math.sin(tn * .113) + .5 * Math.sin(tn * .071)); m.vr = va * .25 * Math.sin(tn * .097);
  m.dim = env(m.dim, item.dim ? 1 : 0, .15, .15);
}
const PX = 1030 / (2 * 15 * Math.tan(18.716 / 2 * Math.PI / 180));   // render pixels per Blender unit at the dolls' depth
// the doll's own motor picks the Blender frame; motors it does not have are shown by moving the whole frame (as the doll would on a turntable)
/* gesture clip rendered in Blender (fold over, hang, snap back + shake, yarn simulated):
   a loud enough sound starts it, it keeps hanging (gentle bob) while the sound lasts, and springs back when it stops */
function showClip(d, item, dt) {
  const m = d.m, P = d.meta, mk = P.marks, c = d.clip || (d.clip = { st: 'rest', fr: 0, t: 0, side: 1 });
  const A = Math.min(1.2, m.A * +$('#amt').value);
  if (c.st === 'rest') { c.fr = 0; if (A > .3) { c.st = 'down'; c.fr = mk.down[0]; const dir = item.dir !== undefined ? item.dir : m.dir; c.side = dir >= 0 ? 1 : -1; } }
  else if (c.st === 'down') { c.fr += dt * P.fps; if (c.fr >= mk.down[1]) { c.st = 'hold'; c.t = 0; } }
  else if (c.st === 'hold') { c.t += dt * P.fps; const L = mk.hold[1] - mk.hold[0] - 1, k = c.t % (2 * L); c.fr = mk.hold[0] + (k < L ? k : 2 * L - k); if (A < .18 && c.t > 4) { c.st = 'up'; c.fr = mk.up[0]; } }
  else if (c.st === 'up') { c.fr += dt * P.fps; if (c.fr >= mk.end - 1) { c.st = 'rest'; c.fr = 0; } }
  const i = Math.min(d.frames.length - 1, Math.floor(c.fr));
  if (d.lo !== i) { d.imgA.src = d.frames[i].src; d.lo = i; }
  const mirror = c.side !== P.side;   // the other direction is the same clip seen in a mirror
  d.box.style.transformOrigin = `${(P.axis / P.w * 100).toFixed(2)}% 100%`;
  d.box.style.transform = mirror ? 'scaleX(-1)' : '';
  d.box.style.filter = m.dim > .02 ? `brightness(${(1 - .45 * m.dim).toFixed(3)})` : '';
}
function show(d, item, dt) {
  if (d.meta.marks) return item && showClip(d, item, dt);
  const m = d.m, P = d.meta, vals = P.values, n = vals.length;
  let v = 0, extraX = 0, rot = 0, extraUp = 0;
  if (d.id === 'yellow') v = -m.th; else if (d.id === 'pink') v = -m.ph; else if (d.id === 'teal') v = m.ne; else if (d.id === 'green') v = m.lift;
  // motors of other dolls (custom mode) approximated by moving the image
  const still = n === 1;   // only one picture: every motor, the doll's own included, moves the picture as a whole
  if (d.id !== 'green' || still) extraUp = m.lift + (d.id === 'teal' && still ? m.ne * .5 : 0);
  if (d.id !== 'yellow' || still) rot += m.th * .5; if (d.id !== 'pink' || still) rot += m.ph * .3;
  rot += m.vx * .7 + m.vr;   // vibration motor: the doll wobbles on its feet, which stay fixed to the board in the amp
  let lo = 0, f = 0;
  if (n > 1) {
    const t = clamp((v - vals[0]) / (vals[n - 1] - vals[0]), 0, 1) * (n - 1); lo = Math.min(n - 2, Math.floor(t)); f = t - lo;
    if (d.id === 'green') { f = 0; extraUp += v - vals[lo]; }   // lifter: nearest rendered height + the rest as a plain lift
  }
  const A = d.imgA, B = d.imgB; if (!d.frames.length) return;
  if (d.lo !== lo) { A.src = d.frames[lo].src; B.src = d.frames[Math.min(n - 1, lo + 1)].src; d.lo = lo; }
  B.style.opacity = f.toFixed(3);
  const s = d.box.clientHeight / P.h;   // screen px per render px
  d.box.style.transformOrigin = `50% ${((P.foot || P.h) / P.h * 100).toFixed(2)}%`;
  d.box.style.transform = `translate(0px, ${(-(extraUp) * PX * s).toFixed(1)}px) rotate(${(-rot).toFixed(4)}rad) scale(${(1 / Math.sqrt(m.sq)).toFixed(4)}, ${m.sq.toFixed(4)})`;
  d.box.style.filter = m.dim > .02 ? `brightness(${(1 - .45 * m.dim).toFixed(3)})` : '';
}

/* ------------------------------------------------------------------ UI */
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function setMode(m) {
  mode = m; [...$('#modes').children].forEach((c, i) => c.classList.toggle('on', MODES[i] === m));
  $('#custom').hidden = m.id !== 'custom'; $('#modeDesc').textContent = m.desc;
}
function buildUI() {
  $('#modes').innerHTML = MODES.map(m => `<button class="mode" id="mode_${m.id}"><b>${esc(m.name)}</b><div class="row">${m.row.map((r, i) => `<span style="--dc:${dolls[i].color}">${esc(r) || '·'}</span>`).join('')}</div></button>`).join('');
  [...$('#modes').children].forEach((b, i) => b.onclick = () => setMode(MODES[i]));
  setMode(mode);
  const AF = ALL_FEAT();
  $('#customTable').innerHTML = '<tr><td></td><td>소리 요소</td><td>움직임(모터)</td></tr>' + dolls.map((d, i) => `<tr><td><span class="dot" style="background:${d.color}"></span>${esc(d.name)}</td><td><select id="cin_${i}">${AF.map(f => `<option value="${f[0]}">${esc(f[1])}</option>`).join('')}</select></td><td>${esc(MNAME[d.motion])}</td></tr>`).join('');
  dolls.forEach((d, i) => { const a = $('#cin_' + i); a.value = custom[i][0]; a.onchange = () => custom[i][0] = a.value; });
  const MF = [['level', '크기'], ['pitch', '음높이'], ['bright', '밝기(높은 소리)'], ['onset', '리듬(소리 시작)'], ['noise', '거칠기(ㅅ·ㅊ·ㅎ)']];
  $('#meters').innerHTML = `<div class="vowels" id="vowels">${VOWELS.map((v, i) => `<span id="vw_${v[0]}" style="--vc:${VOW_COL[i]}">${v[1]}</span>`).join('')}</div><div class="sep"></div>`
    + MF.map((f, k) => `<span>${esc(f[1])}</span><div class="bar"><i id="m_${f[0]}" style="background:${dolls[k].color}"></i></div><span class="v" id="v_${f[0]}"></span>`).join('');
  $('#labels').innerHTML = dolls.map((d, i) => `<div class="tag" id="tag_${i}" style="--dc:${d.color};left:${((d.meta.x + d.meta.w / 2) / 20).toFixed(2)}%"><span class="c"><i></i></span><span class="t"></span></div>`).join('');
  dolls.forEach((d, i) => d.tagEl = $('#tag_' + i));
  for (const id of ['sens', 'amt', 'gate']) { const e = $('#' + id), v = $('#' + id + 'V'); const u = () => v.textContent = (+e.value).toFixed(2); e.oninput = u; u(); }
  $('#showMap').onchange = e => $('#labels').classList.toggle('off', !e.target.checked);
  $('#btnMic').onclick = () => stream ? stopSource() : startMic();
  $('#btnDemo').onclick = startDemo; $('#btnStop').onclick = () => { stopSource(); setStatus('입력 대기'); };
  $('#file').onchange = e => e.target.files[0] && startFile(e.target.files[0]);
}
const sp = $('#spec'), sx = sp.getContext('2d');
function drawSpec() {
  const r = sp.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  if (sp.width !== Math.round(r.width * dpr)) { sp.width = Math.round(r.width * dpr); sp.height = Math.round(r.height * dpr); }
  const W = sp.width, H = sp.height, f0 = 60, f1 = 11000, X = f => Math.log(f / f0) / Math.log(f1 / f0) * W;
  sx.clearRect(0, 0, W, H);
  BANDS.forEach((b, i) => { sx.fillStyle = dolls[i].color; sx.globalAlpha = .1 + .35 * F['b' + i]; sx.fillRect(X(b[0]), 0, X(b[1]) - X(b[0]), H); });
  sx.globalAlpha = 1;
  if (analyser && srcNode) {
    const bin = ctx.sampleRate / analyser.fftSize; sx.beginPath(); sx.moveTo(0, H);
    for (let x = 0; x < W; x += 2 * dpr) { const f = f0 * Math.pow(f1 / f0, x / W), v = clamp((fbuf[Math.round(f / bin)] + 100) / 70); sx.lineTo(x, H - v * H * .92); }
    sx.lineTo(W, H); sx.closePath(); sx.fillStyle = 'rgba(244,238,242,.82)'; sx.fill();
    if (V.cur >= 0) for (const fq of [V.f1, V.f2]) { sx.fillStyle = '#ffd35c'; sx.fillRect(X(fq) - dpr, 0, 2 * dpr, H); }
  }
  sx.fillStyle = 'rgba(244,238,242,.55)'; sx.font = `${11 * dpr}px "Noto Sans KR", sans-serif`; sx.textBaseline = 'top';
  [[100, '100Hz'], [500, '500'], [1000, '1k'], [4000, '4k'], [10000, '10k']].forEach(([f, s]) => sx.fillText(s, X(f) + 4 * dpr, 5 * dpr));
}
function updateMeters() {
  for (const f of ['level', 'pitch', 'bright', 'onset', 'noise']) {
    $('#m_' + f).style.width = (F[f] * 100).toFixed(1) + '%';
    $('#v_' + f).textContent = f === 'pitch' ? (F.voiced > .4 ? Math.round(F.hz) + ' Hz' : '–') : F[f].toFixed(2);
  }
  VOWELS.forEach(v => $('#vw_' + v[0]).style.setProperty('--on', F['v_' + v[0]].toFixed(2)));
  $('#vowelNow').textContent = V.cur >= 0 ? VOWELS[V.cur][1] : '';
}

/* ------------------------------------------------------------------ loop */
let last = performance.now();
function frame(now) {
  const dt = Math.min(1 / 30, (now - last) / 1000); last = now;
  analyse(dt); vowelStep();
  const items = mode.id === 'custom' ? custom.map(([f]) => ({ d: F[f], tag: ALL_FEAT().find(x => x[0] === f)[1] + ' → ' + '' })) : mode.map();
  dolls.forEach((d, i) => {
    if (mode.id === 'custom') items[i].tag += MNAME[d.motion];
    stepMotor(d, items[i], dt); show(d, items[i], dt);
    if (d.tagEl) { d.tagEl.querySelector('.t').textContent = items[i].tag; d.tagEl.querySelector('i').style.height = (clamp(items[i].d) * 100).toFixed(0) + '%'; d.tagEl.classList.toggle('dim', d.m.dim > .5); }
  });
  updateMeters(); drawSpec(); $('#live').classList.toggle('on', !!srcNode);
  requestAnimationFrame(frame);
}
const loadImg = src => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error(src)); i.src = src; });
(async function init() {
  try {
    const L = await (await fetch('assets/layers.json')).json(), stageEl = $('#dolls');
    for (const lay of L.dolls) {
      // pose frames rendered through the rig; until they are finished, the doll's still from the Blender band render stands in
      let base = `anim/${lay.id}/`, r = await fetch(base + 'meta.json', { cache: 'no-store' });
      if (!r.ok) { base = `poses/${lay.id}/`; r = await fetch(base + 'meta.json', { cache: 'no-store' }); }
      if (!r.ok) { base = `poses_tmp/${lay.id}/`; r = await fetch(base + 'meta.json', { cache: 'no-store' }); }
      const meta = await r.json();
      const frames = await Promise.all(meta.frames.map(f => loadImg(base + f)));
      const box = document.createElement('div'); box.className = 'doll';
      Object.assign(box.style, { left: meta.x / 20 + '%', top: meta.y / 10.3 + '%', width: meta.w / 20 + '%', height: meta.h / 10.3 + '%' });
      box.innerHTML = meta.marks ? '<img alt="">' : '<img alt=""><img alt="">'; stageEl.appendChild(box);
      const [imgA, imgB = imgA] = box.querySelectorAll('img');
      const d = { id: lay.id, name: lay.name, color: lay.color, meta, frames, box, imgA, imgB, lo: -1, m: newState(), motion: OWN[lay.id] };
      dolls.push(d); show(d);
      $('#loading').textContent = `무대 준비 중… ${dolls.length}/5`;
    }
    window.__dolls = dolls; window.__F = F; window.__V = V;
    window.__dbg = { get ctx() { return ctx; }, get analyser() { return analyser; }, setSrc: n => { srcNode = n; }, stopSource, setStatus };
    buildUI(); requestAnimationFrame(frame); $('#loading').classList.add('gone');
  } catch (e) { $('#loading').textContent = '불러오기 실패: ' + e.message; console.error(e); }
})();
