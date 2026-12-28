/* 움찔이 실시간 데모 (노랑이 + 분홍이)
   목소리 → 움직임: 음높이 = 앞뒤 굽힘, 모음 = 360°를 8칸으로 나눈 방향, 길이 = 바운스, 세기 = 좌우 떨림.
   세기·음높이는 이 기기에서 바로 재고(지연 거의 없음), 모음은 팀 인식기(experiments/02_bubble_realtime, WebSocket)가 정한다.
   인식기가 끊기면 브라우저 안의 인식(02_formant 이식)으로 저절로 넘어간다. */
'use strict';
const $ = s => document.querySelector(s);
var clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t, approach = (dt, k) => 1 - Math.exp(-dt * k);
const store = { get: k => { try { return localStorage.getItem('demo.' + k); } catch (_) { return null; } }, set: (k, v) => { try { localStorage.setItem('demo.' + k, v); } catch (_) { } } };

/* 인식기 주소: ?ws=…&key=… → 기억해 두고 주소창에서는 지운다(화면을 비출 때 열쇠가 보이지 않게) */
const QS = new URLSearchParams(location.search);
{ const h = new URLSearchParams(location.hash.slice(1)); for (const k of ['ws', 'key']) if (h.get(k)) QS.set(k, h.get(k)); }      // # 뒤는 웹 서버로 전송되지 않는다
let WS_URL = store.get('ws') || 'ws://localhost:8765', KEY = store.get('key') || '';
if (QS.get('ws')) { WS_URL = QS.get('ws'); KEY = QS.get('key') || ''; store.set('ws', WS_URL); store.set('key', KEY); QS.delete('ws'); QS.delete('key'); history.replaceState(null, '', location.pathname + (QS.size ? '?' + QS : '')); }

const S = { foldSemis: 8, low: 100, backSemis: 6, gate: .06, gain: 1, loud: .7, longS: .8, gapS: .12, speed: 2, homeS: 1.2 };
for (const k of ['gain', 'loud', 'longS', 'speed', 'low']) { const v = parseFloat(store.get(k)); if (v > 0) S[k] = v; }
const VDIR = Object.fromEntries([...'아어오우으이에애'].map((v, i) => [v, i * 45]));
const HANGUL = ['아', '에', '이', '오', '우', '으', '어', '애'];

/* ------------------------------------------------------------ 소리 */
const IN = { mode: 'none', level: 0, f0: 0, vowel: null, voiced: false, from: '', ws: null, frame: null, frameT: -1e9, tries: 0, noise: null };
function yin(x, sr) {
  const W = x.length >> 1, tMin = Math.floor(sr / 650), tMax = Math.min(W - 1, Math.floor(sr / 65)), d = new Float32Array(tMax + 1);
  let run = 0, best = -1, bv = 1;
  for (let t = 1; t <= tMax; t++) { let s = 0; for (let i = 0; i < W; i++) { const v = x[i] - x[i + t]; s += v * v; } d[t] = s; run += s; d[t] = run ? s * t / run : 1; }
  for (let t = tMin; t <= tMax; t++) { if (d[t] < .15) { while (t + 1 <= tMax && d[t + 1] < d[t]) t++; best = t; bv = d[t]; break; } if (d[t] < bv) { bv = d[t]; best = t; } }
  if (best < 0 || bv > .35) return 0;
  const a = d[best - 1], b = d[best], c = d[best + 1] ?? b, den = a - 2 * b + c; return sr / (best + (den ? .5 * (a - c) / den : 0));
}
async function openMic() {
  closeInput();
  const dev = store.get('dev'), ask = d => navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...(d ? { deviceId: { exact: d } } : {}) } });
  if (!navigator.mediaDevices) throw new Error('이 주소에서는 마이크를 쓸 수 없어요 (https 필요)');
  const st = await ask(dev).catch(e => dev ? ask() : Promise.reject(e));
  if (!IN.ctx) { try { IN.ctx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' }); } catch (_) { IN.ctx = new AudioContext(); } }
  await IN.ctx.resume();
  try { IN.node = IN.ctx.createMediaStreamSource(st); } catch (_) { IN.ctx.close(); IN.ctx = new AudioContext(); await IN.ctx.resume(); IN.node = IN.ctx.createMediaStreamSource(st); }
  await listen(IN.node); IN.stream = st;
  st.getAudioTracks()[0].onended = () => { note('마이크가 빠졌어요. 다시 꽂고 시작을 눌러 주세요'); closeInput(); };
  navigator.mediaDevices.enumerateDevices().then(l => { const s = $('#dev'); s.length = 1; for (const d of l) if (d.kind === 'audioinput' && d.deviceId && d.deviceId !== 'default') s.add(new Option(d.label || '마이크', d.deviceId)); s.value = store.get('dev') || ''; });
}
async function listen(node) {                       // node: 마이크 (점검 때는 녹음 파일도 가능)
  const c = IN.ctx; IN.node = node;
  IN.an = c.createAnalyser(); IN.an.fftSize = 2048; node.connect(IN.an); IN.buf = new Float32Array(2048);
  IN.big = c.createAnalyser(); IN.big.fftSize = 16384; node.connect(IN.big); IN.chunk = new Float32Array(16384);
  if (c.sampleRate === 48000) {                     // 팀 인식기는 48 kHz 원본 소리만 받는다
    if (!IN.mod) { await c.audioWorklet.addModule('pcm-up.js'); IN.mod = true; }
    IN.up = new AudioWorkletNode(c, 'pcm-up', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
    IN.up.port.onmessage = e => { const w = IN.ws; if (w && w.readyState === 1 && w.bufferedAmount < 60000) { w.send(e.data.buffer); IN.sent += e.data.length; } };   // 망이 밀리면 버려서 늦어지지 않게
    node.connect(IN.up); const mute = c.createGain(); mute.gain.value = 0; IN.up.connect(mute); mute.connect(c.destination);
  }
  IN.mode = 'live'; V.ema.fill(0); V.disp = -1; V.buf = []; measureNoise(); if (IN.up) openWS();
}
function openWS() {
  clearTimeout(IN.retry); if (IN.ws) { IN.ws.onclose = null; IN.ws.close(); IN.ws = null; }
  let ws; try { ws = new WebSocket(WS_URL + (KEY ? (WS_URL.includes('?') ? '&' : '?') + 'key=' + encodeURIComponent(KEY) : '')); } catch (_) { return; }
  IN.ws = ws; IN.sent = 0; IN.late = 0; ws.onopen = () => { IN.tries = 0; };
  ws.onmessage = e => { let p; try { p = JSON.parse(e.data); } catch (_) { return; } if (p.type !== 'hop') return;
    IN.lag = IN.sent / 48 - (p.hop_index + 1) * 10;                       // 보낸 소리와 답 사이의 밀림(ms). 0.4초 넘게 계속 밀리면 새로 이어서 따라잡는다
    if (IN.lag > 400) { if (!IN.late) IN.late = performance.now(); else if (performance.now() - IN.late > 1500) { IN.tries = 0; openWS(); return; } } else IN.late = 0;
    if (!p.warming_up) { IN.frame = p; IN.frameT = performance.now(); } };
  ws.onclose = () => { IN.ws = null; if (IN.mode === 'live') IN.retry = setTimeout(openWS, Math.min(5000, 700 * ++IN.tries)); };
}
function closeInput() {
  IN.mode = 'none'; clearTimeout(IN.retry); if (IN.ws) { IN.ws.onclose = null; IN.ws.close(); IN.ws = null; }
  if (IN.node) { try { IN.node.disconnect(); } catch (_) { } } if (IN.up) { IN.up.disconnect(); IN.up = null; }
  if (IN.stream) { IN.stream.getTracks().forEach(t => { t.onended = null; t.stop(); }); IN.stream = null; }
  IN.an = null; IN.frame = null; IN.level = 0; IN.f0 = 0; IN.vowel = null; IN.voiced = false;
}
function measureNoise() { IN.noise = { t: performance.now(), v: [] }; }

const DEMO = [   // 자동 시연: [초, 시작 Hz, 끝 Hz, 세기, 시작 모음, 끝 모음]
  [.8], [.7, 200, 200, .42, '아', '아'], [.45], [.7, 200, 200, .42, '오', '오'], [.45], [.7, 200, 200, .42, '으', '으'], [.45], [.7, 200, 200, .42, '이', '이'], [.7],
  [2.4, 200, 120, .42, '아', '아'], [.6], [2.4, 200, 285, .42, '아', '아'], [.8], [2.8, 200, 200, .42, '오', '오'], [.7], [1.5, 200, 205, .92, '아', '아'], [.8], [3, 140, 290, .42, '아', '이'], [1.4]];
const DEMO_LEN = DEMO.reduce((s, r) => s + r[0], 0);
function demoAt(t) { t %= DEMO_LEN; for (const [d, a, b, l, v, w] of DEMO) { if (t < d) return a ? { f0: lerp(a, b, t / d), level: l, vowel: t / d < .5 ? v : w } : { f0: 0, level: 0, vowel: null }; t -= d; } return { f0: 0, level: 0, vowel: null }; }

let lastMicVowel = 0;
function readInput(dt) {
  const now = performance.now();
  if (IN.mode === 'demo') { const d = demoAt(IN.demoT += dt); Object.assign(IN, d); IN.voiced = d.level > 0; IN.from = 'demo'; return; }
  if (IN.mode !== 'live') { IN.level = 0; IN.voiced = false; IN.f0 = 0; IN.vowel = null; IN.from = ''; return; }
  IN.an.getFloatTimeDomainData(IN.buf); const b = IN.buf.subarray(1024); let s = 0; for (const v of b) s += v * v;      // 최근 21 ms 의 세기
  const raw = clamp(Math.sqrt(s / b.length) * 7 * S.gain, 0, 3);
  const n = IN.noise; if (n) { n.v.push(raw); if (now - n.t > 900) { n.v.sort((p, q) => p - q); S.gate = +clamp(n.v[n.v.length * .2 | 0] * 3, .04, .18).toFixed(2); IN.noise = null; syncSliders(); } }
  const f = raw > S.gate * .7 ? yin(IN.buf, IN.ctx.sampleRate) : 0;
  // 한 옥타브 튀는 순간 오류는 무시 (0.08초 넘게 이어지면 받아들임)
  if (f && P.f && P.silentT < .1 && Math.abs(12 * Math.log2(f / P.f)) > 9 && (IN.jump += dt) < .08) IN.f0 = P.f; else { IN.f0 = f; IN.jump = 0; if (f) P.f = f; }
  IN.voiced = raw > S.gate * (P.silentT < .05 ? .7 : 1) && (IN.f0 > 0 || P.silentT < .05);
  // 세기는 '평소 내 목소리'를 0.4 로 놓고 잰다 → 마이크나 거리가 달라도 크게 내면 크게로 잡힌다
  if (IN.voiced && !P.seq) {
    if (!P.lv) { P.lv = clamp(raw, .02, 1); P.lvT = 0; }
    P.lvT += dt; const r = raw / P.lv;
    if (P.lvT < .35) P.lv = Math.max(P.lv, raw * .95);                                   // 첫 소리의 크기를 기준으로
    else if (P.voicedT > .12) P.lv = clamp(lerp(P.lv, raw, approach(dt, r > 1.5 ? .06 : r > .5 ? .35 : .1)), .02, 1.5);
  }
  IN.level = P.lv ? clamp(.4 * raw / P.lv) : clamp(raw);
  const fresh = IN.frame && now - IN.frameT < 400;
  if (fresh) { IN.from = 'team'; IN.vowel = HANGUL.includes(IN.frame.vowel) ? IN.frame.vowel : null; }
  else { IN.from = 'local'; if (now - lastMicVowel > 50) { lastMicVowel = now; IN.vowel = micVowel(); } }
}
function micVowel() {                               // 예비: 브라우저 안 인식 (02_formant)
  if (!IN.voiced) { V.buf.length = 0; for (let i = 0; i < 7; i++) V.ema[i] *= .55; if (V.disp >= 0 && V.ema[V.disp] < .1) V.disp = -1; return V.disp >= 0 ? HANGUL[V.disp] : null; }
  if (IN.f0 > 50 && IN.f0 < 600) { V.ewm = V.ewm ? .94 * V.ewm + .06 * IN.f0 : IN.f0; V.type = V.ewm < 165 ? 'male' : 'female'; }
  IN.big.getFloatTimeDomainData(IN.chunk);
  const fm = vtFormants(Array.from(IN.chunk.subarray(IN.chunk.length - Math.round(VT.CHUNK * IN.ctx.sampleRate))), IN.ctx.sampleRate, V.type); let raw = -1, conf = 0;
  if (fm) {
    V.buf.push([fm.f1, fm.f2, fm.f3]); if (V.buf.length > 3) V.buf.shift();
    const med = k => { const a = V.buf.map(b => b[k]).filter(x => x).sort((p, q) => p - q); return a.length ? a[a.length >> 1] : null; };
    [raw, conf] = vtClassify(med(0), med(1), med(2), V.type);
  }
  if (raw >= 0 && conf > .15) for (let i = 0; i < 7; i++) V.ema[i] = .45 * V.ema[i] + .55 * (i === raw ? conf : (1 - conf) / 6); else for (let i = 0; i < 7; i++) V.ema[i] *= .78;
  let bi = 0; for (let i = 1; i < 7; i++) if (V.ema[i] > V.ema[bi]) bi = i; const be = V.ema[bi];
  if (V.disp < 0) { if (be >= .15) V.disp = bi; } else if (be < .1) V.disp = -1; else if (bi !== V.disp && be >= .35 && be > V.ema[V.disp] * 1.25) V.disp = bi;
  return V.disp >= 0 ? HANGUL[V.disp] : null;
}

/* ------------------------------------------------------------ 움직임 (두 마리가 같이 따라 한다; rt3d.js 가 P 를 읽는다) */
const P = { state: 'back', yaw: 180, A: 180, vA: 0, vY: 0, yawTarget: 180, ATarget: 180, spin: null, ref: 0, lv: 0, lvT: 0, f: 0, voicedT: 0, silentT: 9, vow: null, bounce: 0, trem: 0, seq: null };
window.__rtPose = P;
const ease = t => t * t * (3 - 2 * t);
const runSeq = (steps, done) => { P.seq = { steps, i: 0, t: 0, done }; };
function doStart() { P.state = 'opening'; runSeq([[1.2, 180, 360, 180, 180], [.15, 0, 0, 180, 180], [.55, 0, 0, 180, 125], [.2, 0, 0, 125, 125], [.55, 0, 0, 125, 180]], () => { Object.assign(P, { state: 'perform', yaw: 0, yawTarget: 0, A: 180, ATarget: 180, vA: 0, vY: 0, silentT: 9, ref: 0, lv: 0, vow: null }); IN.demoT = 0; }); ui(); }
function doEnd() { if (P.state !== 'perform') return; P.state = 'closing'; P.spin = null; const y = ((P.yaw % 360) + 540) % 360 - 180; runSeq([[.7, y, 0, P.A, 180], [.55, 0, 0, 180, 125], [.25, 0, 0, 125, 125], [.55, 0, 0, 125, 180], [1.2, 0, 180, 180, 180]], () => { Object.assign(P, { state: 'back', yaw: 180, A: 180, bounce: 0, trem: 0 }); closeInput(); ui(); }); ui(); }
function spring(x, v, to, w, dt) { v += (w * w * (to - x) - 2 * w * v) * dt; return [x + v * dt, v]; }
function semis() { return P.ref && IN.f0 ? 12 * Math.log2(IN.f0 / P.ref) : 0; }
function step(dt) {
  if (P.seq) {
    const q = P.seq, s = q.steps[q.i]; q.t += dt; const u = ease(clamp(q.t / s[0])); P.yaw = lerp(s[1], s[2], u); P.A = lerp(s[3], s[4], u); P.bounce *= .9; P.trem *= .9;
    if (q.t >= s[0]) { q.i++; q.t = 0; if (q.i >= q.steps.length) { P.seq = null; q.done(); } } return;
  }
  if (P.state !== 'perform') return;
  const v = IN.voiced;
  if (v) {
    const onset = P.silentT > S.gapS; if (onset) { if (P.silentT > 6 && P.silentT < 9e9) { P.ref = 0; P.lv = 0; } P.voicedT = 0; P.vow = null; } P.voicedT += dt; P.silentT = 0;      // 6초 넘게 조용했으면 다른 사람일 수 있으니 목소리 기준을 새로 잡는다
    if (IN.f0) { const st = semis(); if (!P.ref) P.ref = clamp(IN.f0, 85, 330); else P.ref *= 2 ** (st / 12 * approach(dt, Math.abs(st) < 3.5 ? .2 : .07)); }   // 평소 목소리 높이를 천천히 배운다
    const w = IN.vowel;
    if (w && w !== P.vow) {
      const to = Math.round((P.yaw - VDIR[w]) / 360) * 360 + VDIR[w], quick = !P.vow || P.voicedT < .45;
      if (quick) { P.spin = Math.abs(to - P.yaw) > 1 ? { from: P.yaw, to, t: 0, d: (.25 + .55 * Math.abs(to - P.yaw) / 180) / S.speed } : null; } else P.spin = null;   // 새 소리 → 휙, 이어 말하기 → 곡선
      P.yawTarget = to; P.vow = w;
    }
    if (IN.f0 && P.ref) { const st = semis(); P.ATarget = st >= 0 ? 180 + 30 * clamp(st / S.backSemis) : 180 - (180 - S.low) * clamp(-st / S.foldSemis); }
  } else {
    P.silentT += dt;
    if (P.silentT > S.homeS) { P.ATarget = 180; if (!P.spin) P.yawTarget = Math.round(P.yaw / 360) * 360; } else if (P.silentT > .3) P.ATarget = lerp(P.ATarget, 180, approach(dt, 1.5));
  }
  if (P.spin) { const s = P.spin; s.t += dt; const u = clamp(s.t / s.d); P.yaw = lerp(s.from, s.to, 1 - (1 - u) ** 3 * (1 + 1.5 * u)); P.vY = 0; if (u >= 1) { P.yaw = s.to; P.spin = null; } }
  else [P.yaw, P.vY] = spring(P.yaw, P.vY, P.yawTarget, 2.2 * S.speed, dt);
  [P.A, P.vA] = spring(P.A, P.vA, P.ATarget, 6.5 * S.speed, dt); P.A = clamp(P.A, 0, 210);
  P.bounce = lerp(P.bounce, v && P.voicedT > S.longS ? 1 : 0, approach(dt, v ? 5 : 8));
  P.trem = lerp(P.trem, v && IN.level > S.loud ? clamp((IN.level - S.loud) / (1 - S.loud) * 1.4 + .35) : 0, approach(dt, 14));
}

/* ------------------------------------------------------------ 화면 */
let noteT = 0;
function note(t) { $('#msg').textContent = t; $('#start').hidden = false; $('#go').hidden = P.state !== 'back'; clearTimeout(noteT); noteT = setTimeout(ui, 5000); }
function ui() { const on = P.state !== 'back'; $('#start').hidden = on; $('#go').hidden = false; $('#msg').textContent = ''; $('#end').hidden = P.state !== 'perform'; }
/* 설명 카드: 원판(위에서 내려다본 모습, 아래쪽이 관객 쪽)과 작은 인형 그림이 실제 자세 P 를 그대로 따라 한다 */
const xy = (deg, r) => { const t = deg * Math.PI / 180; return [120 + Math.sin(t) * r, 120 + Math.cos(t) * r]; }, chips = {};
$('#dial').innerHTML = '<circle cx="120" cy="120" r="94" fill="none" stroke="#2a242c26" stroke-width="2"/><g id="needle"><path d="M120 120L120 186" stroke="#e2225f" stroke-width="7" stroke-linecap="round"/><path d="M107 183L120 200L133 183Z" fill="#e2225f"/><circle cx="120" cy="122" r="30" fill="#f6b21a"/><path d="M89 126a31 33 0 1 1 62 0q-8 4-14 2q-17-5-34 0q-6 2-14-2Z" fill="#a568b4"/><path d="M120 95V122M106 98L101 124M134 98L139 124" stroke="#8b4f9b" stroke-width="2.5" stroke-linecap="round"/><rect x="101" y="132" width="17" height="12" rx="3" fill="#2a242c"/><rect x="122" y="132" width="17" height="12" rx="3" fill="#2a242c"/><path d="M116 136h8" stroke="#2a242c" stroke-width="3"/></g>'
  + Object.entries(VDIR).map(([v, d]) => { const [x, y] = xy(d, 100); return `<g class="d" data-v="${v}"><circle cx="${x}" cy="${y}" r="18"/><text x="${x}" y="${y + 6.8}">${v}</text></g>`; }).join('');
for (const e of document.querySelectorAll('#dial .d')) chips[e.dataset.v] = e;
const needle = $('#needle');
const toy = (id, bend, up, rock, sq) => {                             // 옆에서 본 작은 인형: 다섯 마디가 조금씩 굽는다
  let x = 0, y = -4, t = 0, d = 'M0 -4', hx = 0, hy = 0; for (let i = 0; i < 6; i++) { t += bend / 6 * Math.PI / 180; hx = x; hy = y; x += Math.sin(t) * 6.6; y -= Math.cos(t) * 6.6; d += `L${x.toFixed(1)} ${y.toFixed(1)}`; }
  const r = (t * 180 / Math.PI).toFixed(1);
  $(id).innerHTML = `<g transform="translate(36 ${(60 - up).toFixed(1)}) rotate(${rock.toFixed(1)}) scale(${(1 / Math.sqrt(sq)).toFixed(3)} ${sq.toFixed(3)})"><path d="${d}" fill="none" stroke="#f6b21a" stroke-width="17" stroke-linecap="round" stroke-linejoin="round"/><g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${r})"><path d="M-12 5Q-13-11 0-11Q10-11 9-3L-3-2L-5 7Z" fill="#a568b4"/><rect x="1" y="-1" width="9" height="5" rx="1.5" fill="#2a242c"/></g></g>`;
};
const cards = Object.fromEntries(['mP', 'mV', 'mL', 'mS'].map(k => [k, { el: $('#' + k), i: $('#' + k + ' i'), s: $('#' + k + ' .bar s'), em: $('#' + k + ' .bar em') }]));
function meter(k, txt, w, on, left) { const m = cards[k]; if (m.i.textContent !== txt) m.i.textContent = txt; if (m.s) { m.s.style.width = (w * 100).toFixed(1) + '%'; m.s.style.left = ((left || 0) * 100).toFixed(1) + '%'; } m.el.classList.toggle('on', on); }
/* 자리: 양옆에 카드가 들어가고도 인형이 충분히 크면 양옆, 아니면 아래 */
function layout() {
  const W = innerWidth, H = innerHeight, cw = clamp(W * .165, 236, 320), side = W >= 1100 && H > 520 && Math.min((W - 2 * cw - 36) / 1400, H / 1190) > .76 * H / 1190, b = document.body, clean = b.classList.contains('clean');
  b.classList.toggle('side', side); b.classList.toggle('under', !side); b.style.setProperty('--cw', cw + 'px');
  const under = side ? 0 : Math.ceil($('#info').getBoundingClientRect().height); b.style.setProperty('--under', under + 'px');
  window.__rtInset = clean ? { side: 0, bottom: 0 } : { side: side ? cw + 18 : 0, bottom: under }; dispatchEvent(new Event('rt-layout'));
}
addEventListener('resize', layout); if (document.fonts) document.fonts.ready.then(layout); layout();
let shown = '', holdT = 0;
function hud(now) {
  const v = IN.voiced && P.state === 'perform', st = semis(), el = $('#vowel');
  if (v && IN.vowel) { if (shown !== IN.vowel) el.textContent = shown = IN.vowel; holdT = now; } el.classList.toggle('off', now - holdT > 350);
  const f = v && IN.f0, c = clamp(.5 + st / 20), loud = v && IN.level > S.loud, long = v && P.voicedT > S.longS;
  meter('mP', f ? Math.round(IN.f0) + ' Hz' : '', f ? Math.abs(c - .5) : 0, !!f && Math.abs(st) > 1.5, Math.min(c, .5));
  meter('mV', v && IN.vowel ? `${IN.vowel} ${VDIR[IN.vowel]}°` : '', 0, false);
  meter('mL', v ? P.voicedT.toFixed(1) + '초' : '', v ? clamp(P.voicedT / 3) : 0, long); meter('mS', v ? (loud ? '크게' : IN.level < .25 ? '작게' : '보통') : '', P.state === 'perform' ? IN.level : 0, loud);
  cards.mL.em.style.left = S.longS / 3 * 100 + '%'; cards.mS.em.style.left = S.loud * 100 + '%';
  needle.setAttribute('transform', `rotate(${(-P.yaw).toFixed(1)} 120 120)`); const cur = v && IN.vowel; for (const w in chips) chips[w].classList.toggle('on', w === cur);
  const R = window.__rtNow || { up: 0, sz: 1, rock: 0 }; toy('#fP', 180 - P.A, 0, 0, 1); toy('#fL', 0, R.up * 110, 0, R.sz); toy('#fS', 0, 0, R.rock * 2.2, 1);
  const k = $('#conn'), [t, cl] = IN.from === 'team' ? ['팀 인식기 연결됨', 'ok'] : IN.from === 'local' ? [IN.noise ? '주변 소음 재는 중' : '브라우저 인식 중', 'alt'] : IN.from === 'demo' ? ['자동 시연', 'alt'] : ['마이크 꺼짐', '']; if (k.textContent !== t) { k.textContent = t; k.className = cl; }
}
async function go() {
  if (P.state !== 'back') return; $('#go').disabled = true;
  try { if ($('#src').value === 'demo') { closeInput(); IN.mode = 'demo'; IN.demoT = 0; } else { $('#msg').textContent = '마이크를 허용해 주세요'; await openMic(); } doStart(); }
  catch (e) { console.warn(e); $('#msg').textContent = e.name === 'NotAllowedError' ? '마이크가 막혀 있어요. 주소창의 마이크 버튼에서 허용해 주세요' : e.name === 'NotFoundError' ? '마이크를 찾지 못했어요. 연결을 확인해 주세요' : '마이크를 열지 못했어요: ' + e.message; }
  $('#go').disabled = false;
}
async function toggleDemo() { const demo = IN.mode !== 'demo'; $('#src').value = demo ? 'demo' : 'live'; if (P.state === 'back') return go(); if (demo) { closeInput(); IN.mode = 'demo'; IN.demoT = 0; P.ref = 0; } else { P.ref = 0; try { await openMic(); } catch (e) { note('마이크를 열지 못했어요'); } } }
const SL = [['#sGate', 'gate', v => v.toFixed(2)], ['#sGain', 'gain', v => v.toFixed(1) + '배'], ['#sLoud', 'loud', v => v.toFixed(2)], ['#sLong', 'longS', v => v.toFixed(1) + '초'], ['#sLow', 'low', v => Math.round(180 - v) + '°'], ['#sSpeed', 'speed', v => v.toFixed(1) + '배']];
function syncSliders() { for (const [id, k, f] of SL) { const e = $(id); e.value = S[k]; e.parentNode.querySelector('output').textContent = f(S[k]); } }
for (const [id, k] of SL) $(id).oninput = e => { S[k] = +e.target.value; if (k !== 'gate') store.set(k, S[k]); syncSliders(); }; syncSliders();
const full = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
const panel = o => { $('#panel').hidden = !o; $('#set').setAttribute('aria-expanded', o); };
$('#go').onclick = go; $('#end').onclick = doEnd; $('#fs').onclick = full; $('#set').onclick = () => panel($('#panel').hidden); $('#stage').onclick = () => panel(false);
$('#src').onchange = e => { if (P.state === 'perform' && (e.target.value === 'demo') !== (IN.mode === 'demo')) toggleDemo(); };
$('#dev').onchange = async e => { store.set('dev', e.target.value); if (IN.mode === 'live') try { await openMic(); } catch (_) { note('이 마이크를 열지 못했어요'); } };
$('#ws').value = WS_URL; $('#wsGo').onclick = () => { const u = $('#ws').value.trim(); if (u !== WS_URL) { try { const x = new URL(u); KEY = x.searchParams.get('key') || KEY; x.searchParams.delete('key'); WS_URL = x.href; } catch (_) { return note('인식기 주소를 확인해 주세요'); } store.set('ws', WS_URL); store.set('key', KEY); $('#ws').value = WS_URL; } if (IN.mode === 'live') { IN.tries = 0; openWS(); } };
$('#noise').onclick = measureNoise;
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || /INPUT|SELECT/.test(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); if (P.state === 'back' && !$('#go').disabled) go(); else doEnd(); }
  else if (e.code === 'KeyF') full(); else if (e.code === 'KeyH') { document.body.classList.toggle('clean'); layout(); } else if (e.code === 'KeyD') toggleDemo(); else if (e.code === 'Escape') panel(false);
});
if (navigator.wakeLock) { const lock = () => document.visibilityState === 'visible' && navigator.wakeLock.request('screen').catch(() => { }); lock(); document.addEventListener('visibilitychange', lock); }
window.demoReady = err => { if (err) { $('#msg').textContent = '이 기기에서 3D를 열지 못했어요. 크롬으로 열어 주세요'; return; } $('#msg').textContent = ''; $('#go').disabled = false; };
let last = performance.now();
function frame(now) { let r = Math.min(1, Math.max(0, (now - last) / 1000)); last = now; readInput(r); while (r > 1e-4) { const dt = Math.min(1 / 60, r); r -= dt; step(dt); } hud(now); requestAnimationFrame(frame); }
requestAnimationFrame(frame);
window.__demo = { P, IN, S, go, listen, doStart, doEnd };
