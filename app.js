// SwingLab Web — iPhone の Safari で動くゴルフスイング解析
// 骨格検出は MediaPipe Pose Landmarker（端末内で実行、外部送信なし）
// 局面検出と指標計算は SwingLab（iOS 版）のロジックを移植
import { FilesetResolver, PoseLandmarker } from './vision_bundle.mjs';
import * as Putt from './putt.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
let toastTimer;
function toast(msg, ms = 2600) {
  const t = $('#toast'); t.textContent = msg; t.style.display = 'block';
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.style.display = 'none', ms);
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ---------- 関節定義 ----------
const J = ['nose', 'leftEye', 'rightEye', 'leftEar', 'rightEar', 'neck', 'leftShoulder', 'rightShoulder', 'leftElbow', 'rightElbow', 'leftWrist', 'rightWrist', 'root', 'leftHip', 'rightHip', 'leftKnee', 'rightKnee', 'leftAnkle', 'rightAnkle'];
const JI = Object.fromEntries(J.map((n, i) => [n, i]));
const MP = [0, 2, 5, 7, 8, null, 11, 12, 13, 14, 15, 16, null, 23, 24, 25, 26, 27, 28];
const BONES = [['leftShoulder', 'rightShoulder'], ['leftShoulder', 'leftElbow'], ['leftElbow', 'leftWrist'], ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'], ['leftShoulder', 'leftHip'], ['rightShoulder', 'rightHip'], ['leftHip', 'rightHip'], ['leftHip', 'leftKnee'], ['leftKnee', 'leftAnkle'], ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle'], ['neck', 'nose']];
const PHASES = ['address', 'top', 'impact', 'finish'];
const PHASE_LABEL = { address: 'アドレス', top: 'トップ', impact: 'インパクト', finish: 'フィニッシュ' };
const VIS_MIN = 0.3;

// ---------- 保存（IndexedDB、使えなければメモリ） ----------
const Store = {
  db: null, mem: { swings: new Map(), videos: new Map() }, persistent: false,
  async open() {
    try {
      this.db = await new Promise((res, rej) => {
        const rq = indexedDB.open('swinglab', 1);
        rq.onupgradeneeded = () => { rq.result.createObjectStore('swings', { keyPath: 'id' }); rq.result.createObjectStore('videos', { keyPath: 'id' }); };
        rq.onsuccess = () => res(rq.result); rq.onerror = () => rej(rq.error);
      });
      this.persistent = true;
    } catch (e) { this.db = null; this.persistent = false; }
  },
  tx(store, mode, fn) {
    return new Promise((res, rej) => {
      const t = this.db.transaction(store, mode); const s = t.objectStore(store); const r = fn(s);
      t.oncomplete = () => res(r && r.result); t.onerror = () => rej(t.error); t.onabort = () => rej(t.error);
    });
  },
  async all() {
    if (!this.db) return [...this.mem.swings.values()];
    return (await this.tx('swings', 'readonly', s => s.getAll())) || [];
  },
  async put(rec) { if (!this.db) { this.mem.swings.set(rec.id, rec); return; } await this.tx('swings', 'readwrite', s => s.put(rec)); },
  async putVideo(id, blob) { if (!this.db) { this.mem.videos.set(id, blob); return; } await this.tx('videos', 'readwrite', s => s.put({ id, blob })); },
  async video(id) { if (!this.db) return this.mem.videos.get(id); const r = await this.tx('videos', 'readonly', s => s.get(id)); return r && r.blob; },
  async remove(id) {
    if (!this.db) { this.mem.swings.delete(id); this.mem.videos.delete(id); return; }
    await this.tx('swings', 'readwrite', s => s.delete(id)); await this.tx('videos', 'readwrite', s => s.delete(id));
  },
};

// ---------- 骨格検出モデル ----------
const models = {};
async function getModel(kind) {
  if (models[kind]) return models[kind];
  const fileset = await FilesetResolver.forVisionTasks(new URL('./wasm', import.meta.url).href);
  const buf = new Uint8Array(await (await fetch(new URL(kind === 'lite' ? './pose_lite.bin' : './pose_full.bin', import.meta.url))).arrayBuffer());
  const make = delegate => PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetBuffer: buf, delegate }, runningMode: 'VIDEO', numPoses: 2, minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
  try { models[kind] = await make('GPU'); } catch (e) { models[kind] = await make('CPU'); }
  return models[kind];
}
let mpTs = 1; // detectForVideo のタイムスタンプは単調増加が必要

function convertPose(list) {
  if (!list || !list.length) return null;
  let best = null, bestArea = -1;
  for (const L of list) {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const p of L) { if ((p.visibility ?? 1) < VIS_MIN) continue; x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    const a = (x1 - x0) * (y1 - y0);
    if (a > bestArea) { bestArea = a; best = L; }
  }
  const out = MP.map(i => {
    if (i == null) return null;
    const p = best[i]; const c = p.visibility ?? 1;
    return c < VIS_MIN ? null : [+p.x.toFixed(4), +p.y.toFixed(4), +c.toFixed(2)];
  });
  const mid = (a, b) => out[a] && out[b] ? [+((out[a][0] + out[b][0]) / 2).toFixed(4), +((out[a][1] + out[b][1]) / 2).toFixed(4), Math.min(out[a][2], out[b][2])] : null;
  out[JI.neck] = mid(JI.leftShoulder, JI.rightShoulder);
  out[JI.root] = mid(JI.leftHip, JI.rightHip);
  return out;
}

function seek(v, t) {
  return new Promise(res => {
    let done = false;
    const fin = () => { if (done) return; done = true; v.removeEventListener('seeked', onSeek); res(); };
    const onSeek = () => {
      if (v.requestVideoFrameCallback) { v.requestVideoFrameCallback(() => fin()); setTimeout(fin, 120); } else fin();
    };
    v.addEventListener('seeked', onSeek);
    setTimeout(fin, 4000);
    v.currentTime = t;
  });
}
// seek と同じだが、実際に表示されたコマの時刻（requestVideoFrameCallback の mediaTime）を返す。使えなければ null
function seekFrame(v, t) {
  return new Promise(res => {
    let done = false, mt = null;
    const fin = () => { if (done) return; done = true; v.removeEventListener('seeked', onSeek); res(mt); };
    const onSeek = () => {
      if (v.requestVideoFrameCallback) { v.requestVideoFrameCallback((now, meta) => { mt = meta && Number.isFinite(meta.mediaTime) ? meta.mediaTime : null; fin(); }); setTimeout(fin, 150); } else fin();
    };
    v.addEventListener('seeked', onSeek);
    setTimeout(fin, 4000);
    v.currentTime = t;
  });
}
function waitMeta(v) {
  return new Promise((res, rej) => {
    if (v.readyState >= 2) return res();
    const ok = () => { cleanup(); res(); }, ng = () => { cleanup(); rej(new Error('この動画を読み込めませんでした')); };
    const cleanup = () => { v.removeEventListener('loadeddata', ok); v.removeEventListener('error', ng); };
    v.addEventListener('loadeddata', ok); v.addEventListener('error', ng);
  });
}

async function analyzeVideo(v, { start, end, fps, model }, onProgress, isCancelled) {
  onProgress(0, '骨格検出モデルを読み込んでいます…');
  const lm = await getModel(model);
  await waitMeta(v);
  const w = v.videoWidth, h = v.videoHeight;
  const step = 1 / fps;
  const times = [];
  for (let t = start; t <= end + 1e-6; t += step) times.push(+t.toFixed(4));
  const frames = [];
  for (let k = 0; k < times.length; k++) {
    if (isCancelled()) throw new Error('cancel');
    await seek(v, times[k]);
    let p = null;
    try { p = convertPose(lm.detectForVideo(v, mpTs).landmarks); } catch (e) { p = null; }
    mpTs += Math.max(1, Math.round(step * 1000));
    frames.push({ t: times[k], p: p || J.map(() => null) });
    if (k % 3 === 0) onProgress((k + 1) / times.length, `骨格を検出中… ${k + 1} / ${times.length} コマ`);
  }
  const good = frames.filter(f => f.p.filter(Boolean).length >= 6).length;
  if (good < frames.length / 5) throw new Error('人物を検出できませんでした。全身が映るように撮影した動画で試してください。');
  return { frames, w, h, fps, start, end };
}

// ---------- 左右の取り違えの補正 ----------
// 姿勢推定はコマによって左右の腕・脚を入れ替えて返すことがある。
// 前のコマとの距離が、入れ替えた方が明らかに近いときだけ、腕・脚・頭の組ごとに入れ替える。
const SWAP_GROUPS = [
  [['leftShoulder', 'rightShoulder'], ['leftElbow', 'rightElbow'], ['leftWrist', 'rightWrist']],
  [['leftHip', 'rightHip'], ['leftKnee', 'rightKnee'], ['leftAnkle', 'rightAnkle']],
  [['leftEye', 'rightEye'], ['leftEar', 'rightEar']],
].map(g => g.map(([a, b]) => [JI[a], JI[b]]));
function fixSwaps(frames) {
  let prev = null, swapped = 0;
  for (const f of frames) {
    if (prev) {
      for (const grp of SWAP_GROUPS) {
        let keep = 0, swap = 0, n = 0;
        for (const [a, b] of grp) {
          const pa = prev[a], pb = prev[b], ca = f.p[a], cb = f.p[b];
          if (!pa || !pb || !ca || !cb) continue;
          keep += Math.hypot(ca[0] - pa[0], ca[1] - pa[1]) + Math.hypot(cb[0] - pb[0], cb[1] - pb[1]);
          swap += Math.hypot(cb[0] - pa[0], cb[1] - pa[1]) + Math.hypot(ca[0] - pb[0], ca[1] - pb[1]);
          n++;
        }
        if (n >= 2 && swap < keep * 0.5) { for (const [a, b] of grp) { const t = f.p[a]; f.p[a] = f.p[b]; f.p[b] = t; } swapped++; }
      }
      const mid = (a, b) => f.p[a] && f.p[b] ? [(f.p[a][0] + f.p[b][0]) / 2, (f.p[a][1] + f.p[b][1]) / 2, Math.min(f.p[a][2], f.p[b][2])] : null;
      f.p[JI.neck] = mid(JI.leftShoulder, JI.rightShoulder); f.p[JI.root] = mid(JI.leftHip, JI.rightHip);
    }
    // 次のコマの基準は、欠けた関節を直前の値で補ったもの
    prev = prev ? f.p.map((q, i) => q || prev[i]) : f.p.slice();
  }
  return swapped;
}
async function ensureFixed(rec) {
  if (rec.lrFixed) return;
  fixSwaps(rec.frames); rec.lrFixed = 1;
  try { await Store.put(rec); } catch (e) { /* 保存できなくても表示は続ける */ }
}

// ---------- 局面検出（PhaseDetector.swift の移植） ----------
function detectPhases(frames, w, h) {
  const n = frames.length; const res = {};
  if (n < 15 || !w || !h) return res;
  const times = frames.map(f => f.t);
  const raw = frames.map(f => {
    const l = f.p[JI.leftWrist], r = f.p[JI.rightWrist];
    if (l && r) return [(l[0] + r[0]) / 2 * w, (l[1] + r[1]) / 2 * h];
    if (l) return [l[0] * w, l[1] * h];
    if (r) return [r[0] * w, r[1] * h];
    return null;
  });
  const known = raw.map((p, i) => p ? i : -1).filter(i => i >= 0);
  if (known.length < 5) return res;
  const filled = new Array(n);
  for (let i = 0; i <= known[0]; i++) filled[i] = raw[known[0]];
  for (let i = known[known.length - 1]; i < n; i++) filled[i] = raw[known[known.length - 1]];
  for (let k = 0; k < known.length - 1; k++) {
    const a = known[k], b = known[k + 1], pa = raw[a], pb = raw[b];
    for (let i = a; i <= b; i++) { const u = (i - a) / Math.max(b - a, 1); filled[i] = [pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u]; }
  }
  const span = Math.max(times[n - 1] - times[0], 0.001);
  const fps = (n - 1) / span;
  const half = Math.max(1, Math.round(fps * 0.04));
  const smooth = (arr, f) => arr.map((_, i) => { const lo = Math.max(0, i - half), hi = Math.min(n - 1, i + half); let s = f(); for (let j = lo; j <= hi; j++) s = add(s, arr[j]); return div(s, hi - lo + 1); });
  const add = (s, v) => Array.isArray(v) ? [s[0] + v[0], s[1] + v[1]] : s + v;
  const div = (s, d) => Array.isArray(s) ? [s[0] / d, s[1] / d] : s / d;
  const pos = smooth(filled, () => [0, 0]);
  const scale = bodyScale(frames, w, h);
  const speed = new Array(n).fill(0);
  for (let i = 1; i < n; i++) { const dt = Math.max(times[i] - times[i - 1], 1 / 240); speed[i] = Math.hypot(pos[i][0] - pos[i - 1][0], pos[i][1] - pos[i - 1][1]) / dt / scale; }
  speed[0] = speed[1];
  const sp = smooth(speed, () => 0);
  const idxAt = t => { const i = times.findIndex(x => x >= t); return i < 0 ? n - 1 : i; };
  let peak = 0; for (let i = 1; i < n; i++) if (sp[i] > sp[peak]) peak = i;
  const topStart = idxAt(times[peak] - 2.0);
  if (topStart >= peak) return res;
  let top = topStart; for (let i = topStart; i <= peak; i++) if (pos[i][1] < pos[top][1]) top = i;
  res.top = top;
  let i = top;
  while (i > 0 && sp[i] < 1.5) i--;
  while (i > 0 && sp[i] >= 0.5) i--;
  const address = i;
  if (address >= top) return res;
  res.address = address;
  const ap = pos[address];
  const impactEnd = Math.min(n - 1, idxAt(times[peak] + 0.3));
  if (top + 1 > impactEnd) return res;
  let impact = top + 1; const d = k => Math.hypot(pos[k][0] - ap[0], pos[k][1] - ap[1]);
  for (let k = top + 1; k <= impactEnd; k++) if (d(k) < d(impact)) impact = k;
  res.impact = impact;
  if (impact + 1 < n) {
    const fe = Math.max(impact + 1, Math.min(n - 1, idxAt(times[impact] + 3.0)));
    const high = ap[1] - 0.8 * scale;
    let fin = -1;
    for (let k = impact + 1; k <= fe; k++) if (sp[k] < 1.0 && pos[k][1] < high) { fin = k; break; }
    if (fin < 0) { fin = impact + 1; for (let k = impact + 1; k <= fe; k++) if (pos[k][1] < pos[fin][1]) fin = k; }
    res.finish = fin;
  }
  return res;
}
function bodyScale(frames, w, h) {
  const v = [];
  for (const f of frames) { const a = f.p[JI.neck], b = f.p[JI.root]; if (a && b) v.push(Math.hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h)); }
  if (!v.length) return Math.max(h * 0.2, 1);
  v.sort((a, b) => a - b); return Math.max(v[Math.floor(v.length / 2)], 1);
}

// ---------- 進行度（比較の同期用） ----------
function phaseTimes(rec) {
  const ts = PHASES.map(p => rec.phases[p] != null ? rec.frames[rec.phases[p]]?.t : null);
  if (ts.some(t => t == null)) return null;
  for (let i = 1; i < 4; i++) if (!(ts[i] > ts[i - 1])) return null;
  return ts;
}
function timeAtProgress(rec, p) {
  const c = Math.min(Math.max(p, 0), 3); const ts = phaseTimes(rec);
  if (!ts) return rec.start + c / 3 * (rec.end - rec.start);
  const k = Math.min(Math.floor(c), 2); return ts[k] + (ts[k + 1] - ts[k]) * (c - k);
}
function progressAtTime(rec, t) {
  const ts = phaseTimes(rec);
  if (!ts) { const d = rec.end - rec.start; return d > 0 ? Math.min(Math.max((t - rec.start) / d * 3, 0), 3) : 0; }
  if (t <= ts[0]) return 0; if (t >= ts[3]) return 3;
  for (let k = 0; k < 3; k++) if (t <= ts[k + 1]) return k + (t - ts[k]) / (ts[k + 1] - ts[k]);
  return 3;
}
function frameIndexAt(rec, t) {
  const f = rec.frames; let lo = 0, hi = f.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (f[m].t < t) lo = m + 1; else hi = m; }
  if (lo > 0 && Math.abs(f[lo - 1].t - t) < Math.abs(f[lo].t - t)) lo--;
  return lo;
}

// ---------- 指標（SwingMetrics.swift の移植） ----------
const lead = h => h === 'right' ? 'left' : 'right';
const trail = h => h === 'right' ? 'right' : 'left';
const sideLabel = s => s === 'left' ? '左' : '右';
function geo(frame, w, h) {
  const pt = j => { const p = frame.p[JI[j]]; return p ? [p[0] * w, p[1] * h] : null; };
  const mid = (a, b) => { const p = pt(a), q = pt(b); return p && q ? [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2] : null; };
  const g = {
    pt, mid,
    hip: () => mid('leftHip', 'rightHip') || pt('root'),
    sh: () => pt('neck') || mid('leftShoulder', 'rightShoulder'),
    head: () => pt('nose') || mid('leftEar', 'rightEar') || mid('leftEye', 'rightEye'),
    torso() { const a = g.hip(), b = g.sh(); return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : null; },
    spine() { const a = g.hip(), b = g.sh(); if (!a || !b) return null; const dy = a[1] - b[1]; if (dy <= 0) return null; return Math.atan2(Math.abs(b[0] - a[0]), dy) * 180 / Math.PI; },
    // 左右の関節が横方向にほぼ重なる（後方撮影のトップなど）と角度が不安定になるので、体幹の長さの30%未満なら出さない
    tilt(l, t) { const p = pt(l), q = pt(t); if (!p || !q) return null; const dx = Math.abs(p[0] - q[0]), dy = p[1] - q[1]; const tl = g.torso(); if (dx + Math.abs(dy) <= 1 || (tl && dx < tl * 0.3)) return null; return Math.atan2(dy, dx) * 180 / Math.PI; },
    angle(a, b, c) { const pa = pt(a), pb = pt(b), pc = pt(c); if (!pa || !pb || !pc) return null; const v1 = [pa[0] - pb[0], pa[1] - pb[1]], v2 = [pc[0] - pb[0], pc[1] - pb[1]]; const n1 = Math.hypot(...v1), n2 = Math.hypot(...v2); if (n1 <= 1 || n2 <= 1) return null; return Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))) * 180 / Math.PI; },
    dist(a, b) { const p = pt(a), q = pt(b); return p && q ? Math.hypot(p[0] - q[0], p[1] - q[1]) : null; },
  };
  return g;
}
function keyMetrics(rec, idx) {
  const f = rec.frames[idx]; if (!f) return {};
  const ai = rec.phases.address != null && rec.frames[rec.phases.address] ? rec.phases.address : 0;
  const g = geo(f, rec.w, rec.h), a = geo(rec.frames[ai], rec.w, rec.h);
  const L = lead(rec.hand), T = trail(rec.hand); const m = {};
  m.spine = g.spine(); const s0 = a.spine(); if (m.spine != null && s0 != null) m.spineChange = m.spine - s0;
  const scale = a.torso() || g.torso();
  const hp = g.head(), h0 = a.head();
  if (scale > 1 && hp && h0) { m.headX = (hp[0] - h0[0]) / scale * 100; m.headY = (h0[1] - hp[1]) / scale * 100; }
  m.shTilt = g.tilt(L + 'Shoulder', T + 'Shoulder'); m.hipTilt = g.tilt(L + 'Hip', T + 'Hip');
  m.leadElbow = g.angle(L + 'Shoulder', L + 'Elbow', L + 'Wrist');
  m.leadKnee = g.angle(L + 'Hip', L + 'Knee', L + 'Ankle'); m.trailKnee = g.angle(T + 'Hip', T + 'Knee', T + 'Ankle');
  if (rec.angle === 'faceOn') {
    const turn = (w1, w0) => w1 != null && w0 > 1 ? Math.acos(Math.min(Math.max(w1 / w0, 0), 1)) * 180 / Math.PI : null;
    m.shTurn = turn(g.dist('leftShoulder', 'rightShoulder'), a.dist('leftShoulder', 'rightShoulder'));
    m.hipTurn = turn(g.dist('leftHip', 'rightHip'), a.dist('leftHip', 'rightHip'));
    const hc = g.hip(), hc0 = a.hip(); if (scale > 1 && hc && hc0) m.sway = (hc[0] - hc0[0]) / scale * 100;
  }
  if (m.headX != null) m.headTotal = Math.hypot(m.headX, m.headY);
  return m;
}
const F = {
  deg: v => v == null ? '—' : `${Math.round(v)}°`,
  sdeg: v => v == null ? '—' : `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(v))}°`,
  spct: v => v == null ? '—' : `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(v))}%`,
  sec: v => `${v.toFixed(2)}秒`,
  head: m => m.headX == null ? '—' : `左右${F.spct(m.headX)} / 上下${F.spct(m.headY)}`,
};
function tempoRaw(rec) {
  const t = i => rec.phases[i] != null ? rec.frames[rec.phases[i]]?.t : null;
  const a = t('address'), tp = t('top'), im = t('impact');
  if (a == null || tp == null || im == null || !(tp > a) || !(im > tp)) return null;
  return { back: tp - a, down: im - tp, ratio: (tp - a) / (im - tp) };
}
// 秒数はスロー動画なら実際の時間に直す（比は変わらない）
function tempo(rec) {
  const r = tempoRaw(rec); if (!r) return null; const k = slowFactor(rec);
  return { back: r.back / k, down: r.down / k, ratio: r.ratio };
}

// ---------- ヘッドスピード・飛距離の目安 ----------
// 手首（両手首の中点）の速さをピクセル→メートルに直し、腕＋クラブのてこの比を掛けてヘッドスピードを推定する。
// 長さの基準は脚（股関節→膝→足首）。脚の長さは身長の約49%（人体寸法の平均値）として換算する。
// 2D動画からの推定なので、あくまで目安。範囲（±20%）付きで表示する。
const SLOWS = [1, 4, 8];
const SLOW_LABEL = { 1: '等速（30・60コマ）', 4: '1/4スロー（120コマ）', 8: '1/8スロー（240コマ）' };
// 手の速さ→ヘッドの速さの比（ドライバー基準5.0、クラブが短いほど小さく）と、ヘッドスピード1m/sあたりの飛距離（ヤード）
const CLUBS = {
  driver: { label: 'ドライバー', lever: 5.0, yd: 5.5 },
  fw: { label: 'フェアウェイウッド', lever: 4.8, yd: 5.0 },
  ut: { label: 'ユーティリティ', lever: 4.6, yd: 4.6 },
  i4: { label: '4番アイアン', lever: 4.55, yd: 4.65 },
  i5: { label: '5番アイアン', lever: 4.5, yd: 4.5 },
  i6: { label: '6番アイアン', lever: 4.45, yd: 4.35 },
  i7: { label: '7番アイアン', lever: 4.4, yd: 4.2 },
  i8: { label: '8番アイアン', lever: 4.35, yd: 4.05 },
  i9: { label: '9番アイアン', lever: 4.3, yd: 3.9 },
  pw: { label: 'ピッチングウェッジ', lever: 4.2, yd: 3.6 },
  aw: { label: 'アプローチウェッジ', lever: 4.1, yd: 3.3 },
  sw: { label: 'サンドウェッジ', lever: 4.0, yd: 3.0 },
};
// 一覧・比較で使う短い表記。クラブが保存されていない（この機能より前に取り込んだ）動画は「未設定」
const CLUB_SHORT = { driver: '1W', fw: 'FW', ut: 'UT', i4: '4I', i5: '5I', i6: '6I', i7: '7I', i8: '8I', i9: '9I', pw: 'PW', aw: 'AW', sw: 'SW' };
const clubLabel = rec => CLUBS[rec.club] ? CLUBS[rec.club].label : 'クラブ未設定';
const clubOptions = sel => Object.entries(CLUBS).map(([v, c]) => `<option value="${v}" ${v === sel ? 'selected' : ''}>${esc(c.label)}（${CLUB_SHORT[v]}）</option>`).join('');
const Pref = {
  get(k, d) { try { const v = localStorage.getItem('swinglab.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('swinglab.' + k, JSON.stringify(v)); } catch (e) { /* 保存できなくても動作は続ける */ } },
};
// スローの倍率。取り込み後に設定されていなければ、ダウンスイングの長さ（実際は約0.3秒）から推測する
function slowGuess(rec) {
  const r = tempoRaw(rec); if (!r) return 1;
  const k = r.down / 0.3; let best = 1;
  for (const s of SLOWS) if (Math.abs(Math.log(k / s)) < Math.abs(Math.log(k / best))) best = s;
  return best;
}
function slowFactor(rec) { return SLOWS.includes(rec.slow) ? rec.slow : slowGuess(rec); }
function legLengthPx(rec) {
  const { frames, w, h } = rec; const n = frames.length;
  const from = rec.phases.address ?? 0, to = rec.phases.top ?? Math.min(n - 1, from + 30);
  const v = [];
  for (let i = from; i <= Math.max(from, to); i++) {
    const p = frames[i]?.p; if (!p) continue;
    for (const s of ['left', 'right']) {
      const a = p[JI[s + 'Hip']], b = p[JI[s + 'Knee']], c = p[JI[s + 'Ankle']];
      if (a && b && c) v.push(Math.hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h) + Math.hypot((b[0] - c[0]) * w, (b[1] - c[1]) * h));
    }
  }
  if (v.length < 3) return null;
  v.sort((x, y) => x - y); return v[Math.floor(v.length / 2)];
}
function headSpeed(rec) {
  const ti = rec.phases.top, ii = rec.phases.impact;
  if (ti == null || ii == null || !(ii > ti)) return { err: 'トップとインパクトの局面が必要です。' };
  const heightCm = Pref.get('heightCm', 170);
  const leg = legLengthPx(rec); if (!leg) return { err: '脚（腰・膝・足首）が映っていないため、長さの基準を取れません。' };
  const mPerPx = heightCm / 100 * 0.49 / leg;
  const k = slowFactor(rec);
  const { frames, w, h } = rec; const n = frames.length;
  const pt = i => { const q = handPoint(frames[i].p); return q ? [q[0] * w, q[1] * h] : null; };
  // 速さは前後のコマとの差（中心差分）で求め、骨格の誤検出による1コマだけの跳ねは2番目に速い値を使って避ける
  const lo = Math.max(1, ti), hi = Math.min(n - 2, ii + 2); const sp = [];
  for (let i = lo; i <= hi; i++) {
    const a = pt(i - 1), b = pt(i + 1); if (!a || !b) continue;
    const dt = (frames[i + 1].t - frames[i - 1].t) / k; if (dt <= 0) continue;
    sp.push(Math.hypot(b[0] - a[0], b[1] - a[1]) * mPerPx / dt);
  }
  if (sp.length < 2) return { err: 'ダウンスイング中の手首を検出できませんでした。' };
  sp.sort((x, y) => y - x);
  const hand = sp[1];
  const club = CLUBS[rec.club] || CLUBS.driver;
  // 後方撮影は飛球線方向の動きが映らない分、手の速さが小さく見えるので補う
  const view = rec.angle === 'dtl' ? 1.25 : 1.0;
  const cal = Pref.get('hsCal.' + rec.angle, 1);
  const hs = hand * club.lever * view * cal;
  const realFps = (rec.fps || 30) * k;
  return { hs, lo: hs * 0.8, hi: hs * 1.2, hand, club, yd: hs * club.yd, heightCm, k, realFps, cal, raw: hs / cal };
}
function frameItems(rec, idx) {
  const m = keyMetrics(rec, idx), Ls = sideLabel(lead(rec.hand)), Ts = sideLabel(trail(rec.hand)), dtl = rec.angle === 'dtl';
  const it = [
    [dtl ? '前傾角' : '体の左右の傾き', F.deg(m.spine), m.spineChange != null ? `アドレス比 ${F.sdeg(m.spineChange)}` : '腰と首を結ぶ線の傾き'],
    ['頭の移動', F.head(m), 'アドレス時から（体幹の長さ比、＋は画面右・上）'],
    ['肩の傾き', F.sdeg(m.shTilt), `＋は${Ls}肩が下`], ['腰の傾き', F.sdeg(m.hipTilt), `＋は${Ls}腰が下`],
    [`${Ls}腕の肘の角度`, F.deg(m.leadElbow), '180°で真っすぐ'], [`${Ls}膝の角度`, F.deg(m.leadKnee), ''], [`${Ts}膝の角度`, F.deg(m.trailKnee), ''],
  ];
  if (!dtl) it.push(['肩の回転（推定）', F.deg(m.shTurn), '肩幅の見かけの変化から推定'], ['腰の回転（推定）', F.deg(m.hipTurn), '腰幅の見かけの変化から推定'], ['腰の左右移動', F.spct(m.sway), 'アドレス時から（＋は画面右）']);
  return it.map(([t, v, d]) => ({ t, v, d, lv: '' }));
}
function summary(rec) {
  const Ls = sideLabel(lead(rec.hand)), dtl = rec.angle === 'dtl'; const adv = [], secs = [];
  const missing = PHASES.filter(p => rec.phases[p] == null);
  if (missing.length) adv.push([`${missing.map(p => PHASE_LABEL[p]).join('・')}を自動検出できませんでした。該当するコマに合わせて「局面を設定」から設定してください。`, 'caution']);
  else if (!phaseTimes(rec)) adv.push(['局面の順番が正しくありません。「局面を設定」から設定し直してください。', 'caution']);
  const tp = tempo(rec);
  if (tp) {
    if (tp.ratio < 2.3) adv.push([`テンポ比が ${tp.ratio.toFixed(1)}:1 で、バックスイングが速めです。3:1 前後が目安とされています。`, 'caution']);
    else if (tp.ratio > 4) adv.push([`テンポ比が ${tp.ratio.toFixed(1)}:1 で、ダウンスイングがゆっくりめです。`, 'caution']);
    else adv.push([`テンポ比 ${tp.ratio.toFixed(1)}:1 は目安（3:1前後）の範囲です。`, 'good']);
  }
  if (rec.phases.top != null) {
    const m = keyMetrics(rec, rec.phases.top); const it = [];
    let el = '';
    if (m.leadElbow != null) { el = m.leadElbow < 150 ? 'caution' : 'good'; if (m.leadElbow < 150) adv.push([`トップで${Ls}腕の肘が曲がり気味です（${F.deg(m.leadElbow)}）。`, 'caution']); }
    it.push({ t: `${Ls}腕の肘の角度`, v: F.deg(m.leadElbow), d: '150°以上が目安', lv: el }, { t: '頭の移動', v: F.head(m), d: 'アドレス時から', lv: '' });
    if (dtl) it.push({ t: '前傾角の変化', v: F.sdeg(m.spineChange), d: 'アドレス比', lv: '' });
    else {
      it.push({ t: '肩の回転（推定）', v: F.deg(m.shTurn), d: '', lv: '' }, { t: '腰の回転（推定）', v: F.deg(m.hipTurn), d: '', lv: '' });
      if (m.shTurn != null && m.hipTurn != null) it.push({ t: '捻転差（肩−腰）', v: F.deg(m.shTurn - m.hipTurn), d: '推定', lv: '' });
      let sl = ''; if (m.sway != null && Math.abs(m.sway) > 15) { sl = 'caution'; adv.push(['バックスイングで腰が左右に大きく動いています（スウェーの傾向）。', 'caution']); }
      it.push({ t: '腰の左右移動', v: F.spct(m.sway), d: 'アドレス時から', lv: sl });
    }
    secs.push(['トップ', it]);
  }
  if (rec.phases.impact != null) {
    const m = keyMetrics(rec, rec.phases.impact); const it = [];
    if (dtl) {
      let lv = '';
      if (m.spineChange != null) {
        lv = 'good';
        if (m.spineChange < -5) { lv = 'caution'; adv.push([`インパクトで前傾が${F.deg(-m.spineChange)}起きています（起き上がりの傾向）。`, 'caution']); }
        else if (m.spineChange > 5) { lv = 'caution'; adv.push([`インパクトで前傾がアドレスより${F.deg(m.spineChange)}深くなっています。`, 'caution']); }
      }
      it.push({ t: '前傾角の変化', v: F.sdeg(m.spineChange), d: 'アドレス比（±5°以内が目安）', lv });
    } else it.push({ t: '腰の左右移動', v: F.spct(m.sway), d: 'アドレス時から', lv: '' }, { t: '肩の傾き', v: F.sdeg(m.shTilt), d: `＋は${Ls}肩が下`, lv: '' });
    let hl = ''; if (m.headTotal != null) { hl = m.headTotal > 15 ? 'caution' : 'good'; if (m.headTotal > 15) adv.push(['インパクトまでの頭の移動が大きめです。', 'caution']); }
    it.push({ t: '頭の移動', v: F.head(m), d: 'アドレス時から（15%以内が目安）', lv: hl }, { t: `${Ls}膝の角度`, v: F.deg(m.leadKnee), d: '', lv: '' });
    secs.push(['インパクト', it]);
  }
  if (adv.length && !adv.some(a => a[1] === 'caution')) adv.push(['チェック項目で大きな崩れは見られません（目安）。', 'good']);
  return { tp, adv, secs };
}
function compareRows(a, b, phase) {
  const ma = a.phases[phase] != null ? keyMetrics(a, a.phases[phase]) : {}, mb = b.phases[phase] != null ? keyMetrics(b, b.phases[phase]) : {};
  const dtl = a.angle === 'dtl';
  const rows = [[dtl ? '前傾角' : '体の左右の傾き', 'spine', F.deg], ['傾きの変化（アドレス比）', 'spineChange', F.sdeg], ['頭の移動（左右）', 'headX', F.spct], ['頭の移動（上下）', 'headY', F.spct], ['肩の傾き（＋はリード肩が下）', 'shTilt', F.sdeg], ['リード腕の肘', 'leadElbow', F.deg], ['リード膝', 'leadKnee', F.deg]];
  if (!dtl) rows.push(['肩の回転（推定）', 'shTurn', F.deg], ['腰の回転（推定）', 'hipTurn', F.deg], ['腰の左右移動', 'sway', F.spct]);
  return rows.map(([t, k, f]) => [t, f(ma[k]), f(mb[k])]);
}

// ---------- 描画 ----------
function fitStage(stage, w, h, maxVh = 58) {
  const ar = w / h;
  stage.style.aspectRatio = `${w} / ${h}`;
  stage.style.maxWidth = `min(100%, ${(maxVh * ar).toFixed(2)}vh)`;
  stage.style.margin = '0 auto';
}
function prepCanvas(cv) {
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  const W = Math.round(r.width * d), H = Math.round(r.height * d);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, r.width, r.height);
  return { c, W: r.width, H: r.height };
}
function drawSkeleton(c, p, W, H, { alpha = 1, colorL = '#5ec8f2', colorR = '#ff9b4a', width = 3 } = {}) {
  c.save(); c.globalAlpha = alpha; c.lineWidth = width; c.lineCap = 'round';
  for (const [a, b] of BONES) {
    const pa = p[JI[a]], pb = p[JI[b]]; if (!pa || !pb) continue;
    c.strokeStyle = a.startsWith('left') && b.startsWith('left') ? colorL : a.startsWith('right') && b.startsWith('right') ? colorR : '#eef3ea';
    c.beginPath(); c.moveTo(pa[0] * W, pa[1] * H); c.lineTo(pb[0] * W, pb[1] * H); c.stroke();
  }
  c.fillStyle = '#fff';
  for (const q of p) if (q) { c.beginPath(); c.arc(q[0] * W, q[1] * H, width + 0.5, 0, Math.PI * 2); c.fill(); }
  c.restore();
}
function handPoint(p) {
  const l = p[JI.leftWrist], r = p[JI.rightWrist];
  if (l && r) return [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2]; return l || r || null;
}
function drawTrail(c, rec, idx, W, H) {
  c.save(); c.strokeStyle = '#f5d33c'; c.lineWidth = 2.5; c.lineJoin = 'round'; c.beginPath(); let on = false;
  const from = rec.phases.address != null && rec.phases.address < idx ? rec.phases.address : 0;
  for (let i = from; i <= idx; i++) { const h = handPoint(rec.frames[i].p); if (!h) continue; if (!on) { c.moveTo(h[0] * W, h[1] * H); on = true; } else c.lineTo(h[0] * W, h[1] * H); }
  c.stroke(); c.restore();
}
// ---------- アドレスの補助線（シャフトプレーン・肩のライン・体の基準線） ----------
// ボール（クラブヘッド）位置は姿勢推定では取れないので、手と足の位置から初期位置を推定し、指でドラッグして合わせる
function addressGeo(rec) {
  const ai = rec.phases.address ?? 0; const f = rec.frames[ai]; if (!f) return null;
  const g = geo(f, rec.w, rec.h); const P = j => g.pt(j);
  const hip = g.hip(), sh = g.sh(), head = g.head(), torso = g.torso();
  const hp = handPoint(f.p); const hand = hp ? [hp[0] * rec.w, hp[1] * rec.h] : null;
  if (!hip || !sh || !torso) return null;
  // 体の向き（手が腰より画面の右なら +1）
  const dir = hand ? Math.sign(hand[0] - hip[0]) || 1 : 1;
  const ankles = [P('leftAnkle'), P('rightAnkle')].filter(Boolean);
  const ground = ankles.length ? Math.max(...ankles.map(a => a[1])) + torso * 0.05 : hip[1] + torso * 1.6;
  const toe = ankles.length ? (dir > 0 ? Math.max(...ankles.map(a => a[0])) : Math.min(...ankles.map(a => a[0]))) + dir * torso * 0.18 : null;
  return { hip, sh, head, torso, hand, dir, ground, toe };
}
function ballPoint(rec) {
  if (rec.ball) return [rec.ball[0] * rec.w, rec.ball[1] * rec.h];
  const a = addressGeo(rec); if (!a || !a.hand) return null;
  // シャフトが地面と約 55° で手からボールへ下りると仮定した初期位置
  const dy = Math.max(a.ground - a.hand[1], a.torso * 0.3);
  return [a.hand[0] + a.dir * dy / Math.tan(55 * Math.PI / 180), a.ground];
}
// p0 から p1 の方向へ、画面の端まで伸ばした点
function rayToEdge(p0, p1, w, h) {
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1]; let t = Infinity;
  if (dx > 0) t = Math.min(t, (w - p0[0]) / dx);
  if (dx < 0) t = Math.min(t, -p0[0] / dx);
  if (dy > 0) t = Math.min(t, (h - p0[1]) / dy);
  if (dy < 0) t = Math.min(t, -p0[1] / dy);
  if (!isFinite(t)) t = 1;
  return [p0[0] + dx * t, p0[1] + dy * t];
}
const groundAngle = (b, p) => Math.atan2(Math.abs(b[1] - p[1]), Math.abs(p[0] - b[0])) * 180 / Math.PI;
function drawPlane(c, rec, W, H) {
  const a = addressGeo(rec), b = ballPoint(rec); if (!a || !b) return;
  const sx = W / rec.w, sy = H / rec.h, S = q => [q[0] * sx, q[1] * sy];
  c.save(); c.lineWidth = 2.5; c.strokeStyle = '#f5d33c'; c.lineCap = 'round';
  const lines = [];
  // ラベルは2本の線の外側に置く（シャフト線は地面側、肩の線は上側）
  if (a.hand) lines.push(['シャフト', a.hand, 0.35, true]);
  lines.push(['肩', a.sh, 0.9, false]);
  for (const [name, p, at, outerLow] of lines) {
    const end = rayToEdge(b, p, rec.w, rec.h);
    c.beginPath(); c.moveTo(...S(b)); c.lineTo(...S(end)); c.stroke();
    const m = S([b[0] + (p[0] - b[0]) * at, b[1] + (p[1] - b[1]) * at]);
    const toRight = outerLow ? a.dir > 0 : a.dir < 0; // 体の向きに応じて左右を入れ替える
    label(c, `${name} ${Math.round(groundAngle(b, p))}°`, m[0] + (toRight ? 8 : -8), m[1] + (outerLow ? 22 : 0), !toRight);
  }
  // ボール位置のつまみ（ドラッグで移動）
  const bp = S(b); c.fillStyle = '#f5d33c'; c.strokeStyle = '#1b1a0c'; c.lineWidth = 2;
  c.beginPath(); c.arc(bp[0], bp[1], 9, 0, Math.PI * 2); c.fill(); c.stroke();
  if (!rec.ball) { c.font = '700 13px system-ui,sans-serif'; c.textAlign = 'center'; c.lineWidth = 3; c.strokeStyle = 'rgba(0,0,0,.75)'; c.strokeText('ボールの位置へドラッグ', bp[0], bp[1] + 28); c.fillStyle = '#fff'; c.fillText('ボールの位置へドラッグ', bp[0], bp[1] + 28); }
  c.restore();
}
function drawBodyLines(c, rec, W, H) {
  const a = addressGeo(rec); if (!a) return;
  const sx = W / rec.w, sy = H / rec.h;
  c.save(); c.lineWidth = 2; c.strokeStyle = '#5ec8f2';
  const r = a.torso * 0.24;
  const top = (a.head ? a.head[1] - r : a.sh[1] - a.torso * 0.5) - a.torso * 0.15, bottom = a.ground;
  const vline = x => { c.beginPath(); c.moveTo(x * sx, top * sy); c.lineTo(x * sx, bottom * sy); c.stroke(); };
  // 腰の後ろ（お尻のライン）
  const back = a.hip[0] - a.dir * a.torso * 0.28; vline(back);
  // つま先のライン
  if (a.toe != null) vline(a.toe);
  // 頭の位置と高さ
  if (a.head) {
    c.beginPath(); c.ellipse(a.head[0] * sx, a.head[1] * sy, r * sx, r * sy, 0, 0, Math.PI * 2); c.stroke();
    const y = (a.head[1] - r) * sy; c.beginPath(); c.moveTo((back - a.dir * a.torso * 0.15) * sx, y); c.lineTo((a.head[0] + a.dir * a.torso * 0.6) * sx, y); c.stroke();
  }
  c.restore();
}
function drawGuide(c, rec, W, H) {
  const ai = rec.phases.address; if (ai == null) return; const p = rec.frames[ai].p;
  const g = geo(rec.frames[ai], 1, 1); const hip = g.hip(), sh = g.sh(), hd = g.head();
  c.save(); c.setLineDash([6, 6]); c.strokeStyle = 'rgba(255,255,255,.8)'; c.lineWidth = 2;
  if (hip && sh) { const dx = sh[0] - hip[0], dy = sh[1] - hip[1]; c.beginPath(); c.moveTo((hip[0] - dx * 0.3) * W, (hip[1] - dy * 0.3) * H); c.lineTo((sh[0] + dx * 0.6) * W, (sh[1] + dy * 0.6) * H); c.stroke(); }
  if (hd && hip && sh) { const r = Math.hypot((sh[0] - hip[0]) * W, (sh[1] - hip[1]) * H) * 0.22; c.beginPath(); c.arc(hd[0] * W, hd[1] * H, r, 0, Math.PI * 2); c.stroke(); }
  c.restore(); void p;
}
function label(c, text, x, y, alignRight = false) {
  c.save(); c.font = '700 14px system-ui,sans-serif'; const w = c.measureText(text).width + 12; if (alignRight) x -= w;
  c.fillStyle = 'rgba(0,0,0,.7)'; c.fillRect(x, y - 20, w, 22); c.fillStyle = '#f5d33c'; c.fillText(text, x + 6, y - 4); c.restore();
}
function drawShapes(c, shapes, W, H, rec) {
  const P = q => [q[0] * W, q[1] * H];
  const px = q => [q[0] * rec.w, q[1] * rec.h]; // 角度は動画のピクセルで計算
  c.save(); c.lineWidth = 3; c.strokeStyle = '#f5d33c'; c.fillStyle = '#f5d33c'; c.lineCap = 'round';
  for (const s of shapes) {
    const pts = s.pts.map(P);
    if (s.type === 'line' && pts.length === 2) {
      c.beginPath(); c.moveTo(...pts[0]); c.lineTo(...pts[1]); c.stroke();
      const a = px(s.pts[0]), b = px(s.pts[1]); const ang = Math.atan2(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])) * 180 / Math.PI;
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 8) label(c, `鉛直から${Math.round(ang)}°`, (pts[0][0] + pts[1][0]) / 2 + 6, (pts[0][1] + pts[1][1]) / 2);
    } else if (s.type === 'circle' && pts.length === 2) {
      c.beginPath(); c.arc(...pts[0], Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]), 0, Math.PI * 2); c.stroke();
      c.beginPath(); c.arc(...pts[0], 3, 0, Math.PI * 2); c.fill();
    } else if (s.type === 'angle') {
      c.beginPath(); c.moveTo(...pts[0]); for (const q of pts.slice(1)) c.lineTo(...q); c.stroke();
      for (const q of pts) { c.beginPath(); c.arc(...q, 4, 0, Math.PI * 2); c.fill(); }
      if (pts.length === 3) {
        const A = px(s.pts[0]), B = px(s.pts[1]), C = px(s.pts[2]);
        const v1 = [A[0] - B[0], A[1] - B[1]], v2 = [C[0] - B[0], C[1] - B[1]];
        const n = Math.hypot(...v1) * Math.hypot(...v2);
        if (n > 0) { const ang = Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / n))) * 180 / Math.PI; label(c, `${Math.round(ang)}°`, pts[1][0] + 8, pts[1][1] - 6); }
      }
    } else if (s.type === 'free' && pts.length > 1) {
      c.beginPath(); c.moveTo(...pts[0]); for (const q of pts.slice(1)) c.lineTo(...q); c.stroke();
    }
  }
  c.restore();
}

// ---------- 画面遷移 ----------
function show(id) { $$('.view').forEach(v => v.classList.toggle('show', v.id === id)); window.scrollTo(0, 0); }
function sheet(title, sub, buttons) {
  $('#sheet-title').textContent = title; $('#sheet-sub').textContent = sub || '';
  const g = $('#sheet-grid'); g.innerHTML = '';
  for (const b of buttons) { const el = document.createElement('button'); el.textContent = b.label; if (b.cls) el.className = b.cls; el.onclick = () => { closeSheet(); b.fn(); }; g.appendChild(el); }
  $('#toast').style.display = 'none'; $('#sheet').classList.add('show');
}
function closeSheet() { $('#sheet').classList.remove('show'); }
$('#sheet-close').onclick = closeSheet;
$('#sheet').addEventListener('click', e => { if (e.target.id === 'sheet') closeSheet(); });
$$('[data-back]').forEach(b => b.onclick = () => { leaveCurrent(); goHome(); });
let leaveHook = null;
function leaveCurrent() { if (leaveHook) { leaveHook(); leaveHook = null; } }
const urls = [];
function blobURL(b) { const u = URL.createObjectURL(b); urls.push(u); return u; }
function freeURLs() { while (urls.length) URL.revokeObjectURL(urls.pop()); }
$$('[data-seg]').forEach(seg => seg.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; $$('button', seg).forEach(x => x.classList.toggle('on', x === b));
}));
const segVal = name => $(`[data-seg="${name}"] button.on`).dataset.v;
const setSeg = (name, v) => $$(`[data-seg="${name}"] button`).forEach(x => x.classList.toggle('on', x.dataset.v === String(v)));

// ---------- 一覧 ----------
let compareMode = false, picked = [], clubFilter = 'all';
async function goHome() {
  freeURLs(); show('v-home');
  const all = (await Store.all()).filter(r => !compareMode || r.kind !== 'putt').sort((a, b) => b.createdAt - a.createdAt);
  // 比較モードでは、クラブで絞り込めるようにする（ドライバーはドライバー同士で比べたいので）
  const keyOf = r => CLUBS[r.club] ? r.club : 'none';
  const present = [...Object.keys(CLUBS), 'none'].filter(k => all.some(r => keyOf(r) === k));
  if (clubFilter !== 'all' && !present.includes(clubFilter)) clubFilter = 'all';
  const cf = $('#club-filter');
  cf.style.display = compareMode && present.length > 1 ? 'flex' : 'none';
  cf.innerHTML = [['all', 'すべて'], ...present.map(k => [k, k === 'none' ? '未設定' : CLUBS[k].label])]
    .map(([k, t]) => `<button data-cf="${k}" class="${k === clubFilter ? 'on' : ''}">${esc(t)}${k === 'all' ? '' : `（${all.filter(r => keyOf(r) === k).length}）`}</button>`).join('');
  const list = compareMode && clubFilter !== 'all' ? all.filter(r => keyOf(r) === clubFilter || picked.includes(r.id)) : all;
  const el = $('#swing-list');
  if (!list.length) {
    el.innerHTML = `<div class="empty"><svg viewBox="0 0 140 140" aria-hidden="true"><ellipse cx="70" cy="122" rx="46" ry="8" fill="#1d3124"/><line x1="70" y1="120" x2="70" y2="28" stroke="#eef3ea" stroke-width="3"/><path d="M70 28 L108 40 L70 54 Z" fill="#f5d33c"/><circle cx="38" cy="116" r="6" fill="#eef3ea"/></svg><b>まだスイングがありません</b><p class="mute">右上の「● 撮影」で撮るか、「＋ 動画」から写真に保存したスイング動画を選んでください。</p></div>`;
  } else {
    el.innerHTML = list.map(r => `<div class="card" data-id="${esc(r.id)}">${compareMode ? `<input type="checkbox" ${picked.includes(r.id) ? 'checked' : ''} aria-label="比較に選ぶ">` : ''}${r.thumb ? `<img src="${esc(r.thumb)}" alt="" style="width:56px;height:56px;object-fit:cover;border-radius:10px">` : ''}<div class="grow"><div class="t">${r.kind === 'putt' ? '<span class="kind putt">パター</span>' : `<span class="clubtag">${esc(clubLabel(r))}</span>`}${esc(r.title)}</div><div class="mute">${esc(new Date(r.createdAt).toLocaleString('ja-JP', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' }))} · ${r.hand === 'right' ? '右打ち' : '左打ち'} · ${r.kind === 'putt' ? esc(puttLine(r)) : `${r.angle === 'dtl' ? '後方' : '正面'}${tempo(r) ? ` · テンポ ${tempo(r).ratio.toFixed(1)}:1` : ''}`}</div></div>${compareMode ? '' : `<button class="del" data-del="${esc(r.id)}" aria-label="削除">削除</button>`}</div>`).join('');
  }
  $('#compare-hint').style.display = compareMode ? 'block' : 'none';
  $('#btn-compare-mode').classList.toggle('on', compareMode);
  $('#btn-compare-go').disabled = picked.length !== 2;
  if (!Store.persistent) $('#storage-note').textContent = 'この表示環境では保存ができないため、ページを閉じると解析結果は消えます。動画と解析結果は外部には送信しません。';
}
$('#swing-list').addEventListener('click', async e => {
  const del = e.target.closest('[data-del]');
  if (del) {
    const id = del.dataset.del; const rec = (await Store.all()).find(r => r.id === id);
    sheet(`「${rec ? rec.title : 'このスイング'}」を削除しますか？`, '取り込んだ動画と解析結果が消えます。元に戻せません。写真アプリの元の動画は消えません。', [
      { label: '削除する', cls: 'danger', fn: async () => { await Store.remove(id); goHome(); toast('削除しました'); } },
    ]);
    return;
  }
  const card = e.target.closest('.card'); if (!card) return; const id = card.dataset.id;
  if (compareMode) {
    picked = picked.includes(id) ? picked.filter(x => x !== id) : [...picked, id].slice(-2);
    goHome(); return;
  }
  const rec = (await Store.all()).find(r => r.id === id); if (rec) (rec.kind === 'putt' ? openPutt(rec) : openAnalysis(rec));
});
$('#btn-compare-mode').onclick = () => { compareMode = !compareMode; picked = []; clubFilter = 'all'; goHome(); };
$('#club-filter').addEventListener('click', e => { const b = e.target.closest('[data-cf]'); if (b) { clubFilter = b.dataset.cf; goHome(); } });
$('#btn-compare-go').onclick = async () => {
  const all = await Store.all(); const a = all.find(r => r.id === picked[0]), b = all.find(r => r.id === picked[1]);
  if (a && b) { compareMode = false; picked = []; openCompare(a, b); }
};

// ---------- 撮影 ----------
// getUserMedia でカメラ映像を出し、MediaRecorder で録画する。撮った動画は取り込み画面へ渡すだけで、外部には送らない。
// 始め方：構えて静止したら自動（骨格検出）／すぐ／タイマー。
// 止め方：自動（骨格でスイングの終わりを検出、または打球音を検出して2.5秒後、どちらも取れなければ上限秒数）／秒数／手動。
const R = { replay: null, mirror: false, stream: null, recorder: null, chunks: [], state: 'idle', timer: 0, stopTimer: 0, raf: 0, wake: null, audio: null, t0: 0, fps: 0, fpsCb: 0, mic: null, impactAt: 0, poseLoop: 0, poseHist: [], limit: 0, stopping: 0, swingLoop: 0, sw: null };
const POST_IMPACT = 2.5, SOUND_MAX = 15, PRE_IMPACT = 3.0;
$('#btn-record').onclick = openRecord;
const recShown = () => $('#v-record').classList.contains('show');
const wantMic = () => segVal('rstop') === 'sound';
async function openRecord() {
  leaveCurrent(); freeURLs(); show('v-record');
  leaveHook = closeRecord;
  R.state = 'idle'; setSeg('rcam', Pref.get('recCam', 'user')); setSeg('rrate', Pref.get('recRate', '1')); recUI();
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { $('#rec-info').textContent = 'このブラウザではアプリ内撮影が使えません。標準カメラで撮って「＋ 動画」から取り込んでください。'; return; }
  await startCamera();
  requestWake();
  getModel('lite').catch(e => console.warn('model preload failed', e)); // 「構えたら」用
}
async function startCamera() {
  stopCamera();
  $('#rec-info').textContent = 'カメラを準備しています…';
  const fps = +segVal('rfps');
  const cam = segVal('rcam'); // 三脚で自分を撮るので、既定は自撮り（画面側）カメラ
  const want = { facingMode: { ideal: cam }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: fps } };
  const audio = wantMic() ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false } : false;
  try {
    R.stream = await navigator.mediaDevices.getUserMedia({ video: want, audio });
  } catch (e) {
    if (audio && e.name === 'NotAllowedError') {
      // マイクだけ断られたときはカメラのみで続ける
      try { R.stream = await navigator.mediaDevices.getUserMedia({ video: want, audio: false }); toast('マイクが使えないため、打球音では止まりません。', 4000); } catch (e2) { e = e2; }
    }
    if (!R.stream) {
      console.error(e);
      $('#rec-info').textContent = e.name === 'NotAllowedError'
        ? 'カメラの使用が許可されていません。iPhoneの「設定」→「アプリ」→「Safari」→「カメラ」で「確認」か「許可」にして、もう一度開いてください。'
        : `カメラを起動できませんでした（${e.name || e.message}）。`;
      return;
    }
  }
  const v = $('#rec-video'); v.srcObject = new MediaStream(R.stream.getVideoTracks()); // プレビューは映像だけ（音が鳴らないように）
  // 自撮りカメラは鏡と同じ向きの方が立ち位置を合わせやすいので、プレビューだけ左右反転する。
  // カメラから来る映像そのもの（＝録画される動画・骨格検出の入力）は反転していないので、保存・解析の左右は実際の向きのまま。
  const fm = R.stream.getVideoTracks()[0]?.getSettings().facingMode;
  R.mirror = fm ? fm === 'user' : cam === 'user';
  v.classList.toggle('mirror', R.mirror);
  try { await v.play(); } catch (e) { /* autoplay 属性で再生される */ }
  v.onresize = recLayout; v.onloadedmetadata = recLayout;
  recLayout(); measureFps();
}
function stopCamera() {
  stopMic(); stopPoseWatch();
  if (R.stream) R.stream.getTracks().forEach(t => t.stop());
  R.stream = null; const v = $('#rec-video'); v.srcObject = null;
  if (R.fpsCb && v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(R.fpsCb);
  R.fpsCb = 0;
}
function closeRecord() {
  endReplay();
  clearInterval(R.timer); clearTimeout(R.stopTimer); cancelAnimationFrame(R.raf);
  stopSwingWatch();
  if (R.recorder && R.recorder.state !== 'inactive') { R.recorder.onstop = null; R.recorder.onerror = null; R.recorder.stop(); }
  R.recorder = null; R.state = 'idle'; R.stopping = 0; R.limit = 0;
  stopCamera(); releaseWake();
}
function recLayout() {
  const v = $('#rec-video');
  fitStage($('#rec-stage'), v.videoWidth || 9, v.videoHeight || 16, 60);
  requestAnimationFrame(drawRecGuide);
  recInfo();
}
function recInfo() {
  if (R.state !== 'idle' || !R.stream) return;
  const v = $('#rec-video'); const st = R.stream.getVideoTracks()[0]?.getSettings() || {};
  const w = v.videoWidth || st.width, h = v.videoHeight || st.height;
  const fps = R.fps ? `実測 約${R.fps}コマ/秒` : (st.frameRate ? `${Math.round(st.frameRate)}コマ/秒` : '');
  const mic = wantMic() ? (R.stream.getAudioTracks().length ? ' · マイク準備OK' : ' · マイクなし') : '';
  $('#rec-info').textContent = w ? `${w}×${h} · ${fps}${mic}` : 'カメラを準備しています…';
}
// プレビューの実際のコマ数を測る（設定値どおりに出ているとは限らないため）
function measureFps() {
  const v = $('#rec-video'); if (!v.requestVideoFrameCallback) return;
  let n = 0, first = 0; R.fps = 0;
  const cb = (now, meta) => {
    if (!R.stream) return;
    if (!first) first = meta.mediaTime || now / 1000;
    n++;
    const t = (meta.mediaTime || now / 1000) - first;
    if (t >= 1.5) { R.fps = Math.round((n - 1) / t); recInfo(); return; }
    R.fpsCb = v.requestVideoFrameCallback(cb);
  };
  R.fpsCb = v.requestVideoFrameCallback(cb);
}
function drawRecGuide(pose) {
  const cv = $('#rec-canvas'); if (!recShown() || R.state === 'replay') return;
  const { c, W, H } = prepCanvas(cv); if (!W) return;
  const g = segVal('rguide');
  if (g === 'putt') {
    // 真上から：目標線を画面の左右に、ボールを中央に
    c.save(); c.strokeStyle = 'rgba(238,243,234,.8)'; c.lineWidth = 1.5; c.setLineDash([8, 6]);
    c.beginPath(); c.moveTo(0, H / 2); c.lineTo(W, H / 2); c.stroke(); c.setLineDash([]);
    c.strokeStyle = '#f5d33c'; c.lineWidth = 2.5; c.beginPath(); c.arc(W / 2, H / 2, Math.max(8, W * 0.016), 0, Math.PI * 2); c.stroke();
    c.fillStyle = 'rgba(238,243,234,.95)'; c.font = '600 13px "Hiragino Sans",system-ui,sans-serif'; c.textAlign = 'center';
    c.fillText('真上から：目標の方向を左右の線に、ボールを丸に', W / 2, Math.max(16, H * 0.08));
    c.restore();
  } else if (g !== 'none') {
    c.save(); c.strokeStyle = 'rgba(238,243,234,.75)'; c.lineWidth = 1.5; c.setLineDash([8, 6]);
    // 全身を入れる枠（上下に少し余白を残す）
    const top = H * 0.06, foot = H * 0.9, bh = foot - top, bw = Math.min(W * 0.84, bh * (g === 'dtl' ? 0.62 : 0.55));
    c.strokeRect((W - bw) / 2, top, bw, bh);
    c.beginPath(); c.moveTo(W / 2, top); c.lineTo(W / 2, foot); c.stroke();
    c.setLineDash([]); c.strokeStyle = '#f5d33c'; c.lineWidth = 2.5;
    c.beginPath(); c.moveTo((W - bw) / 2 - 10, foot); c.lineTo((W + bw) / 2 + 10, foot); c.stroke();
    c.fillStyle = '#f5d33c'; c.font = '600 13px "Hiragino Sans",system-ui,sans-serif'; c.textAlign = 'center';
    c.fillText('足元をこの線に', W / 2, Math.min(H - 6, foot + 18));
    c.fillStyle = 'rgba(238,243,234,.9)';
    c.fillText(g === 'dtl' ? '後方：飛球線の後ろ、手元の高さから' : '正面：体の正面、おへその高さから', W / 2, top - 8 > 12 ? top - 8 : top + 16);
    c.restore();
  }
  // 「構えたら」の待機中は、検出した骨格を薄く重ねて、認識できているかを見せる
  // 骨格は反転していない映像から検出しているので、反転したプレビューに合わせて左右を反転して描く
  if (pose && pose.p && R.mirror) { c.translate(W, 0); c.scale(-1, 1); }
  if (pose && pose.p) drawSkeleton(c, pose.p, W, H, { alpha: 0.8, width: 2.5, ...(pose.ready ? { colorL: '#7fdc8e', colorR: '#7fdc8e' } : {}) });
}
$('[data-seg="rguide"]').addEventListener('click', () => {
  const putt = segVal('rguide') === 'putt';
  $('#rec-tip-swing').hidden = putt; $('#rec-tip-putt').hidden = !putt;
  // 骨格で構えを判定する「構えたら」は真上からでは使えないので、5秒タイマーに切り替える
  if (putt && segVal('rstart') === 'pose') { setSeg('rstart', '5'); toast('パターは「構えたら」が使えないため、5秒タイマーにしました'); }
  requestAnimationFrame(() => drawRecGuide());
});
$('[data-seg="rfps"]').addEventListener('click', () => { if (R.state === 'idle' && recShown()) startCamera(); });
$('[data-seg="rcam"]').addEventListener('click', () => {
  Pref.set('recCam', segVal('rcam'));
  if (R.state === 'idle' && recShown()) startCamera();
});
$('#btn-rec-flip').onclick = () => {
  if (R.state !== 'idle') return;
  setSeg('rcam', segVal('rcam') === 'user' ? 'environment' : 'user');
  Pref.set('recCam', segVal('rcam'));
  startCamera();
};
$('[data-seg="rstop"]').addEventListener('click', () => {
  $('#rsens-field').style.display = wantMic() ? '' : 'none';
  // マイクの要否が変わったらカメラを取り直す
  if (R.state === 'idle' && recShown() && R.stream && wantMic() !== R.stream.getAudioTracks().length > 0) startCamera();
});

function recUI() {
  const busy = R.state !== 'idle';
  const b = $('#btn-rec-go'); b.classList.toggle('on', busy); b.setAttribute('aria-label', busy ? '止める' : '撮影開始');
  $$('[data-seg^="r"]:not([data-seg="rrate"]):not([data-seg="rkeep"]) button').forEach(x => x.disabled = busy);
  $('#btn-rec-flip').disabled = busy;
  $('#rec-badge').style.display = R.state === 'rec' ? 'block' : 'none';
  $('#rec-meter').hidden = !(R.state === 'rec' && R.mic);
  if (R.state !== 'count') $('#rec-count').style.display = 'none';
}
function beep(freq = 880, ms = 120) {
  try {
    const a = R.audio; if (!a) return;
    const o = a.createOscillator(), g = a.createGain(); o.frequency.value = freq; g.gain.value = 0.25;
    o.connect(g); g.connect(a.destination); o.start(); o.stop(a.currentTime + ms / 1000);
  } catch (e) { /* 音が出なくても撮影は続ける */ }
}
function cancelArm(msg) {
  clearInterval(R.timer); stopPoseWatch(); R.state = 'idle'; recUI(); recInfo(); drawRecGuide(); if (msg) toast(msg);
}
$('#btn-rec-go').onclick = () => {
  if (R.state === 'count' || R.state === 'wait') { cancelArm('録画の待機を止めました'); return; }
  if (R.state === 'rec') { stopRecording(); return; }
  if (!R.stream) { startCamera(); return; }
  // 音はユーザー操作の中で準備しておく必要がある（iOS）
  try { R.audio = R.audio || new (window.AudioContext || window.webkitAudioContext)(); R.audio.resume(); } catch (e) { R.audio = null; }
  const st = segVal('rstart');
  if (st === 'pose') { startPoseWatch(); return; }
  let n = +st;
  if (!n) { startRecording(); return; }
  R.state = 'count'; recUI();
  const el = $('#rec-count'); el.style.display = 'flex'; el.textContent = n; beep();
  $('#rec-info').textContent = 'タイマー作動中。もう一度押すと止まります。';
  R.timer = setInterval(() => {
    n--;
    if (n <= 0) { clearInterval(R.timer); startRecording(); return; }
    el.textContent = n; beep();
  }, 1000);
};

// ----- 構えたら自動で開始 -----
// 全身が映り、両手が体の前でそろい（手首どうしが近く、肩と膝の間）、約1秒ほぼ動かなければアドレスとみなす。
const STILL_SEC = 1.0, ARM_DELAY = 2.0;
async function startPoseWatch() {
  R.state = 'wait'; recUI(); R.poseHist = [];
  $('#rec-info').textContent = '骨格検出を準備しています…';
  let lm;
  try { lm = await getModel('lite'); } catch (e) { console.error(e); cancelArm(); toast('骨格検出を読み込めませんでした。「すぐ」かタイマーを使ってください。', 5000); return; }
  if (R.state !== 'wait') return;
  beep(660, 150);
  const armAt = performance.now() + ARM_DELAY * 1000;
  $('#rec-info').textContent = '打席でアドレスして、1秒ほど止まると録画が始まります。もう一度押すと止まります。';
  const v = $('#rec-video'); let last = 0;
  const loop = now => {
    if (R.state !== 'wait') return;
    R.poseLoop = requestAnimationFrame(loop);
    if (now - last < 120 || v.readyState < 2) return; // 約8回/秒で十分
    last = now;
    let p = null;
    try { p = convertPose(lm.detectForVideo(v, mpTs).landmarks); } catch (e) { p = null; }
    mpTs += 120;
    const ready = addressCheck(p, now);
    drawRecGuide(p ? { p, ready: ready > 0 } : null);
    if (now < armAt) return;
    if (ready >= STILL_SEC) { stopPoseWatch(); startRecording(); }
  };
  R.poseLoop = requestAnimationFrame(loop);
}
function stopPoseWatch() { cancelAnimationFrame(R.poseLoop); R.poseLoop = 0; R.poseHist = []; }
// アドレスの形で静止している秒数を返す（形が崩れたら0）
function addressCheck(p, now) {
  const v = $('#rec-video'); const w = v.videoWidth || 1, h = v.videoHeight || 1;
  const P = k => p && p[JI[k]] ? [p[JI[k]][0] * w, p[JI[k]][1] * h] : null;
  const need = ['nose', 'neck', 'root', 'leftWrist', 'rightWrist', 'leftAnkle', 'rightAnkle'];
  if (!p || need.some(k => !P(k)) || (!P('leftKnee') && !P('rightKnee'))) { R.poseHist = []; return 0; }
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const torso = d(P('neck'), P('root')); if (torso < h * 0.08) { R.poseHist = []; return 0; }
  const lw = P('leftWrist'), rw = P('rightWrist'), hand = [(lw[0] + rw[0]) / 2, (lw[1] + rw[1]) / 2];
  const knee = P('leftKnee') && P('rightKnee') ? (P('leftKnee')[1] + P('rightKnee')[1]) / 2 : (P('leftKnee') || P('rightKnee'))[1];
  const shaped = d(lw, rw) < torso * 0.45 && hand[1] > P('neck')[1] + torso * 0.3 && hand[1] < knee;
  if (!shaped) { R.poseHist = []; return 0; }
  const key = [P('nose'), hand, P('root')];
  R.poseHist.push({ t: now, key });
  while (R.poseHist.length && now - R.poseHist[0].t > STILL_SEC * 1000 + 200) R.poseHist.shift();
  // 区間内で、頭・手・腰が体幹の長さの8%以上動いていたら静止とみなさない
  const lim = torso * 0.08;
  let cut = 0;
  R.poseHist.forEach((hst, j) => { if (hst.key.some((q, i) => d(q, key[i]) > lim)) cut = j + 1; });
  if (cut) R.poseHist = R.poseHist.slice(cut);
  return (now - R.poseHist[0].t) / 1000;
}

// ----- 打球音で自動停止 -----
// マイクの音の瞬間的な大きさ（ピーク）が、感度のしきい値と周囲の雑音の何倍かの両方を超えたらインパクトとみなす。
function startMic() {
  stopMic();
  const tr = R.stream?.getAudioTracks(); if (!tr || !tr.length || !R.audio) return false;
  try {
    const src = R.audio.createMediaStreamSource(new MediaStream(tr));
    const an = R.audio.createAnalyser(); an.fftSize = 1024; src.connect(an);
    // Safari では出力先につながっていないノードに音が流れず、ずっと無音になることがあるので、音量0で出力先へつなぐ
    const mute = R.audio.createGain(); mute.gain.value = 0; an.connect(mute); mute.connect(R.audio.destination);
    if (R.audio.state !== 'running') R.audio.resume().catch(() => {});
    R.mic = { src, an, mute, buf: new Float32Array(an.fftSize), floor: 0.01, int: 0 };
    return true;
  } catch (e) { console.warn('mic', e); R.mic = null; return false; }
}
function stopMic() {
  if (!R.mic) return; clearInterval(R.mic.int);
  try { R.mic.src.disconnect(); R.mic.an.disconnect(); R.mic.mute.disconnect(); } catch (e) { /* 無視 */ }
  R.mic = null;
}
function watchImpact() {
  const m = R.mic; if (!m) return;
  const th = +segVal('rsens');
  m.int = setInterval(() => {
    if (R.state !== 'rec' || R.impactAt) return;
    m.an.getFloatTimeDomainData(m.buf);
    let peak = 0, sum = 0;
    for (const x of m.buf) { const a = Math.abs(x); if (a > peak) peak = a; sum += x * x; }
    const rms = Math.sqrt(sum / m.buf.length);
    const meter = $('#rec-meter b'); meter.style.width = `${Math.min(100, peak / th * 100)}%`; meter.style.background = peak >= th ? 'var(--bad)' : 'var(--good)';
    const el = (performance.now() - R.t0) / 1000;
    // 録画開始直後（開始音やバックスイング中）は判定しない
    if (el > 1.2 && peak >= th && peak >= m.floor * 8) {
      R.impactAt = el; beep(1320, 80);
      $('#rec-info').textContent = `打球音を検出しました（${F.sec(el)}）。まもなく止まります。`;
      stopAt(el + POST_IMPACT);
      return;
    }
    m.floor = m.floor * 0.97 + rms * 0.03;
  }, 20);
}

// ----- スイングの終わりを骨格で検出して自動停止 -----
// 録画中もプレビューに骨格検出（軽量モデル・約10回/秒）をかけ、両手の高さを見る。
// 手が低い（アドレス）→ 肩より上（トップ）→ 低い（インパクト）→ 肩より上（フィニッシュ）と動いたら、少し待って止める。
// インパクトの瞬間は速くて手首を見失いやすいので、トップを見てから一定時間たっても止める。打球音が無い素振りでも止まる。
const SW_POST_FINISH = 1.5, SW_MAX_AFTER_TOP = 4.0, SW_INTERVAL = 100;
function swingStep(sw, p, t) {
  // p: 骨格（convertPose の結果）、t: 録画開始からの秒数。戻り値は止める時刻（秒）か 0
  const get = k => p && p[JI[k]] ? p[JI[k]] : null;
  const neck = get('neck'), root = get('root'), lw = get('leftWrist'), rw = get('rightWrist');
  if (!neck || !root || (!lw && !rw)) return 0;
  const torso = root[1] - neck[1]; if (torso < 0.05) return 0;
  const hy = lw && rw ? (lw[1] + rw[1]) / 2 : (lw || rw)[1];
  const lv = (hy - neck[1]) / torso; // 0 = 肩の高さ、1 = 腰の高さ（下ほど大きい）
  const hi = lv < 0.15, low = lv > 0.55;
  sw.hiRun = hi ? sw.hiRun + 1 : 0;
  if (sw.st === 'wait' && low) sw.st = 'addr';
  else if (sw.st === 'addr' && sw.hiRun >= 2) { sw.st = 'top'; sw.top = t; }
  else if (sw.st === 'top' && low) { sw.st = 'down'; sw.impact = t; }
  else if (sw.st === 'down' && sw.hiRun >= 2) { sw.st = 'fin'; return t + SW_POST_FINISH; }
  if (sw.st === 'top' || sw.st === 'down') return sw.top + SW_MAX_AFTER_TOP;
  return 0;
}
async function startSwingWatch() {
  stopSwingWatch();
  const sw = R.sw = { st: 'wait', hiRun: 0, top: 0, impact: 0 };
  let lm;
  try { lm = await getModel('lite'); } catch (e) { console.warn('swing watch', e); return; }
  if (R.sw !== sw || R.state !== 'rec') return;
  const v = $('#rec-video'); let last = 0;
  const loop = now => {
    if (R.sw !== sw || R.state !== 'rec' || R.stopping) return;
    R.swingLoop = requestAnimationFrame(loop);
    if (now - last < SW_INTERVAL || v.readyState < 2) return;
    last = now;
    let p = null;
    try { p = convertPose(lm.detectForVideo(v, mpTs).landmarks); } catch (e) { p = null; }
    mpTs += SW_INTERVAL;
    const t = (now - R.t0) / 1000, prev = sw.st;
    const at = swingStep(sw, p, t);
    if (at) stopAt(at);
    if (sw.st !== prev && sw.st === 'fin' && !R.impactAt) $('#rec-info').textContent = 'スイングの終わりを検出しました。まもなく止まります。';
  };
  R.swingLoop = requestAnimationFrame(loop);
}
function stopSwingWatch() {
  cancelAnimationFrame(R.swingLoop); R.swingLoop = 0;
  // 打球音が取れなかったときは、骨格で見たインパクトの時刻を解析範囲の目安に使う
  if (R.sw && R.sw.impact && !R.impactAt && R.state === 'rec') R.impactAt = R.sw.impact;
  R.sw = null;
}
window.__swingStep = swingStep; // 動作確認用

function pickMime() {
  for (const m of ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm']) if (MediaRecorder.isTypeSupported?.(m)) return m;
  return '';
}
function startRecording() {
  const mime = pickMime();
  try {
    // 音声は録らない（解析には不要で、ファイルも小さくなる）
    R.recorder = new MediaRecorder(new MediaStream(R.stream.getVideoTracks()), { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: 16e6 });
  } catch (e) { console.error(e); toast('録画を開始できませんでした', 4000); R.state = 'idle'; recUI(); return; }
  R.chunks = []; R.impactAt = 0; R.stopping = 0; R.limit = 0;
  const rec = R.recorder;
  rec.ondataavailable = e => { if (e.data && e.data.size) R.chunks.push(e.data); };
  rec.onstop = () => { if (R.recorder === rec) finishRecording(); };
  // 録画が途中で止まったとき（エラー）も、撮れた分で必ず終わらせる
  rec.onerror = e => { console.warn('recorder error', e.error || e); if (R.recorder === rec) stopRecording(); };
  rec.start(1000);
  R.state = 'rec'; R.t0 = performance.now(); beep(1320, 300);
  drawRecGuide();
  const stop = segVal('rstop');
  if (R.audio && R.audio.state !== 'running') R.audio.resume().catch(() => {});
  const sound = stop === 'sound' && startMic();
  recUI();
  if (stop === 'sound') {
    // 自動：骨格でスイングの終わりを見る＋打球音。どちらも取れなくても上限で必ず止める
    if (sound) watchImpact();
    if (segVal('rguide') !== 'putt') startSwingWatch();
    stopAt(SOUND_MAX);
    $('#rec-info').textContent = segVal('rguide') === 'putt'
      ? (sound ? '録画中。打球音で自動で止まります。' : '録画中。マイクが使えないため、15秒で止まります。')
      : `録画中。スイングが終わると自動で止まります${sound ? '（打球音でも止まります）' : ''}。`;
  } else {
    const len = +stop;
    if (len) stopAt(len);
    $('#rec-info').textContent = '録画中。ボタンを押すと止まります。';
  }
  // タイマーが遅れたり止められたりしても、画面の更新のたびに経過時間を見て止める（二重の安全策）
  const tick = () => {
    if (R.state !== 'rec') return;
    const el = (performance.now() - R.t0) / 1000;
    $('#rec-elapsed').textContent = F.sec(el) + (R.limit && !R.stopping ? `（あと${Math.max(0, Math.ceil(R.limit - el))}秒）` : '');
    if (R.limit && el >= R.limit && !R.stopping) { stopRecording(); return; }
    R.raf = requestAnimationFrame(tick);
  };
  tick();
}
// 録画開始から sec 秒の時点で止める（今より遅い予定は上書きしない）
function stopAt(sec) {
  if (R.state !== 'rec' || R.stopping) return;
  if (R.limit && sec >= R.limit) return;
  R.limit = sec;
  clearTimeout(R.stopTimer);
  R.stopTimer = setTimeout(stopRecording, Math.max(0, sec * 1000 - (performance.now() - R.t0)));
}
function stopRecording() {
  if (R.state !== 'rec' || R.stopping) return;
  R.stopping = performance.now();
  clearTimeout(R.stopTimer); cancelAnimationFrame(R.raf); stopSwingWatch();
  if (R.mic) clearInterval(R.mic.int);
  const rec = R.recorder;
  $('#rec-info').textContent = '録画を止めています…';
  beep(660, 200);
  if (rec && rec.state !== 'inactive') {
    try { rec.stop(); } catch (e) { console.warn(e); }
    // 端末によって停止の通知が来ないことがあるので、少し待っても来なければ撮れた分で進める
    setTimeout(() => { if (R.recorder === rec && R.state === 'rec') { console.warn('recorder onstop timeout'); finishRecording(); } }, 2500);
  } else finishRecording();
}
function finishRecording() {
  if (R.state !== 'rec') return;
  stopSwingWatch(); clearTimeout(R.stopTimer); cancelAnimationFrame(R.raf);
  const type = (R.recorder && R.recorder.mimeType) || R.chunks[0]?.type || 'video/mp4';
  const blob = new Blob(R.chunks, { type }); R.chunks = []; R.recorder = null; R.state = 'idle'; R.stopping = 0; R.limit = 0;
  if (!blob.size) { recUI(); toast('録画できませんでした', 4000); return; }
  const d = new Date(), pad = x => String(x).padStart(2, '0');
  const ext = type.includes('mp4') ? 'mp4' : 'webm';
  const file = new File([blob], `swing-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.${ext}`, { type });
  const angle = segVal('rguide');
  // 打球音を拾えたときは、インパクトの3秒前から最後までを解析範囲の初期値にする
  const trimStart = R.impactAt ? Math.max(0, R.impactAt - PRE_IMPACT) : 0;
  const opt = angle === 'putt' ? { recorded: true, kind: 'putt', trimStart, impact: !!R.impactAt }
    : { recorded: true, kind: 'swing', angle: angle === 'none' ? null : angle, trimStart, impact: !!R.impactAt };
  R.impactAt = 0;
  startReplay(file, opt);
}

// ----- 録画直後のリプレイと、スイング以外の切り落とし -----
// 撮った動画をその場で繰り返し再生する。カメラは止めずにおき、「撮り直す」／保存後の「● 次を撮影」で戻らずにすぐ次の録画待機に入れるようにする。
// リプレイは保存される動画そのもの（左右反転しない実際の向き）を映す。
// あわせて、骨格検出（軽量モデル・10コマ/秒）でアドレス〜フィニッシュを探し、その前後だけを残した動画を端末内で作る。
// 写真への保存と解析には、切り出した動画を使う（「全部残す」にすれば元の動画のまま）。
const CUT_PRE = 0.6, CUT_POST = 0.8, SCAN_FPS = 10;
function startReplay(file, opt) {
  stopPoseWatch(); stopMic();
  R.replay = { file, opt, url: URL.createObjectURL(file), dur: 0, range: null, cut: null, cutKey: '', cutting: null, scanning: false, gen: (R.replay?.gen || 0) + 1 };
  R.state = 'replay'; recUI();
  $('#v-record').classList.add('replaying');
  $('#rec-replay-bar').hidden = false; $('#rec-replay-tag').hidden = false; $('#rec-trim').hidden = true;
  $('#btn-rec-save').textContent = '写真に保存（iCloud写真に同期）';
  nextBtnState();
  setSeg('rkeep', Pref.get('recKeep', 'swing'));
  const v = $('#rec-replay'); v.hidden = false;
  const r = R.replay;
  v.onloadedmetadata = async () => {
    v.onloadedmetadata = null;
    r.dur = await mediaDuration(v);
    if (R.replay !== r) return;
    // 打球音を拾えたときは、とりあえず打球の3秒前から最後までにしておき、骨格で見つかったら置き換える
    const s0 = Math.min(opt.trimStart || 0, Math.max(0, r.dur - 0.5));
    setReplayRange(s0, r.dur);
    replayFromStart();
    scanSwingRange(r);
  };
  // 範囲の終わりまで行ったら、少し止めてから範囲の頭に戻って繰り返す
  v.ontimeupdate = () => { if (R.replay && R.replay.range && v.currentTime >= R.replay.range[1] - 0.02 && !v.paused) loopReplay(); };
  v.onended = loopReplay;
  v.src = r.url;
  // iOS は src を入れただけでは読み込みを始めないことがあるので、明示的に読み込んで再生する（消音なので自動再生できる）
  v.load(); v.play().catch(() => {});
  $('#rec-info').textContent = '撮った動画を再生しています。';
}
function loopReplay() {
  const v = $('#rec-replay'); if (R.state !== 'replay' || R.replay?.looping) return;
  v.pause(); R.replay.looping = true;
  setTimeout(() => { if (R.state !== 'replay' || !R.replay) return; R.replay.looping = false; replayFromStart(); }, 700);
}
function replayFromStart() {
  const v = $('#rec-replay'), r = R.replay; if (!r) return;
  v.currentTime = keepRange()[0]; v.playbackRate = +segVal('rrate'); v.play().catch(() => {});
}
// 再生・保存に使う範囲（「全部残す」なら動画全体）
function keepRange() {
  const r = R.replay; if (!r || !r.range) return [0, r?.dur || 0];
  return segVal('rkeep') === 'all' ? [0, r.dur] : r.range;
}
function setReplayRange(s, e) {
  const r = R.replay; if (!r) return;
  r.range = [Math.max(0, s), Math.min(r.dur, e)];
  for (const id of ['#rtrim-start', '#rtrim-end']) $(id).max = r.dur.toFixed(2);
  $('#rtrim-start').value = r.range[0].toFixed(2); $('#rtrim-end').value = r.range[1].toFixed(2);
  rtrimLabels();
}
function rtrimLabels() {
  const r = R.replay; if (!r || !r.range) return;
  $('#rtrim-start-l').textContent = F.sec(r.range[0]); $('#rtrim-end-l').textContent = F.sec(r.range[1]);
  const all = segVal('rkeep') === 'all';
  $('#rtrim-rows').hidden = all;
  const [s, e] = keepRange();
  $('#rtrim-info').textContent = all ? `動画全体（${F.sec(r.dur)}）を残します。` : `${F.sec(e - s)}を残し、前後の${F.sec(Math.max(0, r.dur - (e - s)))}を削除します。`;
}
// 長さが分からない（Infinity の）動画は末尾へ飛ばして確定させる
function mediaDuration(v) {
  return new Promise(res => {
    if (isFinite(v.duration) && v.duration > 0) return res(v.duration);
    const done = () => { if (!isFinite(v.duration)) return; v.removeEventListener('durationchange', done); v.currentTime = 0; res(v.duration); };
    v.addEventListener('durationchange', done); v.currentTime = 1e7;
    setTimeout(() => { v.removeEventListener('durationchange', done); res(isFinite(v.duration) ? v.duration : 0); }, 4000);
  });
}
function hiddenVideo(url) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.setAttribute('playsinline', ''); v.preload = 'auto';
  // 画面外でも iOS がコマを描くように、見えない大きさで DOM に置く
  v.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none';
  document.body.appendChild(v); v.src = url;
  return v;
}
async function scanSwingRange(r) {
  r.scanning = true; $('#rec-trim').hidden = false; saveBtnState();
  const info = $('#rtrim-info'); info.textContent = 'スイング部分を探しています…';
  const found = await findSwingRange(r.url, r.dur,
    x => { if (R.replay === r) info.textContent = `スイング部分を探しています… ${Math.round(x * 100)}%`; }, () => R.replay !== r);
  if (R.replay !== r) return;
  r.scanning = false;
  if (found) { setReplayRange(found[0], found[1]); replayFromStart(); toast('スイング部分を見つけました。前後は削除します。', 3000); }
  else toast('スイングを見つけられませんでした。残す範囲を手で合わせてください。', 4000);
  rtrimLabels();
  prepareCut();
}
// 骨格検出（軽量モデル・10コマ/秒）でアドレス〜フィニッシュを探し、残す範囲 [開始, 終了] を返す。見つからなければ null
async function findSwingRange(url, dur, onProg, isCancelled) {
  const v = hiddenVideo(url);
  let found = null;
  try {
    try { await v.play(); v.pause(); } catch (e) { /* iOS で読み込みを促す */ }
    await waitMeta(v);
    dur = dur || await mediaDuration(v);
    const an = await analyzeVideo(v, { start: 0, end: Math.max(0, dur - 0.05), fps: SCAN_FPS, model: 'lite' }, x => onProg?.(x), isCancelled);
    fixSwaps(an.frames);
    const ph = detectPhases(an.frames, an.w, an.h), T = k => an.frames[k].t;
    if (ph.address != null && ph.finish != null) found = [T(ph.address) - CUT_PRE, T(ph.finish) + CUT_POST];
    else if (ph.impact != null) found = [T(ph.impact) - 2.5, T(ph.impact) + 2.0];
    if (found) found = [Math.max(0, found[0]), Math.min(dur, found[1])];
  } catch (e) { if (e.message !== 'cancel') console.warn('swing scan', e); }
  v.remove();
  return found;
}
// 指定範囲だけを、隠した動画を再生しながらキャンバス経由で録画し直して新しいファイルにする（端末内で完結）
function cutVideo(file, url, s, e, onProg) {
  return new Promise(async (resolve, reject) => {
    const v = hiddenVideo(url);
    const fail = err => { v.remove(); reject(err); };
    try {
      try { await v.play(); v.pause(); } catch (x) { /* 無視 */ }
      await waitMeta(v);
      const cv = document.createElement('canvas'); cv.width = v.videoWidth; cv.height = v.videoHeight;
      const c = cv.getContext('2d');
      if (!cv.captureStream) throw new Error('この端末では切り出しができません');
      await seek(v, s); c.drawImage(v, 0, 0);
      const stream = cv.captureStream(60), mime = pickMime();
      const rec = new MediaRecorder(stream, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: 16e6 });
      const chunks = []; rec.ondataavailable = ev => { if (ev.data && ev.data.size) chunks.push(ev.data); };
      rec.onstop = () => {
        v.remove(); stream.getTracks().forEach(t => t.stop());
        const type = rec.mimeType || chunks[0]?.type || file.type || 'video/mp4';
        const name = file.name.replace(/\.\w+$/, '') + `-swing.${type.includes('mp4') ? 'mp4' : 'webm'}`;
        resolve(new File(chunks, name, { type }));
      };
      let stopped = false;
      const stop = () => { if (stopped) return; stopped = true; v.pause(); setTimeout(() => rec.stop(), 120); };
      const draw = () => {
        if (stopped) return;
        c.drawImage(v, 0, 0); onProg?.(Math.min(1, (v.currentTime - s) / Math.max(0.01, e - s)));
        if (v.currentTime >= e || v.ended) { stop(); return; }
        if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(draw); else requestAnimationFrame(draw);
      };
      v.onended = stop;
      rec.start(500);
      await v.play();
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(draw); else requestAnimationFrame(draw);
      setTimeout(stop, (e - s + 5) * 1000); // 念のため
    } catch (err) { fail(err); }
  });
}
// 範囲が決まったら、保存・解析用の切り出しを先に作っておく（共有シートはタップ直後にしか開けないため）
function prepareCut() {
  const r = R.replay; if (!r || r.scanning) return Promise.resolve(r?.file);
  const [s, e] = keepRange();
  if (segVal('rkeep') === 'all' || (s < 0.05 && e > r.dur - 0.05)) { saveBtnState(); return Promise.resolve(r.file); }
  const key = `${s.toFixed(2)}-${e.toFixed(2)}`;
  if (r.cutKey === key && (r.cut || r.cutting)) return r.cut ? Promise.resolve(r.cut) : r.cutting;
  r.cutKey = key; r.cut = null;
  const p = cutVideo(r.file, r.url, s, e, x => { if (R.replay === r && r.cutKey === key) $('#btn-rec-save').textContent = `スイング部分を切り出し中… ${Math.round(x * 100)}%`; })
    .then(f => { if (r.cutKey !== key) return r.cutting; r.cut = f; r.cutting = null; if (R.replay === r) saveBtnState(); return f; })
    .catch(err => { console.warn('cut', err); r.cutting = null; r.cutKey = ''; if (R.replay === r) { toast('切り出せなかったため、元の動画のまま使います。', 4000); saveBtnState(true); } return r.file; });
  r.cutting = p; saveBtnState();
  return p;
}
function saveBtnState(failed) {
  const r = R.replay; if (!r) return;
  const b = $('#btn-rec-save'), wait = !!r.cutting || r.scanning;
  b.disabled = wait;
  if (wait) { if (r.scanning) b.textContent = 'スイング部分を探しています…'; return; }
  b.textContent = r.saved ? '✓ 共有シートで保存しました（もう一度）' : (r.cut && !failed ? '写真に保存（スイング部分だけ・iCloud写真に同期）' : '写真に保存（iCloud写真に同期）');
}
function currentReplayFile() { const r = R.replay; return r ? (segVal('rkeep') === 'all' ? r.file : (r.cut || r.file)) : null; }
function endReplay() {
  const v = $('#rec-replay'); v.onended = null; v.ontimeupdate = null; v.onloadedmetadata = null; v.pause(); v.removeAttribute('src'); v.load(); v.hidden = true;
  if (R.replay) URL.revokeObjectURL(R.replay.url);
  R.replay = null;
  $('#v-record').classList.remove('replaying');
  $('#rec-replay-bar').hidden = true; $('#rec-replay-tag').hidden = true;
  $('#btn-rec-save').disabled = false;
}
$('[data-seg="rrate"]').addEventListener('click', () => { const v = $('#rec-replay'); v.playbackRate = +segVal('rrate'); Pref.set('recRate', segVal('rrate')); });
$('[data-seg="rkeep"]').addEventListener('click', () => { Pref.set('recKeep', segVal('rkeep')); rtrimLabels(); replayFromStart(); prepareCut(); });
for (const id of ['#rtrim-start', '#rtrim-end']) {
  $(id).addEventListener('input', ev => {
    const r = R.replay; if (!r || !r.range) return;
    let s = +$('#rtrim-start').value, e = +$('#rtrim-end').value;
    if (e - s < 0.5) { if (ev.target.id === 'rtrim-start') s = Math.max(0, e - 0.5); else e = Math.min(r.dur, s + 0.5); }
    r.range = [s, e]; $('#rtrim-start').value = s; $('#rtrim-end').value = e; rtrimLabels();
    const v = $('#rec-replay'); v.pause(); v.currentTime = ev.target.id === 'rtrim-start' ? s : e;
  });
  $(id).addEventListener('change', () => { replayFromStart(); prepareCut(); });
}
$('#btn-rec-save').onclick = async () => {
  const r = R.replay; if (!r || r.cutting || r.scanning) return;
  const f = currentReplayFile();
  if (await saveToPhotos(f) && R.replay === r) { r.saved = true; saveBtnState(); nextBtnState(); toast('保存しました。「● 次を撮影」ですぐ次を撮れます。', 3000); }
};
// 「撮り直す」／保存後の「● 次を撮影」：リプレイを閉じ、戻らずにそのまま次の録画の待機に入る。
// 始め方の設定どおり（構えたら＝アドレス待ち、タイマー＝カウント開始、すぐ＝即録画）に、撮影ボタンを押したのと同じ動きをする。
$('#btn-rec-retake').onclick = async () => {
  endReplay(); R.state = 'idle'; recUI();
  const live = R.stream && R.stream.getVideoTracks().some(t => t.readyState === 'live');
  if (live) { recInfo(); drawRecGuide(); $('#btn-rec-go').onclick(); return; }
  // 共有シートの間などでカメラが止まっていたら、起動し直してから待機に入る
  try { R.audio = R.audio || new (window.AudioContext || window.webkitAudioContext)(); R.audio.resume(); } catch (e) { R.audio = null; }
  await startCamera();
  if (R.stream && R.state === 'idle' && recShown()) $('#btn-rec-go').onclick();
};
// 保存したら、次の撮影を一番目立つボタンにする（保存前は「撮り直す」＝この動画は使わない、の意味）
function nextBtnState() {
  const saved = !!R.replay?.saved;
  const n = $('#btn-rec-retake'); n.textContent = saved ? '● 次を撮影' : '撮り直す'; n.classList.toggle('primary', saved);
  $('#btn-rec-use').classList.toggle('primary', !saved);
}
$('#btn-rec-use').onclick = async () => {
  const r = R.replay; if (!r) return;
  const b = $('#btn-rec-use'); b.disabled = true;
  let file = r.file, opt = r.opt;
  if (segVal('rkeep') !== 'all' && r.range) {
    if (r.scanning) { b.textContent = 'スイング部分を探しています…'; while (R.replay === r && r.scanning) await new Promise(ok => setTimeout(ok, 200)); }
    if (R.replay !== r) { b.disabled = false; b.textContent = 'この動画を解析へ'; return; }
    b.textContent = '切り出しています…';
    file = await prepareCut();
    // 切り出した動画は全体がスイングなので、解析範囲は最初から最後まで
    if (file !== r.file) opt = { ...opt, trimStart: 0, impact: false };
    else opt = { ...opt, trimStart: keepRange()[0], trimEnd: keepRange()[1] };
  }
  b.disabled = false; b.textContent = 'この動画を解析へ';
  if (R.replay !== r) return;
  leaveHook = null; closeRecord();
  openImport(file, opt);
};
async function requestWake() {
  try { if (navigator.wakeLock && !R.wake) { R.wake = await navigator.wakeLock.request('screen'); R.wake.addEventListener('release', () => { R.wake = null; }); } } catch (e) { R.wake = null; }
}
function releaseWake() { try { R.wake?.release(); } catch (e) { /* 無視 */ } R.wake = null; }
document.addEventListener('visibilitychange', () => {
  if (!recShown()) return;
  if (document.hidden) { if (R.state === 'replay') $('#rec-replay').pause(); else if (R.state === 'rec') stopRecording(); else if (R.state === 'count' || R.state === 'wait') cancelArm(); }
  else { requestWake(); if (R.state === 'replay') $('#rec-replay').play().catch(() => {}); else if (!R.stream && R.state === 'idle') startCamera(); }
});

// ---------- 取り込み ----------
let importFile = null, cancelFlag = false, analyzing = false;
$('#file-input').addEventListener('change', e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return; openImport(f);
});
function openImport(file, opt = {}) {
  freeURLs(); importFile = file; show('v-import');
  const v = $('#import-video'); impStop(); v.src = blobURL(file);
  // iPhoneのSafariは preload を無視し、一度 play() するまでコマを読み込まない（＝プレビューが真っ黒のまま）ので、再生してすぐ止めて読み込ませる
  v.play().then(() => { if (!IMPPLAY.on) v.pause(); }).catch(() => {});
  leaveHook = impStop;
  IMPCUT.key = ''; IMPCUT.file = null; IMPCUT.busy = null; IMPCUT.scan++; impSaveLabel();
  $('#btn-imp-find').disabled = false; $('#btn-imp-find').textContent = 'スイング部分を自動で探す';
  setSeg('impkeep', Pref.get('impKeep', 'cut'));
  if (opt.angle) $$('[data-seg="angle"] button').forEach(x => x.classList.toggle('on', x.dataset.v === opt.angle));
  setSeg('kind', opt.kind || Pref.get('kind', 'swing'));
  Object.assign(IMP, { ballTap: opt.redo ? opt.redo.ball0 : null, headTap: opt.redo ? opt.redo.headTap : null, auto: null, mode: 'head', redo: opt.redo || null });
  if (opt.redo) { setSeg('pslow', opt.redo.slow || 1); setSeg('hand', opt.redo.hand); }
  applyKind();
  if (opt.title) $('#imp-title').value = opt.title;
  // クラブは前回選んだものを初期値にする（同じクラブで続けて撮ることが多いので）
  $('#imp-club').innerHTML = clubOptions(CLUBS[opt.club] ? opt.club : Pref.get('club', 'driver'));
  $('#imp-progress').style.display = 'none'; $('#btn-analyze').disabled = false;
  v.onloadedmetadata = () => {
    fitStage($('#import-stage'), v.videoWidth || 9, v.videoHeight || 16, 42);
    // 録画したWebMなどは長さが不明（Infinity）のことがあるので、末尾へ飛ばして長さを確定させる
    if (!isFinite(v.duration)) { v.ondurationchange = () => { if (isFinite(v.duration)) { v.ondurationchange = null; v.currentTime = 0; v.onloadedmetadata(); } }; v.currentTime = 1e7; return; }
    const d = v.duration || 0; for (const id of ['#trim-start', '#trim-end']) { $(id).max = d.toFixed(2); }
    $('#trim-start').value = Math.min(opt.trimStart || 0, Math.max(0, d - 0.5)).toFixed(2); $('#trim-end').value = (opt.trimEnd && opt.trimEnd <= d ? opt.trimEnd : d).toFixed(2); trimLabels();
    if (isPuttImport()) impToStart(); else impShowAt(+$('#trim-start').value);
    impPlayUI();
    if (opt.impact) toast('インパクトの位置から、解析する範囲を自動で設定しました。', 3500);
    impSaveLabel();
    if (d > 15) toast('長い動画です。スイング部分だけに範囲を絞ると速く正確になります。', 4000);
  };
}
function trimLabels() {
  let s = +$('#trim-start').value, e = +$('#trim-end').value;
  if (e - s < 0.5) { if (document.activeElement === $('#trim-start')) s = Math.max(0, e - 0.5); else e = Math.min(+$('#trim-end').max, s + 0.5); $('#trim-start').value = s; $('#trim-end').value = e; }
  $('#trim-start-l').textContent = F.sec(s); $('#trim-end-l').textContent = F.sec(e);
}
for (const id of ['#trim-start', '#trim-end']) $(id).addEventListener('input', e => { impStop(); trimLabels(); const v = $('#import-video'); v.currentTime = +e.target.value; drawImpTaps(); impPlayUI(); });
// ----- 取り込み画面のプレビュー：範囲内をくり返し再生して確認する -----
const IMPPLAY = { on: false, raf: 0 };
function impShowAt(t) {
  const v = $('#import-video');
  waitMeta(v).then(() => { if (!IMPPLAY.on) v.currentTime = t; }).catch(() => {});
}
function impPlayUI() {
  const v = $('#import-video'), d = +$('#trim-end').max || 1, t = v.currentTime || 0;
  $('#btn-imp-play').textContent = IMPPLAY.on ? '❚❚ 止める' : '▶ 範囲を再生';
  const sk = $('#imp-seek'); sk.max = d.toFixed(2); if (document.activeElement !== sk) sk.value = t.toFixed(2);
  $('#imp-cur').textContent = F.sec(t);
}
function impTick() {
  IMPPLAY.raf = 0; if (!IMPPLAY.on) return;
  const v = $('#import-video'), s = +$('#trim-start').value, e = +$('#trim-end').value;
  if (v.currentTime >= e - 0.02 || v.ended || v.currentTime < s - 0.1) { v.currentTime = s; if (v.paused) v.play().catch(() => {}); }
  impPlayUI(); IMPPLAY.raf = requestAnimationFrame(impTick);
}
function impPlay() {
  if (!importFile || analyzing) return;
  const v = $('#import-video'), s = +$('#trim-start').value, e = +$('#trim-end').value;
  if (v.currentTime < s - 0.05 || v.currentTime >= e - 0.05) v.currentTime = s;
  IMPPLAY.on = true; drawImpTaps();
  v.play().catch(err => { console.warn(err); impStop(); toast('再生できませんでした', 3000); });
  cancelAnimationFrame(IMPPLAY.raf); IMPPLAY.raf = requestAnimationFrame(impTick); impPlayUI();
}
function impStop() {
  const was = IMPPLAY.on; IMPPLAY.on = false; cancelAnimationFrame(IMPPLAY.raf); IMPPLAY.raf = 0;
  const v = $('#import-video'); if (!v.paused) v.pause();
  impPlayUI();
  // パターは開始のコマでボールとヘッドを指定するので、止めたら開始のコマに戻す
  if (was && isPuttImport()) impToStart();
}
$('#btn-imp-play').onclick = () => { if (IMPPLAY.on) impStop(); else impPlay(); };
$('#imp-seek').addEventListener('input', e => { if (IMPPLAY.on) impStop(); $('#import-video').currentTime = +e.target.value; $('#imp-cur').textContent = F.sec(+e.target.value); drawImpTaps(); });
$('#import-video').addEventListener('seeked', () => { if (!IMPPLAY.on) impPlayUI(); });
// パター：開始位置を動かしたら指定し直し、終了位置を動かしたあとは開始のコマに戻す（ボールとヘッドは開始のコマで指定するため）
$('#trim-start').addEventListener('change', () => { if (!isPuttImport()) return; IMP.ballTap = null; IMP.headTap = null; IMP.mode = 'head'; impToStart(); });
$('#trim-end').addEventListener('change', () => { if (isPuttImport()) impToStart(); });
// 撮った動画を共有シートで渡す。iPhoneでは「ビデオを保存」で写真アプリに入り、iCloud写真がオンならそのままiCloudに同期される。
// Safariのウェブアプリは写真やiCloudに黙って書き込めず、共有シートもボタンを押した操作の中でしか開けないため、ワンタップは必要。
async function saveToPhotos(file) {
  const data = { files: [file] };
  if (navigator.canShare?.(data)) {
    try { await navigator.share(data); return true; } catch (e) { if (e.name !== 'AbortError') toast('保存できませんでした', 4000); return false; }
  }
  const u = URL.createObjectURL(file);
  const a = document.createElement('a'); a.href = u; a.download = file.name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 60000);
  return true;
}
// ----- 取り込んだ動画のいらない部分を削除 -----
// 解析範囲の外側は、解析時に切り落として、範囲だけの動画を保存する（「残す」を選べば元の動画のまま）。
// 切り出しは撮影画面と同じく、端末内で再生しながら録画し直す。
const IMPCUT = { key: '', file: null, busy: null, scan: 0 };
function impRange() {
  const v = $('#import-video'), d = isFinite(v.duration) ? v.duration : +$('#trim-end').max;
  const s = +$('#trim-start').value, e = +$('#trim-end').value;
  return { s, e, d, full: s < 0.05 && e > d - 0.05 };
}
const impWantCut = () => !isPuttImport() && segVal('impkeep') === 'cut' && !impRange().full;
function impCutFile(onProg) {
  const { s, e } = impRange(), key = `${s.toFixed(2)}-${e.toFixed(2)}`;
  if (IMPCUT.key === key && IMPCUT.file) return Promise.resolve(IMPCUT.file);
  if (IMPCUT.key === key && IMPCUT.busy) return IMPCUT.busy;
  IMPCUT.key = key; IMPCUT.file = null;
  const src = importFile, url = URL.createObjectURL(src);
  const p = cutVideo(src, url, s, e, onProg).then(f => { URL.revokeObjectURL(url); if (IMPCUT.key === key && importFile === src) { IMPCUT.file = f; IMPCUT.busy = null; } return f; },
    err => { URL.revokeObjectURL(url); if (IMPCUT.key === key) { IMPCUT.busy = null; IMPCUT.key = ''; } throw err; });
  IMPCUT.busy = p; return p;
}
function impSaveLabel() {
  const b = $('#btn-save-photos'); if (!b) return;
  if (IMPCUT.busy) return;
  const cut = !isPuttImport() && !impRange().full;
  const ready = cut && IMPCUT.file && IMPCUT.key === `${impRange().s.toFixed(2)}-${impRange().e.toFixed(2)}`;
  b.textContent = !cut ? '動画を写真に保存（共有）' : ready ? '準備できました：範囲だけを写真に保存' : '範囲だけを切り出して写真に保存';
}
$('#btn-save-photos').onclick = async () => {
  if (!importFile) return;
  if (isPuttImport() || impRange().full) { saveToPhotos(importFile); return; }
  const b = $('#btn-save-photos');
  const { s, e } = impRange(), key = `${s.toFixed(2)}-${e.toFixed(2)}`;
  if (IMPCUT.key === key && IMPCUT.file) { saveToPhotos(IMPCUT.file); return; }
  // 切り出しに数秒かかり、その間に共有シートを開ける時間が過ぎてしまうので、準備ができたらもう一度押してもらう
  b.disabled = true;
  try { await impCutFile(x => { b.textContent = `切り出し中… ${Math.round(x * 100)}%`; }); toast('切り出しました。もう一度押すと写真に保存できます。', 3500); }
  catch (err) { console.warn(err); toast('切り出せませんでした', 4000); }
  b.disabled = false; impSaveLabel();
};
$('#btn-imp-find').onclick = async () => {
  if (!importFile || analyzing) return;
  const b = $('#btn-imp-find'); b.disabled = true; impStop();
  const my = ++IMPCUT.scan, url = URL.createObjectURL(importFile), v = $('#import-video');
  const found = await findSwingRange(url, isFinite(v.duration) ? v.duration : 0, x => { b.textContent = `スイング部分を探しています… ${Math.round(x * 100)}%`; }, () => IMPCUT.scan !== my);
  URL.revokeObjectURL(url);
  if (IMPCUT.scan !== my) return;
  b.disabled = false; b.textContent = 'スイング部分を自動で探す';
  if (!found) { toast('スイングを見つけられませんでした。範囲を手で合わせてください。', 4000); return; }
  $('#trim-start').value = found[0].toFixed(2); $('#trim-end').value = found[1].toFixed(2); trimLabels();
  impSaveLabel();
  impStop(); v.currentTime = found[0]; impPlay(); // 見つけた範囲をすぐくり返し再生して確認できるようにする
  toast('スイング部分に範囲を合わせました。再生して確認してください。', 3000);
};
$('[data-seg="impkeep"]').addEventListener('click', () => Pref.set('impKeep', segVal('impkeep')));
for (const id of ['#trim-start', '#trim-end']) $(id).addEventListener('change', impSaveLabel);
$('#btn-cancel').onclick = () => { cancelFlag = true; };
$('#btn-analyze').onclick = async () => {
  if (analyzing || !importFile) return;
  impStop();
  if (isPuttImport()) { analyzePuttImport(); return; }
  const v = $('#import-video');
  analyzing = true; cancelFlag = false;
  $('#btn-analyze').disabled = true; $('#btn-cancel').style.display = ''; $('#imp-progress').style.display = 'block';
  const prog = (r, s) => { $('#imp-bar').style.width = `${Math.round(r * 100)}%`; $('#imp-status').textContent = s; };
  try {
    let saveFile = importFile, start = +$('#trim-start').value, end = +$('#trim-end').value;
    if (impWantCut()) {
      // 範囲の外を切り落とした動画を作り、それを解析・保存する
      prog(0, 'いらない部分を削除しています…');
      try {
        saveFile = await impCutFile(x => prog(x, `いらない部分を削除しています… ${Math.round(x * 100)}%`));
        if (cancelFlag) throw new Error('cancel');
        v.onloadedmetadata = null; v.ondurationchange = null; // 範囲の初期設定をやり直さないように
        v.src = blobURL(saveFile); v.dataset.cut = '1'; start = 0; end = 1e9;
      } catch (e) {
        if (e.message === 'cancel') throw e;
        console.warn(e); saveFile = importFile; toast('切り出せなかったため、元の動画のまま保存します。', 4000);
      }
    }
    try { await v.play(); v.pause(); } catch (e) { /* iOS で読み込みを促す */ }
    await waitMeta(v);
    if (saveFile !== importFile) end = await mediaDuration(v);
    end = Math.min(end, (isFinite(v.duration) ? v.duration : end) - 0.01);
    const t0 = performance.now();
    const an = await analyzeVideo(v, { start, end, fps: +segVal('fps'), model: segVal('model') }, prog, () => cancelFlag);
    prog(1, '局面を検出しています…');
    fixSwaps(an.frames);
    const phases = detectPhases(an.frames, an.w, an.h);
    const rec = { id: newId(), createdAt: Date.now(), kind: 'swing', title: $('#imp-title').value.trim() || 'スイング', hand: segVal('hand'), angle: segVal('angle'), club: $('#imp-club').value, ...an, phases, autoPhases: { ...phases }, shapes: [], thumb: null, lrFixed: 1 };
    const ti = phases.top ?? phases.address ?? 0;
    await seek(v, rec.frames[ti].t);
    try { const c = document.createElement('canvas'); const s = 120 / Math.max(an.w, an.h); c.width = Math.round(an.w * s); c.height = Math.round(an.h * s); c.getContext('2d').drawImage(v, 0, 0, c.width, c.height); rec.thumb = c.toDataURL('image/jpeg', 0.7); } catch (e) { rec.thumb = null; }
    await Store.putVideo(rec.id, saveFile); await Store.put(rec);
    toast(`解析が終わりました（${((performance.now() - t0) / 1000).toFixed(0)}秒）`);
    openAnalysis(rec);
  } catch (e) {
    if (e.message === 'cancel') toast('キャンセルしました'); else { console.error(e); toast(e.message || '解析に失敗しました', 5000); }
    $('#imp-progress').style.display = 'none';
    // 切り出した動画に差し替えていたら、範囲の指定に合うよう元の動画に戻す
    if (importFile && v.dataset.cut) { const t = +$('#trim-start').value; v.src = blobURL(importFile); v.addEventListener('loadeddata', () => { v.currentTime = t; }, { once: true }); }
    delete v.dataset.cut;
  } finally {
    analyzing = false; $('#btn-analyze').disabled = false; $('#btn-cancel').style.display = 'none';
  }
};

// ---------- 分析 ----------
const A = { rec: null, idx: 0, tool: 'none', draft: null, layers: { skel: true, trail: true, guide: false, plane: true, body: true }, tab: 'summary', raf: 0 };
async function openAnalysis(rec) {
  await ensureFixed(rec);
  leaveCurrent(); freeURLs(); A.rec = rec; A.idx = rec.phases.address ?? 0; A.draft = null; setTool('none');
  A.layers.plane = rec.angle === 'dtl'; $$('#an-layers [data-layer]').forEach(b => b.classList.toggle('on', !!A.layers[b.dataset.layer]));
  show('v-analysis'); $('#an-title').textContent = rec.title;
  const v = $('#an-video'); const blob = await Store.video(rec.id);
  if (!blob) { toast('動画が見つかりません'); goHome(); return; }
  v.src = blobURL(blob); v.playbackRate = +$('#an-rate').value;
  fitStage($('#an-stage'), rec.w, rec.h);
  $('#an-scrub').max = rec.frames.length - 1;
  renderPhaseChips(); renderMetrics();
  try { await waitMeta(v); } catch (e) { toast(e.message); }
  await gotoFrame(A.idx);
  leaveHook = () => { v.pause(); cancelAnimationFrame(A.raf); };
}
async function gotoFrame(i) {
  const rec = A.rec; A.idx = Math.max(0, Math.min(rec.frames.length - 1, i));
  const v = $('#an-video'); v.pause(); $('#an-play').textContent = '再生';
  $('#an-scrub').value = A.idx; drawAnalysis(); updateTime();
  await seek(v, rec.frames[A.idx].t); drawAnalysis();
  if (A.tab === 'frame') renderMetrics();
}
function updateTime() { const r = A.rec; $('#an-time').textContent = `${F.sec(r.frames[A.idx].t - r.start)} · ${A.idx + 1}/${r.frames.length}`; }
function drawAnalysis() {
  const rec = A.rec; if (!rec) return; const { c, W, H } = prepCanvas($('#an-canvas'));
  const f = rec.frames[A.idx];
  if (A.layers.guide) drawGuide(c, rec, W, H);
  if (A.layers.body) drawBodyLines(c, rec, W, H);
  if (A.layers.plane) drawPlane(c, rec, W, H);
  if (A.layers.trail) drawTrail(c, rec, A.idx, W, H);
  if (A.layers.skel) drawSkeleton(c, f.p, W, H);
  const d = A.draft && A.draft.preview ? { ...A.draft, pts: [...A.draft.pts, A.draft.preview] } : A.draft;
  drawShapes(c, rec.shapes.concat(d ? [d] : []), W, H, rec);
}
function renderPhaseChips() {
  const rec = A.rec;
  $('#an-phases').innerHTML = PHASES.map(p => `<button data-ph="${p}" ${rec.phases[p] == null ? 'disabled' : ''}>${PHASE_LABEL[p]}${rec.phases[p] != null ? ` ${F.sec(rec.frames[rec.phases[p]].t - rec.start)}` : ''}</button>`).join('') + `<button id="ph-set">局面を設定</button>`;
}
$('#an-phases').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.ph) { gotoFrame(A.rec.phases[b.dataset.ph]); return; }
  if (b.id === 'ph-set') {
    sheet('表示中のコマを局面に設定', `${F.sec(A.rec.frames[A.idx].t - A.rec.start)} のコマ`, [
      ...PHASES.map(p => ({ label: PHASE_LABEL[p], fn: () => setPhase(p, A.idx) })),
      { label: '自動検出に戻す', fn: () => { A.rec.phases = { ...A.rec.autoPhases }; savePhases(); } },
      { label: '検出をやり直す', fn: () => { A.rec.phases = detectPhases(A.rec.frames, A.rec.w, A.rec.h); A.rec.autoPhases = { ...A.rec.phases }; savePhases(); } },
    ]);
  }
});
function setPhase(p, i) { A.rec.phases = { ...A.rec.phases, [p]: i }; savePhases(); toast(`${PHASE_LABEL[p]}を設定しました`); }
async function savePhases() { await Store.put(A.rec); renderPhaseChips(); renderMetrics(); drawAnalysis(); }
$('#an-prev').onclick = () => gotoFrame(A.idx - 1);
$('#an-next').onclick = () => gotoFrame(A.idx + 1);
$('#an-scrub').addEventListener('input', e => gotoFrame(+e.target.value));
$('#an-rate').onchange = e => { $('#an-video').playbackRate = +e.target.value; };
$('#an-play').onclick = async () => {
  const v = $('#an-video'), rec = A.rec;
  if (!v.paused) { v.pause(); $('#an-play').textContent = '再生'; return; }
  if (A.idx >= rec.frames.length - 1) await seek(v, rec.frames[0].t);
  v.playbackRate = +$('#an-rate').value;
  try { await v.play(); } catch (e) { toast('再生できませんでした'); return; }
  $('#an-play').textContent = '停止';
  const endT = rec.frames[rec.frames.length - 1].t;
  const loop = () => {
    if (v.paused) return;
    if (v.currentTime >= endT) { v.pause(); A.idx = rec.frames.length - 1; $('#an-play').textContent = '再生'; }
    else A.idx = frameIndexAt(rec, v.currentTime);
    $('#an-scrub').value = A.idx; drawAnalysis(); updateTime();
    A.raf = requestAnimationFrame(loop);
  };
  A.raf = requestAnimationFrame(loop);
};
$('#an-layers').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; const k = b.dataset.layer; A.layers[k] = !A.layers[k]; b.classList.toggle('on', A.layers[k]); drawAnalysis();
});
$$('#v-analysis .tabs button').forEach(b => b.onclick = () => { A.tab = b.dataset.tab; $$('#v-analysis .tabs button').forEach(x => x.classList.toggle('on', x === b)); renderMetrics(); });
function itemHTML(i) { return `<div class="mi"><div><div>${esc(i.t)}</div>${i.d ? `<div class="d">${esc(i.d)}</div>` : ''}</div><div class="v ${i.lv}">${esc(i.v)}</div></div>`; }
function renderMetrics() {
  const rec = A.rec, el = $('#an-metrics');
  if (A.tab === 'frame') { el.innerHTML = `<p class="mute">${F.sec(rec.frames[A.idx].t - rec.start)} のコマ（2Dの見かけの値）</p>` + frameItems(rec, A.idx).map(itemHTML).join(''); return; }
  const s = summary(rec);
  el.innerHTML = hsHTML(rec) + (s.tp ? `<div class="tempo"><div><span class="mute">バック</span><b>${s.tp.back.toFixed(2)}</b><span class="mute">秒</span></div><div><span class="mute">ダウン</span><b>${s.tp.down.toFixed(2)}</b><span class="mute">秒</span></div><div><span class="mute">テンポ比</span><b>${s.tp.ratio.toFixed(1)}</b><span class="mute">: 1</span></div></div>` : '')
    + s.adv.map(([t, lv]) => `<div class="adv ${lv}">${esc(t)}</div>`).join('')
    + s.secs.map(([t, items]) => `<h3>${esc(t)}</h3>` + items.map(itemHTML).join('')).join('')
    + `<p class="mute" style="margin-top:16px">数値はカメラの位置や服装で変わる2Dの見かけの値です。同じ条件で撮った過去の自分との比較に向いています。</p>`;
}
function hsHTML(rec) {
  const r = headSpeed(rec); const k = slowFactor(rec); const auto = !SLOWS.includes(rec.slow);
  const club = CLUBS[rec.club] ? rec.club : 'driver';
  const body = r.err ? `<div class="adv caution">${esc(r.err)}</div>`
    : `<div class="hs"><div><span class="mute">ヘッドスピード</span><b>${r.hs.toFixed(0)}</b><span class="mute">m/s</span><small>${r.lo.toFixed(0)}〜${r.hi.toFixed(0)} m/s</small></div>`
      + `<div><span class="mute">飛距離（${esc(r.club.label)}）</span><b>${(Math.round(r.yd / 5) * 5).toFixed(0)}</b><span class="mute">ヤード</span><small>${(Math.round(r.yd * 0.8 / 5) * 5).toFixed(0)}〜${(Math.round(r.yd * 1.2 / 5) * 5).toFixed(0)} ヤード</small></div></div>`
      + (r.realFps < 100 ? `<p class="mute" style="margin:4px 0">${Math.round(r.realFps)}コマ/秒の動画はインパクト付近の手がぶれやすく、低めに出ることがあります。スロー撮影（240コマ）だと安定します。</p>` : '');
  return `<h3 style="margin-top:4px">ヘッドスピード・飛距離（目安）</h3>` + body
    + `<div class="hs-set"><label>身長<span class="row"><input type="number" id="hs-height" inputmode="numeric" min="120" max="220" step="1" value="${esc(Pref.get('heightCm', 170))}">cm</span></label>`
    + `<label>クラブ<select id="hs-club">${CLUBS[rec.club] ? '' : '<option value="" selected>未設定（ドライバーとして計算）</option>'}${clubOptions(CLUBS[rec.club] ? club : '')}</select></label>`
    + `<label>動画の速さ<select id="hs-slow"><option value="" ${auto ? 'selected' : ''}>自動（${esc(SLOW_LABEL[slowGuess(rec)])}）</option>${SLOWS.map(s => `<option value="${s}" ${!auto && s === k ? 'selected' : ''}>${esc(SLOW_LABEL[s])}</option>`).join('')}</select></label></div>`
    + (r.err ? '' : `<div class="row" style="margin:6px 0"><button id="hs-cal" class="grow">実測値で補正${r.cal !== 1 ? `（いま×${r.cal.toFixed(2)}）` : ''}</button>${r.cal !== 1 ? '<button id="hs-cal-reset">補正を消す</button>' : ''}</div>`)
    + `<p class="mute" style="margin:4px 0 8px">手首の速さと身長から計算した大まかな目安です（±20%程度の幅があります）。練習場の測定器などで測った値があれば「実測値で補正」で合わせられます（${rec.angle === 'dtl' ? '後方' : '正面'}撮影ごとに保存）。</p>`;
}
$('#an-metrics').addEventListener('change', async e => {
  const rec = A.rec; if (!rec) return;
  if (e.target.id === 'hs-height') { const v = +e.target.value; if (v >= 120 && v <= 220) Pref.set('heightCm', v); else toast('身長は120〜220cmで入力してください'); renderMetrics(); }
  else if (e.target.id === 'hs-club') { if (!CLUBS[e.target.value]) return; rec.club = e.target.value; await Store.put(rec); renderMetrics(); }
  else if (e.target.id === 'hs-slow') { rec.slow = e.target.value ? +e.target.value : null; await Store.put(rec); renderMetrics(); }
});
$('#an-metrics').addEventListener('click', e => {
  const rec = A.rec; if (!rec) return;
  if (e.target.id === 'hs-cal') {
    const r = headSpeed(rec); if (r.err) return;
    const s = prompt(`測定器で測ったヘッドスピード（m/s）を入力してください。\nこの動画の推定値は ${r.hs.toFixed(1)} m/s です。`, r.hs.toFixed(0));
    if (s == null) return; const v = parseFloat(String(s).replace(/[^0-9.]/g, ''));
    if (!(v >= 10 && v <= 70)) { toast('10〜70 m/s の数値を入力してください'); return; }
    Pref.set('hsCal.' + rec.angle, v / r.raw); renderMetrics(); toast('補正しました。次の動画からも使われます');
  } else if (e.target.id === 'hs-cal-reset') { Pref.set('hsCal.' + rec.angle, 1); renderMetrics(); }
});
$('#btn-delete').onclick = () => sheet('このスイングを削除しますか？', '取り込んだ動画と解析結果が消えます。元に戻せません。写真アプリの元の動画は消えません。', [
  { label: '削除する', cls: 'danger', fn: async () => { await Store.remove(A.rec.id); leaveCurrent(); goHome(); toast('削除しました'); } },
]);

// 描画ツール
function setTool(t) {
  A.tool = t; A.draft = null; $$('#an-tools [data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
  if (A.rec) drawAnalysis();
}
$('#an-tools').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.tool) { setTool(b.dataset.tool); if (b.dataset.tool === 'angle') toast('3点をタップ：端 → 頂点 → 端'); return; }
  if (b.id === 'tool-undo') { A.rec.shapes.pop(); Store.put(A.rec); drawAnalysis(); }
  if (b.id === 'tool-clear') { A.rec.shapes = []; Store.put(A.rec); drawAnalysis(); }
});
const cvA = $('#an-canvas');
const norm = (e, cv) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
let drag = null;
cvA.addEventListener('pointerdown', e => {
  e.preventDefault(); cvA.setPointerCapture(e.pointerId); const p = norm(e, cvA);
  if (A.tool === 'none') {
    const b = A.layers.plane && ballPoint(A.rec);
    if (b) { const r = cvA.getBoundingClientRect(); const bx = r.left + b[0] / A.rec.w * r.width, by = r.top + b[1] / A.rec.h * r.height; if (Math.hypot(e.clientX - bx, e.clientY - by) < 30) { drag = { ball: true }; return; } }
    drag = { x: e.clientX, idx: A.idx }; return;
  }
  if (A.tool === 'angle') { if (!A.draft) A.draft = { type: 'angle', pts: [p] }; else A.draft.pts.push(p); A.draft.preview = null; }
  else if (A.tool === 'free') A.draft = { type: 'free', pts: [p] };
  else A.draft = { type: A.tool, pts: [p, p] };
  drawAnalysis();
});
cvA.addEventListener('pointermove', e => {
  if (A.tool === 'none') {
    if (!drag) return;
    if (drag.ball) { const p = norm(e, cvA); A.rec.ball = [Math.min(Math.max(p[0], 0), 1), Math.min(Math.max(p[1], 0), 1)]; drawAnalysis(); return; }
    const di = Math.round((e.clientX - drag.x) / 10); const ni = Math.max(0, Math.min(A.rec.frames.length - 1, drag.idx + di));
    if (ni !== A.idx) { A.idx = ni; $('#an-scrub').value = ni; drawAnalysis(); updateTime(); const v = $('#an-video'); v.pause(); if (!v.seeking) v.currentTime = A.rec.frames[ni].t; }
    return;
  }
  if (!A.draft || !e.buttons && e.pointerType === 'mouse' && A.tool !== 'angle') return;
  const p = norm(e, cvA);
  if (A.tool === 'angle') { A.draft.preview = p; drawAnalysis(); return; }
  if (A.tool === 'free') { if (e.buttons || e.pointerType !== 'mouse') A.draft.pts.push(p); }
  else A.draft.pts[A.draft.pts.length - 1] = p;
  drawAnalysis();
});
cvA.addEventListener('pointerup', e => {
  if (A.tool === 'none') {
    if (drag && drag.ball) { drag = null; Store.put(A.rec); return; }
    if (drag) { const i = A.idx; drag = null; gotoFrame(i); } return;
  }
  if (!A.draft) return; const p = norm(e, cvA); const d = A.draft;
  if (d.type === 'angle') { if (d.pts.length < 3) { d.preview = null; drawAnalysis(); return; } delete d.preview; }
  else if (d.type !== 'free') d.pts[1] = p;
  const tiny = d.type !== 'free' && d.type !== 'angle' && Math.hypot(d.pts[1][0] - d.pts[0][0], d.pts[1][1] - d.pts[0][1]) < 0.01;
  if (!tiny) { A.rec.shapes.push(d); Store.put(A.rec); }
  A.draft = null; drawAnalysis();
});

// ---------- パター（真上から撮った動画）----------
// 位置の検出と指標の計算は putt.js。ここでは取り込み画面でのタップ、コマの読み出し、ストロボ合成、パター分析画面を扱う。
function newId() { return crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random(); }
const FRAME_EPS = 0.002; // 記録したコマの時刻はコマの始まりなので、少し後ろを指定して同じコマを出す
const PROC_W = 960; // 解析に使う画像の幅（ボールの直径が約30ピクセルになる大きさ）
const IMP = { ballTap: null, headTap: null, auto: null, mode: 'head', redo: null, proc: null };
const isPuttImport = () => segVal('kind') === 'putt';
function applyKind() {
  const putt = isPuttImport();
  $$('#v-import .swing-only').forEach(el => el.style.display = putt ? 'none' : '');
  $('#imp-putt').hidden = !putt;
  $('#imp-tip').textContent = putt
    ? '撮影のコツ：ボールの真上（高さ約1m）から横向きで撮り、目標の方向を画面の左右に合わせる。1本の動画に1パット。範囲は構えてからボールが画面の外に出るまでに絞ると速く解析できます。'
    : '撮影のコツ：三脚で固定し、頭から足先まで全身を入れる。明るい場所で、1本の動画に1スイング。';
  const t = $('#imp-title'), auto = /^(スイング|パット) \d/.test(t.value) || !t.value;
  if (auto) t.value = `${putt ? 'パット' : 'スイング'} ${new Date().toLocaleString('ja-JP', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })}`;
  const v = $('#import-video'); if (putt && v.readyState >= 1) impToStart(); else drawImpTaps();
  impSaveLabel();
}
$('#imp-club').addEventListener('change', e => Pref.set('club', e.target.value));
$('[data-seg="kind"]').addEventListener('click', () => { Pref.set('kind', segVal('kind')); applyKind(); });
// 解析用の小さめの画像に動画のコマを描く
function procCanvas(v) {
  const s = Math.min(1, PROC_W / Math.max(v.videoWidth, v.videoHeight, 1));
  const w = Math.max(2, Math.round(v.videoWidth * s)), h = Math.max(2, Math.round(v.videoHeight * s));
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  return { cv, ctx: cv.getContext('2d', { willReadFrequently: true }), w, h };
}
function grabNow(v, P) { P.ctx.drawImage(v, 0, 0, P.w, P.h); return P.ctx.getImageData(0, 0, P.w, P.h); }
// 開始位置のコマを出して、ボールを自動で探す
async function impToStart() {
  const v = $('#import-video'); if (!isPuttImport()) return;
  try { await waitMeta(v); } catch (e) { return; }
  await seek(v, +$('#trim-start').value);
  IMP.proc = procCanvas(v);
  try {
    const M = Putt.maps(grabNow(v, IMP.proc));
    IMP.auto = Putt.autoBall(M, IMP.ballTap);
    if (IMP.ballTap && IMP.auto) IMP.ballTap = [IMP.auto.x, IMP.auto.y];
  } catch (e) { console.warn(e); IMP.auto = null; }
  if (!IMP.auto) IMP.mode = 'ball';
  drawImpTaps();
}
function drawImpTaps() {
  const cv = $('#import-canvas'); const { c, W, H } = prepCanvas(cv);
  const putt = isPuttImport(); cv.style.pointerEvents = putt ? 'auto' : 'none';
  $('#imp-tap-ball').classList.toggle('on', IMP.mode === 'ball'); $('#imp-tap-head').classList.toggle('on', IMP.mode === 'head');
  $('#imp-tap-ball').classList.toggle('set', !!IMP.auto); $('#imp-tap-head').classList.toggle('set', !!IMP.headTap);
  if (!putt || !IMP.proc) return;
  const v = $('#import-video'); const atStart = Math.abs(v.currentTime - +$('#trim-start').value) < 0.06;
  const sx = W / IMP.proc.w, sy = H / IMP.proc.h;
  $('#imp-tap-info').textContent = (IMP.auto ? `ボール：${IMP.ballTap ? '指定した位置' : '自動で検出'}（直径 約${IMP.auto.d.toFixed(0)}ピクセル）。` : 'ボール：見つかりません。「ボール」を選んで、ボールをタップしてください。')
    + (IMP.headTap ? ' ヘッド：指定済み。' : ' ヘッド：「パターのヘッド」を選んで、ヘッドの真ん中をタップしてください。');
  if (!atStart) return; // 終了位置を動かしている間は印を出さない
  c.save(); c.lineWidth = 2.5;
  if (IMP.auto) {
    c.strokeStyle = '#f5d33c'; c.beginPath(); c.arc(IMP.auto.x * sx, IMP.auto.y * sy, Math.max(6, IMP.auto.d / 2 * sx + 3), 0, Math.PI * 2); c.stroke();
    label(c, 'ボール', IMP.auto.x * sx, IMP.auto.y * sy - IMP.auto.d * sy - 8, !IMP.headTap || IMP.headTap[0] > IMP.auto.x);
  }
  if (IMP.headTap) {
    const d = IMP.auto ? IMP.auto.d : IMP.proc.w * 0.03; const r = d * 1.1;
    c.strokeStyle = '#5ec8f2'; c.strokeRect((IMP.headTap[0] - r) * sx, (IMP.headTap[1] - r) * sy, r * 2 * sx, r * 2 * sy);
    c.fillStyle = '#5ec8f2'; c.beginPath(); c.arc(IMP.headTap[0] * sx, IMP.headTap[1] * sy, 3, 0, Math.PI * 2); c.fill();
  }
  c.restore();
}
$('#imp-tap-ball').onclick = () => { IMP.mode = 'ball'; drawImpTaps(); };
$('#imp-tap-head').onclick = () => { IMP.mode = 'head'; drawImpTaps(); };
$('#import-canvas').addEventListener('pointerdown', async e => {
  if (!isPuttImport() || !IMP.proc) return; e.preventDefault();
  const v = $('#import-video'); const st = +$('#trim-start').value;
  if (Math.abs(v.currentTime - st) > 0.06) { await impToStart(); toast('開始位置のコマに戻しました。もう一度タップしてください'); return; }
  const p = norm(e, $('#import-canvas')); const q = [p[0] * IMP.proc.w, p[1] * IMP.proc.h];
  if (IMP.mode === 'ball') {
    const M = Putt.maps(grabNow(v, IMP.proc)); const b = Putt.autoBall(M, q);
    if (!b) { toast('そこにボールが見つかりませんでした。ボールの真ん中をタップしてください'); return; }
    IMP.ballTap = [b.x, b.y]; IMP.auto = b; IMP.mode = 'head';
  } else {
    IMP.headTap = q;
    if (IMP.auto && Math.hypot(q[0] - IMP.auto.x, q[1] - IMP.auto.y) < IMP.auto.d * 0.6) toast('ボールの上をタップしています。ボールに重ならないヘッドの真ん中をタップしてください', 4000);
  }
  drawImpTaps();
});
$('[data-seg="pslow"]').addEventListener('click', () => Pref.set('putt.slow', +segVal('pslow')));

async function analyzePuttImport() {
  const v = $('#import-video');
  if (!IMP.proc) await impToStart();
  if (!IMP.auto) { toast('ボールが見つかりません。「ボール」を選んでボールをタップしてください', 4000); IMP.mode = 'ball'; drawImpTaps(); return; }
  if (!IMP.headTap) { toast('「パターのヘッド」を選んで、ヘッドの真ん中をタップしてください', 4000); IMP.mode = 'head'; drawImpTaps(); return; }
  analyzing = true; cancelFlag = false;
  $('#btn-analyze').disabled = true; $('#btn-cancel').style.display = ''; $('#imp-progress').style.display = 'block';
  const prog = (r, s) => { $('#imp-bar').style.width = `${Math.round(r * 100)}%`; $('#imp-status').textContent = s; };
  try {
    await waitMeta(v);
    const start = +$('#trim-start').value, end = Math.min(+$('#trim-end').value, (v.duration || 0) - 0.01);
    const t0 = performance.now(); const P = procCanvas(v);
    // 60コマ/秒で読む（30コマの動画で同じコマが続くときは putt.js 側で飛ばす）
    // コマの境目ちょうどの時刻は前後どちらのコマになるか決まらないので、1/120秒ずらして読む
    const times = []; for (let k = 0; start + (k + 0.5) / 60 <= end + 1e-6; k++) times.push(start + (k + 0.5) / 60);
    // 実際に表示されたコマの時刻を使う（速さの計算がコマの読み違いでずれないように）
    const grab = async t => { const mt = await seekFrame(v, t); return { img: grabNow(v, P), t: mt ?? t }; };
    const tr = await Putt.trackPutt({ grab, times, ballTap: [IMP.auto.x, IMP.auto.y], headTap: IMP.headTap, onProgress: prog, isCancelled: () => cancelFlag });
    const old = IMP.redo;
    const rec = {
      id: old ? old.id : newId(), createdAt: old ? old.createdAt : Date.now(), kind: 'putt', title: $('#imp-title').value.trim() || 'パット',
      hand: segVal('hand'), slow: +segVal('pslow'), start, end, fps: 60, ...tr,
      targetM: old ? old.targetM : Pref.get('putt.targetM', 2), actualM: old ? old.actualM : null, face: old ? old.face : null, targetAngle: old ? old.targetAngle : null,
    };
    prog(1, 'ストロボ写真を作っています…');
    try { rec.strobe = await makeStrobe(v, P, rec, grab); } catch (e) { console.warn('strobe', e); rec.strobe = null; }
    try {
      const c = document.createElement('canvas'); const s = 120 / Math.max(P.w, P.h); c.width = Math.round(P.w * s); c.height = Math.round(P.h * s);
      if (rec.strobe) { const im = await loadImage(rec.strobe); c.getContext('2d').drawImage(im, 0, 0, c.width, c.height); }
      else { await seek(v, start); c.getContext('2d').drawImage(v, 0, 0, c.width, c.height); }
      rec.thumb = c.toDataURL('image/jpeg', 0.7);
    } catch (e) { rec.thumb = null; }
    await Store.putVideo(rec.id, importFile); await Store.put(rec);
    toast(`解析が終わりました（${((performance.now() - t0) / 1000).toFixed(0)}秒）`);
    openPutt(rec);
  } catch (e) {
    if (e.message === 'cancel') toast('キャンセルしました'); else { console.error(e); toast(e.message || '解析に失敗しました', 5000); }
    $('#imp-progress').style.display = 'none';
  } finally {
    analyzing = false; $('#btn-analyze').disabled = false; $('#btn-cancel').style.display = 'none';
  }
}
function loadImage(src) { return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; }); }
// ストロボ（連続写真）：ヘッドが動いている間の約9コマと、転がるボールが重ならない間隔のコマを、動かない背景（中央値）に重ねる
async function makeStrobe(v, P, rec, grab) {
  const m = Putt.puttMetrics(rec, {}); const n = rec.frames.length; const d0 = rec.d0;
  const idx = new Set(); const hp = m.hp;
  if (hp && hp.start != null && hp.hs.length) {
    const a = hp.hs[hp.start].i, b = hp.hs[hp.fin != null && hp.fin >= 0 ? hp.fin : hp.hs.length - 1].i;
    for (let j = 0; j < 9; j++) idx.add(Math.round(a + (b - a) * j / 8));
  }
  if (m.bp.pts) {
    let last = null, nb = 0;
    for (const q of m.bp.pts) {
      if (q.s < d0 * 1.2) continue;
      if (!last || Math.hypot(q.p[0] - last[0], q.p[1] - last[1]) >= d0 * 1.6) { idx.add(q.i); last = q.p; if (++nb >= 7) break; }
    }
  }
  if (!idx.size) return null;
  const pts = [];
  for (const f of rec.frames) { if (f.b) pts.push(f.b); }
  if (hp && hp.start != null) for (const q of hp.hs) pts.push(q.p);
  const xs = pts.map(q => q[0]), ys = pts.map(q => q[1]); const pad = d0 * 1.8;
  const roi = [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
  const bgs = [];
  const at = async t => (await grab(t + FRAME_EPS)).img;
  for (let j = 0; j < 9; j++) bgs.push(await at(rec.frames[Math.round((n - 1) * j / 8)].t));
  const shots = [];
  for (const i of [...idx].sort((a, b) => a - b)) shots.push(await at(rec.frames[i].t));
  const out = Putt.strobe(bgs, shots, roi);
  const c = document.createElement('canvas'); c.width = out.width; c.height = out.height; c.getContext('2d').putImageData(out, 0, 0);
  return c.toDataURL('image/jpeg', 0.85);
}

// ----- パター分析画面 -----
const PT = { rec: null, m: null, idx: 0, view: 'strobe', tool: 'none', raf: 0, img: null, draft: null, drag: null };
const dirLabel = v => v == null ? '—' : Math.abs(v) < 0.05 ? '0.0°' : `${v > 0 ? '右' : '左'} ${Math.abs(v).toFixed(1)}°`;
function puttOpt(rec) { return { stimpFt: Pref.get('putt.stimpFt', 9), targetM: rec.targetM || Pref.get('putt.targetM', 2), actualM: rec.actualM || null }; }
function puttLine(r) {
  try { const m = Putt.puttMetrics(r, puttOpt(r)); return [m.launch != null ? `打ち出し ${dirLabel(m.launch)}` : '', m.ballSpeed ? `${m.ballSpeed.toFixed(2)}m/s` : ''].filter(Boolean).join(' · ') || 'パター'; } catch (e) { return 'パター'; }
}
// インパクトの時刻（ボールが動き出した時刻）に一番近いコマ
function puttImpactIdx(rec, m) {
  const t = m.bp.tImp ?? m.hp?.tImp; if (t == null) return null;
  return frameIndexAt(rec, rec.start + t * (rec.slow || 1));
}
async function openPutt(rec) {
  leaveCurrent(); freeURLs(); PT.rec = rec; PT.draft = null; PT.img = null;
  PT.view = rec.strobe ? 'strobe' : 'video';
  show('v-putt'); $('#pt-title').textContent = rec.title;
  const v = $('#pt-video'); const blob = await Store.video(rec.id);
  if (!blob) { toast('動画が見つかりません'); goHome(); return; }
  v.src = blobURL(blob); v.playbackRate = +$('#pt-rate').value;
  fitStage($('#pt-stage'), rec.w, rec.h);
  $('#pt-scrub').max = rec.frames.length - 1;
  if (rec.strobe) loadImage(rec.strobe).then(im => { if (PT.rec === rec) { PT.img = im; drawPutt(); } }).catch(() => {});
  computePutt(); setPtTool('none'); setPtView(PT.view); renderPutt();
  try { await waitMeta(v); } catch (e) { toast(e.message); }
  await ptGoto(0);
  leaveHook = () => { v.pause(); cancelAnimationFrame(PT.raf); };
}
function computePutt() { PT.m = Putt.puttMetrics(PT.rec, puttOpt(PT.rec)); }
function setPtView(view) {
  PT.view = view === 'strobe' && PT.rec.strobe ? 'strobe' : 'video';
  $$('#pt-views button').forEach(b => { b.classList.toggle('on', b.dataset.view === PT.view); if (b.dataset.view === 'strobe') b.disabled = !PT.rec.strobe; });
  const strobe = PT.view === 'strobe';
  $('#pt-video').style.visibility = strobe ? 'hidden' : 'visible';
  $('#pt-bar').style.display = strobe ? 'none' : ''; $('#pt-scrubrow').style.display = strobe ? 'none' : '';
  if (strobe) { $('#pt-video').pause(); $('#pt-play').textContent = '再生'; }
  drawPutt();
}
$('#pt-views').addEventListener('click', e => { const b = e.target.closest('button'); if (b && !b.disabled) setPtView(b.dataset.view); });
async function ptGoto(i) {
  const rec = PT.rec; PT.idx = Math.max(0, Math.min(rec.frames.length - 1, i));
  const v = $('#pt-video'); v.pause(); $('#pt-play').textContent = '再生';
  $('#pt-scrub').value = PT.idx; drawPutt(); ptTime();
  await seek(v, rec.frames[PT.idx].t + FRAME_EPS); drawPutt();
}
function ptTime() { const r = PT.rec; $('#pt-time').textContent = `${F.sec((r.frames[PT.idx].t - r.start) / (r.slow || 1))} · ${PT.idx + 1}/${r.frames.length}`; }
$('#pt-prev').onclick = () => ptGoto(PT.idx - 1);
$('#pt-next').onclick = () => ptGoto(PT.idx + 1);
$('#pt-scrub').addEventListener('input', e => ptGoto(+e.target.value));
$('#pt-rate').onchange = e => { $('#pt-video').playbackRate = +e.target.value; };
$('#pt-play').onclick = async () => {
  const v = $('#pt-video'), rec = PT.rec;
  if (!v.paused) { v.pause(); $('#pt-play').textContent = '再生'; return; }
  if (PT.idx >= rec.frames.length - 1) await seek(v, rec.frames[0].t);
  v.playbackRate = +$('#pt-rate').value;
  try { await v.play(); } catch (e) { toast('再生できませんでした'); return; }
  $('#pt-play').textContent = '停止';
  const endT = rec.frames[rec.frames.length - 1].t;
  const loop = () => {
    if (v.paused) return;
    if (v.currentTime >= endT) { v.pause(); PT.idx = rec.frames.length - 1; $('#pt-play').textContent = '再生'; }
    else PT.idx = frameIndexAt(rec, v.currentTime);
    $('#pt-scrub').value = PT.idx; drawPutt(); ptTime();
    PT.raf = requestAnimationFrame(loop);
  };
  PT.raf = requestAnimationFrame(loop);
};
function drawPutt() {
  const rec = PT.rec, m = PT.m; if (!rec || !m) return;
  const { c, W, H } = prepCanvas($('#pt-canvas'));
  const strobe = PT.view === 'strobe';
  if (strobe && PT.img) c.drawImage(PT.img, 0, 0, W, H);
  const sx = W / rec.w, sy = H / rec.h, S = q => [q[0] * sx, q[1] * sy];
  const upto = strobe ? rec.frames.length - 1 : PT.idx;
  const p0 = m.bp.p0, u = m.u;
  c.save(); c.lineCap = 'round'; c.lineJoin = 'round';
  // 目標線（白の点線、ボールの位置を通る）
  const e1 = rayToEdge(p0, [p0[0] + u[0], p0[1] + u[1]], rec.w, rec.h), e0 = rayToEdge(p0, [p0[0] - u[0], p0[1] - u[1]], rec.w, rec.h);
  c.strokeStyle = 'rgba(255,255,255,.85)'; c.lineWidth = 1.5; c.setLineDash([7, 6]);
  c.beginPath(); c.moveTo(...S(e0)); c.lineTo(...S(e1)); c.stroke(); c.setLineDash([]);
  // ヘッドの軌跡（青）
  c.strokeStyle = '#5ec8f2'; c.lineWidth = 2.5; c.beginPath(); let on = false;
  for (let i = 0; i <= upto; i++) { const h = rec.frames[i].h; if (!h) continue; const q = S(h); if (!on) { c.moveTo(...q); on = true; } else c.lineTo(...q); }
  c.stroke();
  const hp = m.hp;
  if (hp && hp.top != null && hp.hs[hp.top] && hp.hs[hp.top].i <= upto) { const q = S(hp.hs[hp.top].p); c.fillStyle = '#5ec8f2'; c.beginPath(); c.arc(...q, 4, 0, Math.PI * 2); c.fill(); }
  // ボールの打ち出し方向（黄）と、転がった位置
  const launched = m.bp.launch >= 0 && (strobe || upto >= m.bp.launch);
  if (m.bp.dir && launched) {
    const e = rayToEdge(p0, [p0[0] + m.bp.dir[0], p0[1] + m.bp.dir[1]], rec.w, rec.h);
    c.strokeStyle = '#f5d33c'; c.lineWidth = 2.5; c.beginPath(); c.moveTo(...S(p0)); c.lineTo(...S(e)); c.stroke();
    const lp = S([p0[0] + (e[0] - p0[0]) * 0.55, p0[1] + (e[1] - p0[1]) * 0.55]);
    label(c, `打ち出し ${dirLabel(m.launch)}`, lp[0] - 40, lp[1] + (m.launch > 0 ? -14 : 30));
  }
  c.strokeStyle = 'rgba(245,211,60,.9)'; c.lineWidth = 1.5;
  if (!strobe) for (let i = 0; i <= upto; i++) { const b = rec.frames[i].b; if (!b) continue; if (i !== upto && i % 2) continue; c.beginPath(); c.arc(...S(b), Math.max(2, rec.d0 / 2 * sx), 0, Math.PI * 2); c.stroke(); }
  // フェース線（オレンジ）
  const face = PT.draft || rec.face;
  if (face) {
    c.strokeStyle = '#ff9b4a'; c.lineWidth = 3; c.beginPath(); c.moveTo(...S(face[0])); c.lineTo(...S(face[1])); c.stroke();
    if (!PT.draft && m.faceSrc === 'line') { const q = S(face[1]); label(c, `フェース ${dirLabel(m.face)}`, q[0] + 6, q[1]); }
  }
  c.restore();
}
function setPtTool(t) {
  PT.tool = t; PT.draft = null; $$('#pt-tools [data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
  if (PT.rec) drawPutt();
}
$('#pt-tools').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b || !PT.rec) return; const rec = PT.rec;
  if (b.dataset.tool) {
    setPtTool(b.dataset.tool);
    if (b.dataset.tool === 'target') toast('ボールから目標の方向へ指でなぞってください。水平に近いときは水平に合わせます', 4000);
    if (b.dataset.tool === 'face') {
      const i = puttImpactIdx(rec, PT.m); setPtView('video');
      if (i != null) await ptGoto(Math.max(0, i - 1));
      toast('インパクト直前のコマで、フェース（ボールに当たる面）に沿って指でなぞってください', 4500);
    }
    return;
  }
  if (b.id === 'pt-face-clear') { rec.face = null; await Store.put(rec); computePutt(); renderPutt(); drawPutt(); }
  if (b.id === 'pt-redo') {
    const blob = await Store.video(rec.id); if (!blob) return;
    leaveCurrent();
    openImport(new File([blob], blob.name || 'putt.mp4', { type: blob.type || 'video/mp4' }), { kind: 'putt', trimStart: rec.start, trimEnd: rec.end, title: rec.title, redo: rec });
    toast('ボールとヘッドの位置を確かめて「解析する」を押してください', 4000);
  }
});
const cvP = $('#pt-canvas');
const ptPoint = e => { const p = norm(e, cvP); return [p[0] * PT.rec.w, p[1] * PT.rec.h]; };
function setTargetFrom(q) {
  const p0 = PT.m.bp.p0; if (Math.hypot(q[0] - p0[0], q[1] - p0[1]) < PT.rec.d0) return;
  let a = Math.atan2(q[1] - p0[1], q[0] - p0[0]);
  for (const h of [0, Math.PI, -Math.PI]) if (Math.abs(a - h) < 0.7 * Math.PI / 180) a = h === -Math.PI ? Math.PI : h; // 水平に吸着
  PT.rec.targetAngle = a; computePutt(); drawPutt();
}
cvP.addEventListener('pointerdown', e => {
  if (!PT.rec) return; e.preventDefault(); cvP.setPointerCapture(e.pointerId);
  if (PT.tool === 'target') { PT.drag = { target: true }; setTargetFrom(ptPoint(e)); return; }
  if (PT.tool === 'face') { const q = ptPoint(e); PT.draft = [q, q]; drawPutt(); return; }
  if (PT.view === 'video') PT.drag = { x: e.clientX, idx: PT.idx };
});
cvP.addEventListener('pointermove', e => {
  if (!PT.rec) return;
  if (PT.tool === 'target') { if (PT.drag) setTargetFrom(ptPoint(e)); return; }
  if (PT.tool === 'face') { if (PT.draft) { PT.draft[1] = ptPoint(e); drawPutt(); } return; }
  if (!PT.drag) return;
  const ni = Math.max(0, Math.min(PT.rec.frames.length - 1, PT.drag.idx + Math.round((e.clientX - PT.drag.x) / 10)));
  if (ni !== PT.idx) { PT.idx = ni; $('#pt-scrub').value = ni; drawPutt(); ptTime(); const v = $('#pt-video'); v.pause(); if (!v.seeking) v.currentTime = PT.rec.frames[ni].t + FRAME_EPS; }
});
cvP.addEventListener('pointerup', async () => {
  if (!PT.rec) return; const rec = PT.rec;
  if (PT.tool === 'target') { PT.drag = null; await Store.put(rec); renderPutt(); return; }
  if (PT.tool === 'face') {
    const d = PT.draft; PT.draft = null;
    if (d && Math.hypot(d[1][0] - d[0][0], d[1][1] - d[0][1]) > rec.d0 * 0.5) { rec.face = d.map(q => [+q[0].toFixed(1), +q[1].toFixed(1)]); await Store.put(rec); computePutt(); renderPutt(); }
    drawPutt(); return;
  }
  if (PT.drag) { const i = PT.idx; PT.drag = null; ptGoto(i); }
});
function renderPutt() {
  const rec = PT.rec, m = PT.m, o = puttOpt(rec), el = $('#pt-metrics'); const rh = rec.hand !== 'left';
  const big = (k, v, unit, cls = '') => `<div class="${cls}"><span class="k">${esc(k)}</span><b>${esc(v)}${unit ? `<small>${esc(unit)}</small>` : ''}</b></div>`;
  const adv = [];
  if (!m.bp.dir) adv.push(['ボールの転がりを追えませんでした。ボールが白くはっきり映るように撮るか、「解析をやり直す」でボールの位置を指定してください。', 'caution']);
  if (!m.club) adv.push(['ヘッドの動きを追えませんでした。「解析をやり直す」で、ヘッドの真ん中（模様のある所）をタップし直してください。', 'caution']);
  if (m.launch != null) {
    const cm = Math.abs((o.targetM || 2) * Math.tan(m.launch * Math.PI / 180) * 100);
    if (Math.abs(m.launch) <= 1) adv.push([`打ち出しは目標線から±1°以内です（${(o.targetM || 2).toFixed(1)}mで約${cm.toFixed(0)}cmのずれ）。`, 'good']);
    else adv.push([`打ち出しが目標の${m.launch > 0 ? '右' : '左'}へ${Math.abs(m.launch).toFixed(1)}°ずれています。${(o.targetM || 2).toFixed(1)}m先で約${cm.toFixed(0)}cmのずれになります。`, 'caution']);
  }
  if (m.tempo) {
    if (m.tempo.ratio >= 1.6 && m.tempo.ratio <= 2.6) adv.push([`テンポ比 ${m.tempo.ratio.toFixed(1)}:1 は、目安とされる2:1前後です。`, 'good']);
    else adv.push([`テンポ比が ${m.tempo.ratio.toFixed(1)}:1 です。バックストロークとフォワードストロークの時間の比は2:1前後が目安とされています。`, 'caution']);
  }
  const inout = m.path == null ? '' : Math.abs(m.path) < 0.5 ? '（ほぼまっすぐ）' : ((m.path > 0) === rh ? '（インサイド・アウト）' : '（アウトサイド・イン）');
  const openClose = m.face == null ? '' : Math.abs(m.face) < 0.5 ? '（スクエア）' : ((m.face > 0) === rh ? '（開き）' : '（閉じ）');
  const st = m.stop;
  const rows = [
    { t: 'フェース角', v: dirLabel(m.face), d: `${openClose}${m.faceSrc === 'line' ? 'インパクトで引いたフェース線から' : '打ち出し方向と軌道からの推定。「フェース線を引く」で実測できます'}` },
    { t: 'ヘッドの軌道', v: dirLabel(m.path), d: `${inout}インパクト前のヘッドの進む向き（目安）` },
    { t: 'ミート率', v: m.smash ? m.smash.toFixed(2) : '—', d: 'ボール速度 ÷ ヘッド速度' },
    { t: 'バックストロークの幅', v: m.hp && m.hp.backLen != null ? `${(m.hp.backLen / 10).toFixed(0)}cm` : '—', d: 'アドレスの位置から（目標線の方向）' },
    { t: 'フォローの幅', v: m.hp && m.hp.follow != null ? `${(m.hp.follow / 10).toFixed(0)}cm` : '—', d: 'インパクトの位置から（目標線の方向）' },
  ];
  const res = st ? [
    { t: '距離の過不足', v: `${Math.abs(st.long * 100).toFixed(0)}cm ${st.long >= 0 ? 'オーバー' : 'ショート'}`, d: st.src === 'actual' ? '実際の距離から' : '理論距離から' },
    { t: '左右のずれ', v: Math.abs(st.side * 100) < 0.5 ? 'なし' : `${st.side > 0 ? '右' : '左'} ${Math.abs(st.side * 100).toFixed(0)}cm`, d: '止まる位置で、目標線から' },
    { t: '誤差（カップまで）', v: `${(st.err * 100).toFixed(0)}cm`, d: '止まる位置から目標までの直線距離' },
  ] : [];
  el.innerHTML = `<div class="pt-big">${big('打ち出し方向', dirLabel(m.launch), '', 'hl')}${big('ボール速度', m.ballSpeed ? m.ballSpeed.toFixed(2) : '—', 'm/s')}${big('理論距離', m.theory ? m.theory.toFixed(2) : '—', 'm')}${big('ヘッド速度', m.club ? m.club.toFixed(2) : '—', 'm/s')}</div>`
    + (m.tempo ? `<div class="tempo"><div><span class="mute">バック</span><b>${m.tempo.back.toFixed(2)}</b><span class="mute">秒</span></div><div><span class="mute">フォワード</span><b>${m.tempo.down.toFixed(2)}</b><span class="mute">秒</span></div><div><span class="mute">テンポ比</span><b>${m.tempo.ratio.toFixed(1)}</b><span class="mute">: 1</span></div></div>` : '')
    + adv.map(([t, lv]) => `<div class="adv ${lv}">${esc(t)}</div>`).join('')
    + `<h3>ストローク</h3>` + rows.map(i => itemHTML({ ...i, lv: '' })).join('')
    + `<h3>目標との比較</h3><div class="pt-set"><label>目標距離<span class="row"><input type="number" id="pt-target" inputmode="decimal" min="0.3" max="30" step="0.1" value="${esc(o.targetM)}">m</span></label>`
    + `<label>グリーンの速さ<span class="row"><input type="number" id="pt-stimp" inputmode="decimal" min="5" max="15" step="0.5" value="${esc(o.stimpFt)}">ft</span></label>`
    + `<label>実際の距離（任意）<span class="row"><input type="number" id="pt-actual" inputmode="decimal" min="0" max="30" step="0.01" value="${esc(rec.actualM || '')}" placeholder="—">m</span></label></div>`
    + res.map(i => itemHTML({ ...i, lv: '' })).join('')
    + (rec.actualM && m.ballSpeed ? `<div class="row" style="margin:6px 0"><button id="pt-cal" class="grow">実際の距離でグリーンの速さを補正（${Putt.stimpFromActual(m.ballSpeed, rec.actualM).toFixed(1)}ft）</button></div>` : '')
    + `<p class="mute" style="margin-top:12px">理論距離は、ボール速度とグリーンの速さ（スティンプメーターのフィート）から計算した目安です。マットや芝の状態で変わるので、実際に転がった距離を入れて「補正」すると、そのグリーンに合わせられます（補正した速さは次のパットにも使われます）。</p>`
    + `<p class="mute">長さはボールの直径（42.67mm）を基準にしています。真上から撮れていないと、角度や長さがずれます。打ち出し方向・ボール速度は比較的正確で、ヘッドの軌道とフェース角（推定）は目安です。</p>`;
}
$('#pt-metrics').addEventListener('change', async e => {
  const rec = PT.rec; if (!rec) return; const v = parseFloat(e.target.value);
  if (e.target.id === 'pt-target') { if (v >= 0.3 && v <= 30) { rec.targetM = v; Pref.set('putt.targetM', v); await Store.put(rec); } else toast('目標距離は0.3〜30mで入力してください'); }
  else if (e.target.id === 'pt-stimp') { if (v >= 5 && v <= 15) Pref.set('putt.stimpFt', v); else toast('グリーンの速さは5〜15フィートで入力してください'); }
  else if (e.target.id === 'pt-actual') { rec.actualM = v > 0 && v <= 30 ? v : null; await Store.put(rec); }
  else return;
  computePutt(); renderPutt(); drawPutt();
});
$('#pt-metrics').addEventListener('click', e => {
  if (e.target.id !== 'pt-cal' || !PT.rec) return;
  const ft = Putt.stimpFromActual(PT.m.ballSpeed, PT.rec.actualM);
  if (!(ft >= 3 && ft <= 20)) { toast('補正できる範囲（3〜20フィート）を超えています。距離を確かめてください', 4500); return; }
  Pref.set('putt.stimpFt', +ft.toFixed(1)); computePutt(); renderPutt(); toast(`グリーンの速さを ${ft.toFixed(1)}ft にしました`);
});
$('#pt-delete').onclick = () => sheet('このパットを削除しますか？', '取り込んだ動画と解析結果が消えます。元に戻せません。写真アプリの元の動画は消えません。', [
  { label: '削除する', cls: 'danger', fn: async () => { await Store.remove(PT.rec.id); leaveCurrent(); goHome(); toast('削除しました'); } },
]);
$('#pt-export').onclick = () => { if (PT.rec) exportSwings([PT.rec], '1putt'); };

// ---------- 比較 ----------
const C = { a: null, b: null, p: 0, raf: 0, overlay: false, phase: 'top', busyB: false };
async function openCompare(a, b) {
  await ensureFixed(a); await ensureFixed(b);
  leaveCurrent(); freeURLs(); C.a = a; C.b = b; C.p = 0; show('v-compare');
  const va = $('#cmp-va'), vb = $('#cmp-vb');
  const [ba, bb] = await Promise.all([Store.video(a.id), Store.video(b.id)]);
  va.src = blobURL(ba); vb.src = blobURL(bb);
  fitStage($('#cmp-stage-a'), a.w, a.h, 50); fitStage($('#cmp-stage-b'), b.w, b.h, 50);
  $('#cmp-phases').innerHTML = PHASES.map((p, i) => `<button data-p="${i}">${PHASE_LABEL[p]}</button>`).join('');
  // 動画の左上に、どのクラブで打ったかを出す
  for (const [k, r] of [['a', a], ['b', b]]) $(`#cmp-lbl-${k}`).innerHTML = `${k.toUpperCase()}<span class="club">${esc(clubLabel(r))}</span>`;
  renderCompareTable();
  try { await Promise.all([waitMeta(va), waitMeta(vb)]); } catch (e) { toast(e.message); }
  await cmpGoto(0);
  leaveHook = () => { va.pause(); vb.pause(); cancelAnimationFrame(C.raf); };
}
async function cmpGoto(p) {
  C.p = Math.max(0, Math.min(3, p)); const va = $('#cmp-va'), vb = $('#cmp-vb'); va.pause(); $('#cmp-play').textContent = '再生';
  $('#cmp-scrub').value = C.p;
  await Promise.all([seek(va, timeAtProgress(C.a, C.p)), seek(vb, timeAtProgress(C.b, C.p))]);
  drawCompare();
}
function drawCompare() {
  const va = $('#cmp-va'), vb = $('#cmp-vb');
  const ia = frameIndexAt(C.a, va.currentTime), ib = frameIndexAt(C.b, vb.currentTime);
  const A1 = prepCanvas($('#cmp-ca')), B1 = prepCanvas($('#cmp-cb'));
  drawSkeleton(A1.c, C.a.frames[ia].p, A1.W, A1.H, { width: 2 });
  drawSkeleton(B1.c, C.b.frames[ib].p, B1.W, B1.H, { width: 2 });
  if (C.overlay) {
    const pa = alignToA(C.b.frames[ib].p);
    if (pa) drawSkeleton(A1.c, pa, A1.W, A1.H, { width: 2, alpha: 0.9, colorL: '#ff6bd6', colorR: '#ff6bd6' });
  }
}
// B の骨格を、アドレス時の腰の位置と体幹の長さで A の画面に合わせる
function alignToA(pb) {
  const a = C.a, b = C.b; const fa = a.frames[a.phases.address ?? 0], fb = b.frames[b.phases.address ?? 0];
  const ga = geo(fa, a.w, a.h), gb = geo(fb, b.w, b.h); const ha = ga.hip(), hb = gb.hip(), ta = ga.torso(), tb = gb.torso();
  if (!ha || !hb || !ta || !tb) return null; const s = ta / tb;
  return pb.map(q => q ? [(ha[0] + (q[0] * b.w - hb[0]) * s) / a.w, (ha[1] + (q[1] * b.h - hb[1]) * s) / a.h, q[2]] : null);
}
function renderCompareTable() {
  const rows = compareRows(C.a, C.b, C.phase); const ta = tempo(C.a), tb = tempo(C.b);
  const tr = (t, x, y) => `<tr><td>${esc(t)}</td><td>${esc(x)}</td><td>${esc(y)}</td></tr>`;
  $('#cmp-metrics').innerHTML = (CLUBS[C.a.club] && CLUBS[C.b.club] && C.a.club !== C.b.club ? `<p class="adv caution">クラブが違う2本です（A：${esc(clubLabel(C.a))}、B：${esc(clubLabel(C.b))}）。同じクラブ同士で比べると違いが分かりやすくなります。</p>` : '')
    + `<h3>テンポ</h3><table><thead><tr><th></th><th>A</th><th>B</th></tr></thead><tbody>`
    + tr('クラブ', clubLabel(C.a), clubLabel(C.b)) + tr('バックスイング', ta ? F.sec(ta.back) : '—', tb ? F.sec(tb.back) : '—') + tr('ダウンスイング', ta ? F.sec(ta.down) : '—', tb ? F.sec(tb.down) : '—') + tr('テンポ比', ta ? `${ta.ratio.toFixed(1)}:1` : '—', tb ? `${tb.ratio.toFixed(1)}:1` : '—')
    + `</tbody></table><h3>局面ごとの数値</h3><div class="chips" style="padding:0 0 6px">${PHASES.map(p => `<button data-cph="${p}" class="${p === C.phase ? 'on' : ''}">${PHASE_LABEL[p]}</button>`).join('')}</div><table><thead><tr><th></th><th>A</th><th>B</th></tr></thead><tbody>${rows.map(r => tr(...r)).join('')}</tbody></table>`
    + `<p class="mute">A：${esc(C.a.title)}<br>B：${esc(C.b.title)}</p>` + (C.a.angle !== C.b.angle ? `<p class="adv caution">撮影方向が違う2本です。数値の比較は同じ方向で撮った動画同士で行ってください。</p>` : '');
}
$('#cmp-metrics').addEventListener('click', e => { const b = e.target.closest('[data-cph]'); if (b) { C.phase = b.dataset.cph; renderCompareTable(); } });
$('#cmp-phases').addEventListener('click', e => { const b = e.target.closest('[data-p]'); if (b) cmpGoto(+b.dataset.p); });
$('#cmp-scrub').addEventListener('input', e => cmpGoto(+e.target.value));
$('#cmp-overlay').onclick = () => { C.overlay = !C.overlay; $('#cmp-overlay').classList.toggle('on', C.overlay); drawCompare(); };
$('#cmp-swap').onclick = () => openCompare(C.b, C.a);
const cmpStep = d => { const i = frameIndexAt(C.a, $('#cmp-va').currentTime) + d; const f = C.a.frames[Math.max(0, Math.min(C.a.frames.length - 1, i))]; cmpGoto(progressAtTime(C.a, f.t)); };
$('#cmp-prev').onclick = () => cmpStep(-1);
$('#cmp-next').onclick = () => cmpStep(1);
$('#cmp-play').onclick = async () => {
  const va = $('#cmp-va'), vb = $('#cmp-vb');
  if (!va.paused) { va.pause(); $('#cmp-play').textContent = '再生'; return; }
  if (C.p >= 2.999) await cmpGoto(0);
  va.playbackRate = +$('#cmp-rate').value;
  try { await va.play(); } catch (e) { toast('再生できませんでした'); return; }
  $('#cmp-play').textContent = '停止';
  const endT = timeAtProgress(C.a, 3);
  const loop = () => {
    if (va.paused) return;
    C.p = progressAtTime(C.a, va.currentTime);
    if (va.currentTime >= endT) { va.pause(); C.p = 3; $('#cmp-play').textContent = '再生'; }
    const tb = timeAtProgress(C.b, C.p);
    if (!vb.seeking && Math.abs(vb.currentTime - tb) > 0.008) vb.currentTime = tb;
    $('#cmp-scrub').value = C.p; drawCompare();
    C.raf = requestAnimationFrame(loop);
  };
  C.raf = requestAnimationFrame(loop);
};

// ---------- 書き出し・読み込み（パソコンなど別の端末で見るため） ----------
// 1つのファイル（.swinglab）に「動画＋解析結果」をまとめる。外部サーバーは使わず、AirDrop・iCloud Drive などで受け渡す。
// ファイル名は英数字のみ（日本語名だとブラウザによって名前が崩れるため）
// 形式：先頭8バイト "SWLB0001" ／ 4バイト（リトルエンディアン）のJSONの長さ ／ JSON ／ 動画のバイト列を順に連結
const BUNDLE_MAGIC = 'SWLB0001';
async function makeBundle(recs) {
  const items = [], parts = []; let off = 0;
  for (const rec of recs) {
    const blob = await Store.video(rec.id);
    if (!blob) continue;
    items.push({ rec, video: { offset: off, size: blob.size, type: blob.type || 'video/mp4', name: blob.name || `${rec.id}.mp4` } });
    parts.push(blob); off += blob.size;
  }
  if (!items.length) throw new Error('書き出せる動画がありません');
  const json = new TextEncoder().encode(JSON.stringify({ app: 'SwingLab Web', version: 1, exportedAt: Date.now(), items }));
  const head = new Uint8Array(12); head.set(new TextEncoder().encode(BUNDLE_MAGIC)); new DataView(head.buffer).setUint32(8, json.length, true);
  return { blob: new Blob([head, json, ...parts], { type: 'application/octet-stream' }), count: items.length };
}
async function readBundle(file) {
  const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  if (head.length < 12 || new TextDecoder().decode(head.slice(0, 8)) !== BUNDLE_MAGIC) return null;
  const len = new DataView(head.buffer).getUint32(8, true);
  const meta = JSON.parse(new TextDecoder().decode(await file.slice(12, 12 + len).arrayBuffer()));
  const base = 12 + len;
  return meta.items.map(it => ({ rec: it.rec, video: new File([file.slice(base + it.video.offset, base + it.video.offset + it.video.size)], it.video.name, { type: it.video.type }) }));
}
function stamp() { const d = new Date(), z = n => String(n).padStart(2, '0'); return `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}`; }
async function exportSwings(recs, label) {
  toast('書き出しの準備をしています…', 60000);
  try {
    const { blob, count } = await makeBundle(recs);
    const file = new File([blob], `swinglab-${label}-${stamp()}.swinglab`, { type: 'application/octet-stream' });
    $('#toast').style.display = 'none';
    // iPhone は共有シート（AirDrop・ファイルに保存など）、パソコンは通常のダウンロード。
    // Safari の共有シートは「タップした直後」でないと開けない（ファイル作成を待つ間に権限が切れる）ため、
    // 準備ができたら確認シートを出し、そのボタンのタップで共有シートを開く。
    const data = { files: [file] };
    const mobile = /iPhone|iPad|Android/.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
    if (mobile && navigator.canShare?.(data)) {
      sheet(`${count}本の書き出しの準備ができました`, `${file.name}（${(file.size / 1048576).toFixed(1)}MB）。AirDropでパソコンへ送るか、「ファイルに保存」でiCloud Driveに保存してください。`, [
        { label: '共有する', cls: 'primary', fn: () => { navigator.share(data).catch(e => { if (e.name !== 'AbortError') { console.warn(e); toast(`共有できませんでした（${e.name}）。「ファイルとして保存」を試してください。`, 6000); } }); } },
        { label: 'ファイルとして保存', fn: () => download(file) },
      ]);
    } else download(file);
    return count;
  } catch (e) { console.error(e); toast(e.message || '書き出せませんでした', 5000); }
}
function download(file) {
  const u = URL.createObjectURL(file); const a = document.createElement('a'); a.href = u; a.download = file.name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 60000);
  toast(`${file.name} を保存しました`, 4000);
}
$('#btn-export-all').onclick = async () => {
  const list = await Store.all(); if (!list.length) { toast('書き出すスイングがありません'); return; }
  exportSwings(list.sort((a, b) => a.createdAt - b.createdAt), `${list.length}swings`);
};
$('#btn-export-one').onclick = () => { if (A.rec) exportSwings([A.rec], '1swing'); };
$('#bundle-input').addEventListener('change', async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  let items;
  try { items = await readBundle(f); } catch (err) { console.error(err); toast('ファイルを読み込めませんでした（壊れている可能性があります）', 5000); return; }
  if (!items) {
    // .swinglab ではなく動画が選ばれたときは通常の取り込みへ
    if ((f.type || '').startsWith('video/') || /\.(mov|mp4|m4v|webm)$/i.test(f.name)) { openImport(f); return; }
    toast('SwingLab の書き出しファイル（.swinglab）を選んでください', 5000); return;
  }
  const have = new Set((await Store.all()).map(r => r.id));
  const dup = items.filter(it => have.has(it.rec.id)).length;
  const run = async overwrite => {
    let n = 0;
    try {
      for (const it of items) {
        if (have.has(it.rec.id) && !overwrite) continue;
        await Store.putVideo(it.rec.id, it.video); await Store.put(it.rec); n++;
      }
      goHome(); toast(n ? `${n}本を読み込みました` : '新しいスイングはありませんでした', 4000);
    } catch (err) { console.error(err); goHome(); toast(`読み込みの途中で失敗しました（${n}本は保存済み）。空き容量を確認してください。`, 6000); }
  };
  if (!dup) { run(false); return; }
  sheet(`${items.length}本のうち${dup}本はすでにあります`, '「上書き」にすると、局面の修正や線をファイルの内容に置き換えます。「新しい分だけ」は、すでにあるスイングをそのまま残します。', [
    { label: '上書きする', cls: 'primary', fn: () => run(true) },
    { label: '新しい分だけ', fn: () => run(false) },
  ]);
});

window.addEventListener('resize', () => { if ($('#v-analysis').classList.contains('show')) drawAnalysis(); if ($('#v-putt').classList.contains('show')) drawPutt(); if ($('#v-import').classList.contains('show')) drawImpTaps(); if ($('#v-compare').classList.contains('show')) drawCompare(); if ($('#v-record').classList.contains('show')) recLayout(); });

// テスト用に公開
window.SwingLab = { fixSwaps, detectPhases, keyMetrics, summary, timeAtProgress, progressAtTime, Putt };

await Store.open();
goHome();
// 骨格検出モデルを先に読み込んでおく（失敗しても解析時に再試行）
getModel('full').catch(e => console.warn('model preload failed', e));
