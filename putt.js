// SwingLab Web — パター解析（真上から撮った動画）
// 画面や動画の読み込みは app.js が行い、ここでは1コマの画素（ImageData）から位置を求める計算と、指標の計算だけを行う。
// - ボール：白くて丸い塊。芝（緑）は R・G・B のどれかが低いので、RGB の最小値（白さ）で背景と分ける
// - ヘッド：アドレスのコマでタップした位置の見た目をテンプレートにして、正規化相互相関で追跡する
// - 縮尺：ボールの直径 42.67mm を基準に、1ピクセルが何mmかを求める
// - 理論距離：スティンプメーター（初速1.83m/sで転がった距離）と同じ減速をすると仮定して、初速から計算する

export const BALL_MM = 42.67;
export const STIMP_V = 1.83; // スティンプメーターの球の初速（m/s）
export const FT = 0.3048;

// ---------- 画素の前処理 ----------
// 白さ（RGBの最小値）と明るさ（輝度）を一度に作る
export function maps(img) {
  const { data, width: W, height: H } = img; const n = W * H;
  const wm = new Uint8Array(n), lum = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const r = data[j], g = data[j + 1], b = data[j + 2];
    wm[i] = r < g ? (r < b ? r : b) : (g < b ? g : b);
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  return { wm, lum, W, H };
}
// 2コマが同じコマか（30コマの動画を60コマで読むと同じコマが2回出るので、それを飛ばす）
// 動くのはヘッドとボールだけで画面のごく一部なので、平均ではなく「どこか1か所でも変わったか」で見る
export function sameFrame(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 5) if (Math.abs(a[i] - b[i]) > 1.5) return false;
  return true;
}

// ---------- ボール ----------
// 窓の中の白い塊を列挙する。しきい値は窓の中の背景（中央値）と最も白い部分の中間
export function findBlobs(M, x0, y0, x1, y1) {
  const { wm, W, H } = M;
  x0 = Math.max(0, Math.floor(x0)); y0 = Math.max(0, Math.floor(y0)); x1 = Math.min(W - 1, Math.ceil(x1)); y1 = Math.min(H - 1, Math.ceil(y1));
  const ww = x1 - x0 + 1, wh = y1 - y0 + 1; if (ww < 3 || wh < 3) return [];
  const hist = new Uint32Array(256); let cnt = 0;
  for (let y = y0; y <= y1; y += 2) for (let x = x0; x <= x1; x += 2) { hist[wm[y * W + x]]++; cnt++; }
  const pct = q => { let s = 0; for (let v = 0; v < 256; v++) { s += hist[v]; if (s >= cnt * q) return v; } return 255; };
  const bg = pct(0.5), hi = pct(0.9995); // 背景（中央値）と、最も白い部分
  if (hi - bg < 45) return [];
  const th = bg + (hi - bg) * 0.6;
  const lab = new Int32Array(ww * wh); const out = []; const stack = [];
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const li = (y - y0) * ww + (x - x0);
    if (lab[li] || wm[y * W + x] < th) continue;
    const id = out.length + 1; lab[li] = id; stack.push(li);
    let n = 0, sx = 0, sy = 0, sw = 0, bx0 = x, bx1 = x, by0 = y, by1 = y, peak = 0;
    while (stack.length) {
      const q = stack.pop(); const qx = q % ww, qy = (q / ww) | 0; const v = wm[(qy + y0) * W + qx + x0];
      n++; const wgt = v - bg; sx += (qx + x0) * wgt; sy += (qy + y0) * wgt; sw += wgt; if (v > peak) peak = v;
      if (qx + x0 < bx0) bx0 = qx + x0; if (qx + x0 > bx1) bx1 = qx + x0; if (qy + y0 < by0) by0 = qy + y0; if (qy + y0 > by1) by1 = qy + y0;
      if (qx > 0 && !lab[q - 1] && wm[(qy + y0) * W + qx + x0 - 1] >= th) { lab[q - 1] = id; stack.push(q - 1); }
      if (qx < ww - 1 && !lab[q + 1] && wm[(qy + y0) * W + qx + x0 + 1] >= th) { lab[q + 1] = id; stack.push(q + 1); }
      if (qy > 0 && !lab[q - ww] && wm[(qy + y0 - 1) * W + qx + x0] >= th) { lab[q - ww] = id; stack.push(q - ww); }
      if (qy < wh - 1 && !lab[q + ww] && wm[(qy + y0 + 1) * W + qx + x0] >= th) { lab[q + ww] = id; stack.push(q + ww); }
    }
    const bw = bx1 - bx0 + 1, bh = by1 - by0 + 1;
    out.push({ x: sx / sw, y: sy / sw, n, mean: bg + sw / n, bw, bh, fill: n / (bw * bh), aspect: bw / bh, bg, peak, x0: bx0, y0: by0, x1: bx1, y1: by1, edge: bx0 <= x0 || by0 <= y0 || bx1 >= x1 || by1 >= y1 });
  }
  return out;
}
// 直径（ピクセル、小数）。しきい値を超えた画素の面積から半径を出し、境目の1〜2ピクセルの輪だけは白さの割合で数える
// （輪の外は数えないので、隣のヘッドや影を拾わない）
export function blobDiameter(M, b) {
  const { wm, W, H } = M;
  const r0 = Math.sqrt(b.n / Math.PI), fg = Math.max(b.bg + 40, b.mean || b.peak * 0.92);
  let a = 0; const R = Math.ceil(r0 + 2);
  for (let y = Math.max(0, Math.floor(b.y) - R); y <= Math.min(H - 1, Math.ceil(b.y) + R); y++) for (let x = Math.max(0, Math.floor(b.x) - R); x <= Math.min(W - 1, Math.ceil(b.x) + R); x++) {
    const d = Math.hypot(x - b.x, y - b.y);
    if (d <= r0 - 1) { a++; continue; }
    if (d > r0 + 1.5) continue;
    const v = (wm[y * W + x] - b.bg) / (fg - b.bg); a += v <= 0 ? 0 : v >= 1 ? 1 : v;
  }
  return 2 * Math.sqrt(a / Math.PI);
}
const roundish = (b, loose) => b.fill > (loose ? 0.5 : 0.6) && b.fill < 0.97 && b.aspect > (loose ? 0.55 : 0.7) && b.aspect < (loose ? 1.8 : 1.43) && b.n >= 12;
// 1コマ全体からボールらしい塊を1つ選ぶ（near を渡すとその近くを優先）
export function autoBall(M, near) {
  const { W, H } = M;
  const x0 = near ? near[0] - W * 0.07 : 0, y0 = near ? near[1] - W * 0.07 : 0, x1 = near ? near[0] + W * 0.07 : W - 1, y1 = near ? near[1] + W * 0.07 : H - 1;
  const cands = findBlobs(M, x0, y0, x1, y1).filter(b => {
    const d = 2 * Math.sqrt(b.n / Math.PI); return roundish(b) && d > W * 0.01 && d < W * 0.1 && !b.edge;
  });
  if (!cands.length) return null;
  const cx = near ? near[0] : W / 2, cy = near ? near[1] : H / 2;
  // 丸さ（理想は fill≈0.785、aspect≈1）と、中央（タップ位置）への近さで選ぶ
  const score = b => Math.abs(b.fill - 0.785) * 3 + Math.abs(Math.log(b.aspect)) * 2 + Math.hypot(b.x - cx, b.y - cy) / W * (near ? 6 : 1.5) - Math.min(b.peak - b.bg, 160) / 400;
  cands.sort((a, b) => score(a) - score(b));
  const b = cands[0];
  return { x: b.x, y: b.y, d: blobDiameter(M, b) };
}
// 予測位置の近くで、大きさが d0 に近い白い塊を探す
export function trackBall(M, px, py, rad, d0) {
  const cands = findBlobs(M, px - rad, py - rad, px + rad, py + rad).filter(b => {
    const d = 2 * Math.sqrt(b.n / Math.PI); return roundish(b, true) && d > d0 * 0.6 && d < d0 * 1.45;
  });
  if (!cands.length) return null;
  cands.sort((a, b) => Math.hypot(a.x - px, a.y - py) - Math.hypot(b.x - px, b.y - py));
  return { x: cands[0].x, y: cands[0].y };
}

// ---------- ヘッド（テンプレート追跡） ----------
// mask で除く範囲（アドレス時のボール）を外した、平均0・大きさ1に正規化した模様
export function makeTemplate(M, cx, cy, size, exclude) {
  const { lum, W, H } = M; const r = size >> 1; const off = [], val = [];
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    const x = Math.round(cx) + dx, y = Math.round(cy) + dy;
    if (x < 0 || y < 0 || x >= W || y >= H) continue;
    if (exclude && Math.hypot(x - exclude[0], y - exclude[1]) < exclude[2]) continue;
    off.push([dx, dy]); val.push(lum[y * W + x]);
  }
  const n = val.length; if (n < 40) return null;
  const mean = val.reduce((s, v) => s + v, 0) / n; let ss = 0;
  for (let i = 0; i < n; i++) { val[i] -= mean; ss += val[i] * val[i]; }
  const norm = Math.sqrt(ss); if (norm < 4 * Math.sqrt(n)) return null; // 模様がない（芝だけなど、標準偏差が4未満）
  return { dx: Int16Array.from(off.map(o => o[0])), dy: Int16Array.from(off.map(o => o[1])), t: Float32Array.from(val.map(v => v / norm)), r };
}
function ncc(M, T, x, y) {
  const { lum, W, H } = M; const n = T.t.length;
  if (x - T.r < 0 || y - T.r < 0 || x + T.r >= W || y + T.r >= H) return -1;
  let s = 0, s2 = 0, st = 0;
  for (let i = 0; i < n; i++) { const a = lum[(y + T.dy[i]) * W + x + T.dx[i]]; s += a; s2 += a * a; st += a * T.t[i]; }
  const v = s2 - s * s / n; return v <= 1e-6 ? -1 : st / Math.sqrt(v);
}
// (px,py) を中心に ±rad の範囲で最も一致する位置（2ピクセルおきに粗く探してから細かく、最後に放物線で小数位置）
export function matchTemplate(M, T, px, py, rad) {
  px = Math.round(px); py = Math.round(py); rad = Math.max(2, Math.round(rad));
  let best = -2, bx = px, by = py;
  for (let y = py - rad; y <= py + rad; y += 2) for (let x = px - rad; x <= px + rad; x += 2) { const s = ncc(M, T, x, y); if (s > best) { best = s; bx = x; by = y; } }
  const cx = bx, cy = by;
  for (let y = cy - 2; y <= cy + 2; y++) for (let x = cx - 2; x <= cx + 2; x++) { const s = ncc(M, T, x, y); if (s > best) { best = s; bx = x; by = y; } }
  const sub = (a, b, c) => { const d = a - 2 * b + c; return d < 0 ? Math.max(-0.5, Math.min(0.5, (a - c) / (2 * d))) : 0; };
  const fx = sub(ncc(M, T, bx - 1, by), best, ncc(M, T, bx + 1, by)), fy = sub(ncc(M, T, bx, by - 1), best, ncc(M, T, bx, by + 1));
  return { x: bx + fx, y: by + fy, score: best };
}

// ---------- 解析（1コマずつ） ----------
// grab(t) は動画の時刻 t のコマを返す関数（ImageData か、実際に表示されたコマの時刻つきの { img, t }）。times は読む時刻の一覧
const unwrap = (g, t) => g && g.img ? { img: g.img, t: g.t ?? t } : { img: g, t };
export async function trackPutt({ grab, times, ballTap, headTap, onProgress, isCancelled }) {
  const g0 = unwrap(await grab(times[0]), times[0]); const M0 = maps(g0.img); const W = M0.W, H = M0.H;
  const ball = autoBall(M0, ballTap);
  if (!ball) throw new Error(ballTap ? 'タップした位置の近くにボールが見つかりませんでした。ボールの中心をタップし直してください。' : 'ボールを見つけられませんでした。最初のコマでボールをタップしてください。');
  if (!headTap) throw new Error('最初のコマでパターのヘッドをタップしてください。');
  const d0 = ball.d;
  const size = Math.max(25, Math.min(121, Math.round(d0 * 2.2) | 1)); // ヘッドの長さ（ボール約2.5個分）がほぼ入る大きさ
  const T = makeTemplate(M0, headTap[0], headTap[1], size, [ball.x, ball.y, d0 * 0.5 + 3]);
  if (!T) throw new Error('ヘッドの模様が読み取れませんでした。ヘッドの真ん中（ボールに重ならない所）をタップしてください。');
  const frames = []; let prevLum = null;
  let bState = 'rest', bLost = 0, hLost = 0;
  const bHist = [], hHist = []; // [t, x, y]
  const vel = (hist) => { if (hist.length < 2) return [0, 0]; const a = hist[hist.length - 2], b = hist[hist.length - 1]; const dt = b[0] - a[0]; return dt > 0 ? [(b[1] - a[1]) / dt, (b[2] - a[2]) / dt] : [0, 0]; };
  for (let k = 0; k < times.length; k++) {
    if (isCancelled && isCancelled()) throw new Error('cancel');
    let t = times[k], M = M0;
    if (k === 0) t = g0.t;
    else {
      const g = unwrap(await grab(t), t); t = g.t;
      // 同じコマ（時刻が同じか、画素が同じ）は飛ばす
      if (frames.length && Math.abs(t - frames[frames.length - 1].t) < 1e-4) continue;
      M = maps(g.img);
      if (sameFrame(M.lum, prevLum)) continue;
    }
    prevLum = M.lum;
    // ヘッド
    let h = null;
    {
      const last = hHist.length ? hHist[hHist.length - 1] : [t, headTap[0], headTap[1]];
      const v = vel(hHist); const dt = t - last[0];
      const px = last[1] + v[0] * dt, py = last[2] + v[1] * dt;
      const sp = Math.hypot(v[0], v[1]) * dt;
      let m = matchTemplate(M, T, px, py, Math.min(d0 * 3, Math.max(d0 * 0.6, sp * 1.5 + d0 * 0.4)));
      if (m.score < 0.5) { const m2 = matchTemplate(M, T, last[1], last[2], Math.min(d0 * 4 + sp, W * 0.2)); if (m2.score > m.score) m = m2; }
      if (m.score >= 0.45) { h = [m.x, m.y]; hHist.push([t, m.x, m.y]); hLost = 0; } else hLost++;
    }
    // ボール
    let b = null;
    if (bState === 'rest') {
      const f = trackBall(M, ball.x, ball.y, d0 * 3, d0);
      if (f) {
        b = [f.x, f.y];
        if (Math.hypot(f.x - ball.x, f.y - ball.y) > d0 * 0.3) bState = 'moving';
        bHist.push([t, f.x, f.y]);
      }
    } else if (bState === 'moving') {
      const last = bHist[bHist.length - 1]; const v = vel(bHist); const dt = t - last[0];
      const px = last[1] + v[0] * dt, py = last[2] + v[1] * dt;
      const f = trackBall(M, px, py, Math.max(d0 * 1.5, Math.hypot(v[0], v[1]) * dt * 0.6 + d0), d0);
      if (f) {
        b = [f.x, f.y]; bHist.push([t, f.x, f.y]); bLost = 0;
        if (f.x < d0 * 0.7 || f.y < d0 * 0.7 || f.x > W - d0 * 0.7 || f.y > H - d0 * 0.7) bState = 'gone';
      } else if (++bLost > 6) bState = 'gone';
    }
    frames.push({ t, b: b && [+b[0].toFixed(2), +b[1].toFixed(2)], h: h && [+h[0].toFixed(2), +h[1].toFixed(2)] });
    if (onProgress && k % 3 === 0) onProgress((k + 1) / times.length, `ボールとヘッドを追跡中… ${k + 1} / ${times.length} コマ`);
  }
  return { frames, w: W, h: H, ball0: [+ball.x.toFixed(2), +ball.y.toFixed(2)], d0: +d0.toFixed(3), headTap };
}

// ---------- 指標 ----------
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const DEG = 180 / Math.PI;
// 最小二乗の直線 y = a + b x
function linfit(xs, ys) {
  const n = xs.length; if (n < 2) return null;
  const mx = xs.reduce((s, v) => s + v, 0) / n, my = ys.reduce((s, v) => s + v, 0) / n;
  let sxx = 0, sxy = 0; for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
  if (sxx <= 0) return null; const b = sxy / sxx; return { a: my - b * mx, b };
}
// 目標方向の単位ベクトル（画像の座標、yは下向き）と、目標に向かって右の向き
export function targetAxes(rec) {
  const a = rec.targetAngle ?? defaultTargetAngle(rec);
  const u = [Math.cos(a), Math.sin(a)];
  return { u, r: [-u[1], u[0]], angle: a };
}
// 既定の目標線：画面の水平線で、ボールが転がった側を向く
export function defaultTargetAngle(rec) {
  const m = ballPath(rec);
  return m && m.dir && m.dir[0] < 0 ? Math.PI : 0;
}
// 静止中のボールの位置と、打ち出し後の進み方
export function ballPath(rec) {
  const { frames, d0 } = rec; const k = rec.slow || 1; const mm = BALL_MM / d0;
  const rest = []; let launch = -1;
  for (let i = 0; i < frames.length; i++) {
    const b = frames[i].b; if (!b) continue;
    const ref = rest.length ? avg(rest) : rec.ball0;
    if (Math.hypot(b[0] - ref[0], b[1] - ref[1]) > d0 * 0.3) { launch = i; break; }
    rest.push(b);
  }
  const p0 = rest.length ? avg(rest) : rec.ball0;
  if (launch < 0) return { p0, launch: -1 };
  const pts = [];
  for (let i = launch; i < frames.length; i++) { const b = frames[i].b; if (b) pts.push({ i, t: (frames[i].t - rec.start) / k, p: b, s: Math.hypot(b[0] - p0[0], b[1] - p0[1]) }); }
  // 打ち出し直後（ヘッドから離れたあと〜30cm）で方向と速さを測る
  const lim = 300 / mm;
  const use = pts.filter(q => q.s >= d0 * 0.5 && q.s <= lim);
  const fitPts = use.length >= 3 ? use : pts.slice(0, Math.max(3, use.length));
  if (fitPts.length < 2) return { p0, launch, pts };
  // 静止位置を通る直線の向き（主成分）
  let sxx = 0, sxy = 0, syy = 0;
  for (const q of fitPts) { const dx = q.p[0] - p0[0], dy = q.p[1] - p0[1]; sxx += dx * dx; sxy += dx * dy; syy += dy * dy; }
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy); let dir = [Math.cos(th), Math.sin(th)];
  const far = fitPts[fitPts.length - 1]; if (dot(dir, [far.p[0] - p0[0], far.p[1] - p0[1]]) < 0) dir = [-dir[0], -dir[1]];
  // 進んだ距離（mm）と時刻の直線から、打った時刻（距離0の時刻）を求める
  const ts = fitPts.map(q => q.t), ss = fitPts.map(q => dot(dir, [q.p[0] - p0[0], q.p[1] - p0[1]]) * mm);
  const f = linfit(ts, ss);
  const tImp = f && f.b > 0 ? -f.a / f.b : fitPts[0].t;
  // 速さは転がりながら少しずつ落ちるので、点が多いときは二次式で打った瞬間の速さを出す（減速していない形なら直線のまま）
  let v = f && f.b > 0 ? f.b : null;
  if (v && fitPts.length >= 6) { const q = quadfit(ts, ss, tImp); if (q && q.c < 0) { const v0 = q.slope(tImp); if (v0 > v && v0 < v * 1.3) v = v0; } }
  const speed = v ? v / 1000 : null; // m/s
  return { p0, launch, pts, dir, speed, tImp, nFit: fitPts.length };
}
// 最小二乗の二次式 y = a + b x + c x²（x は x0 からの差で計算）。値と傾きを x で返す
function quadfit(xs, ys, x0) {
  const n = xs.length; if (n < 4) return null;
  let S = [0, 0, 0, 0, 0], T = [0, 0, 0];
  for (let i = 0; i < n; i++) { const x = xs[i] - x0, y = ys[i]; let p = 1; for (let k = 0; k < 5; k++) { S[k] += p; if (k < 3) T[k] += y * p; p *= x; } }
  const m = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]];
  const det = a => a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  const D = det(m); if (Math.abs(D) < 1e-12) return null;
  const col = k => m.map((r, i) => r.map((v, j) => j === k ? T[i] : v));
  const a = det(col(0)) / D, b = det(col(1)) / D, c = det(col(2)) / D;
  return { at: x => a + b * (x - x0) + c * (x - x0) ** 2, slope: x => b + 2 * c * (x - x0), c };
}
function avg(list) { const s = list.reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]); return [s[0] / list.length, s[1] / list.length]; }

// ヘッドの動き（目標線方向の位置で、始動・トップ・インパクト・フォローの終わりを決める）
export function headPath(rec, tImp) {
  const { frames, d0 } = rec; const k = rec.slow || 1; const mm = BALL_MM / d0;
  const { u, r } = targetAxes(rec);
  const hs = frames.map((f, i) => f.h ? { i, t: (f.t - rec.start) / k, p: f.h } : null).filter(Boolean);
  if (hs.length < 6) return null;
  const h0 = avg(hs.slice(0, 3).map(q => q.p));
  for (const q of hs) { const d = [q.p[0] - h0[0], q.p[1] - h0[1]]; q.x = dot(d, u) * mm; q.y = dot(d, r) * mm; }
  // 始動：3mm以上後ろへ動き、そのまま下がり続けたところから、動き出す直前（1mm以内）まで戻る
  let st = -1;
  for (let j = 1; j < hs.length - 2; j++) if (hs[j].x < -3 && hs[j + 1].x < hs[j].x + 0.5 && hs[j + 2].x < hs[j].x + 1) { st = j; break; }
  if (st < 0) return { hs, h0 };
  while (st > 0 && hs[st].x < -1) st--;
  // インパクト：ボールが動き出した時刻（なければ、トップのあと元の位置を通り過ぎたところ）
  let top = st;
  const before = tImp != null ? hs.filter(q => q.t <= tImp) : hs;
  for (const q of before) if (q.t >= hs[st].t && q.x < hs[top].x) top = hs.indexOf(q);
  let ti = tImp;
  if (ti == null) { const c = hs.findIndex((q, j) => j > top && q.x >= 0); if (c > 0) { const a = hs[c - 1], b = hs[c]; ti = a.t + (b.t - a.t) * (0 - a.x) / ((b.x - a.x) || 1); } }
  if (ti == null || !(ti > hs[top].t)) return { hs, h0, start: st, top };
  // フォローの終わり：インパクト後に最も前へ出たところ（そこから5mm以上戻るか、最後まで）
  let fin = -1;
  for (let j = 0; j < hs.length; j++) {
    if (hs[j].t <= ti) continue;
    if (fin < 0 || hs[j].x > hs[fin].x) fin = j;
    else if (hs[fin].x - hs[j].x > 5) break;
  }
  // インパクト直前のヘッドの速さ：直前0.08秒の動きを二次式に当てはめて、インパクトの瞬間の速さを出す
  // 向き（軌道）：トップからインパクトまでの後半（最大0.15秒）の進み方の直線の向き。短い区間だと1ピクセルのぶれで大きく変わるため
  const win = (a, b) => hs.filter(q => q.t >= a && q.t <= b + 1e-6);
  let club = null, path = null;
  const pre = win(Math.max(hs[top].t, ti - 0.08), ti);
  if (pre.length >= 2) {
    const fx = linfit(pre.map(q => q.t), pre.map(q => q.x));
    let vx = fx ? fx.b : 0;
    const qx = quadfit(pre.map(q => q.t), pre.map(q => q.x), ti);
    if (qx && qx.slope(ti) > 0 && qx.slope(ti) < vx * 1.5) vx = qx.slope(ti);
    const pw = win(Math.max(hs[top].t + (ti - hs[top].t) * 0.4, ti - 0.15), ti);
    const fy = linfit(pw.map(q => q.x), pw.map(q => q.y)); // 進んだ分あたりの横ずれ
    if (vx > 0) { const k = fy ? fy.b : 0; club = vx * Math.hypot(1, k) / 1000; path = Math.atan(k) * DEG; }
  }
  const xAt = t => { let j = hs.findIndex(q => q.t >= t); if (j <= 0) return hs[Math.max(j, 0)].x; const a = hs[j - 1], b = hs[j]; return a.x + (b.x - a.x) * (t - a.t) / ((b.t - a.t) || 1); };
  return {
    hs, h0, start: st, top, fin, tImp: ti, club, path,
    back: hs[top].t - hs[st].t, down: ti - hs[top].t,
    backLen: -hs[top].x, follow: fin >= 0 ? hs[fin].x - xAt(ti) : null, // フォローはインパクト位置から
  };
}

// 画面表示用にまとめて計算する。opt: { stimpFt, targetM, actualM }
export function puttMetrics(rec, opt = {}) {
  const { u, r } = targetAxes(rec);
  const bp = ballPath(rec);
  const out = { bp, u, r };
  if (bp.dir) out.launch = Math.atan2(dot(bp.dir, r), dot(bp.dir, u)) * DEG; // ＋は目標に向かって右
  out.ballSpeed = bp.speed ?? null;
  const hp = headPath(rec, bp.tImp ?? null); out.hp = hp;
  if (hp && hp.club) { out.club = hp.club; out.path = hp.path; }
  if (out.ballSpeed && out.club) out.smash = out.ballSpeed / out.club;
  if (hp && hp.back > 0 && hp.down > 0) out.tempo = { back: hp.back, down: hp.down, ratio: hp.back / hp.down };
  // フェース角：線を引いていればその向き、なければ打ち出し方向と軌道から推定（打ち出しの約83%はフェースの向きで決まる）
  if (rec.face && rec.face.length === 2) {
    const f = [rec.face[1][0] - rec.face[0][0], rec.face[1][1] - rec.face[0][1]];
    if (Math.hypot(...f) > 2) { let n = [-f[1], f[0]]; if (dot(n, u) < 0) n = [-n[0], -n[1]]; out.face = Math.atan2(dot(n, r), dot(n, u)) * DEG; out.faceSrc = 'line'; }
  }
  if (out.face == null && out.launch != null) { out.face = out.path != null ? (out.launch - 0.17 * out.path) / 0.83 : out.launch; out.faceSrc = 'est'; }
  const stimp = (opt.stimpFt || 9) * FT;
  if (out.ballSpeed) out.theory = stimp * (out.ballSpeed / STIMP_V) ** 2;
  const T = opt.targetM, D = opt.actualM || out.theory;
  if (T && D && out.launch != null) {
    const th = out.launch / DEG;
    out.stop = { D, src: opt.actualM ? 'actual' : 'theory', long: D * Math.cos(th) - T, side: D * Math.sin(th), err: Math.hypot(D * Math.cos(th) - T, D * Math.sin(th)) };
    out.sideAtTarget = T * Math.tan(th);
  }
  return out;
}
// 実際に転がった距離から、そのグリーンの速さ（フィート）を逆算する
export function stimpFromActual(ballSpeed, actualM) {
  if (!ballSpeed || !actualM) return null;
  return actualM / (ballSpeed / STIMP_V) ** 2 / FT;
}

// ---------- ストロボ合成 ----------
// bgs：背景用のコマ（中央値で動くものを消す）、shots：重ねるコマ、roi：重ねる範囲 [x0,y0,x1,y1]
export function strobe(bgs, shots, roi) {
  const W = bgs[0].width, H = bgs[0].height; const n = bgs.length;
  const out = new ImageData(W, H); const o = out.data; const col = new Uint8Array(n);
  for (let i = 0; i < W * H * 4; i += 4) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < n; k++) col[k] = bgs[k].data[i + c];
      col.sort(); o[i + c] = col[n >> 1];
    }
    o[i + 3] = 255;
  }
  const bg = new Uint8ClampedArray(o);
  const [x0, y0, x1, y1] = roi.map(Math.round);
  for (const s of shots) {
    const d = s.data;
    for (let y = Math.max(0, y0); y <= Math.min(H - 1, y1); y++) for (let x = Math.max(0, x0); x <= Math.min(W - 1, x1); x++) {
      const i = (y * W + x) * 4;
      const diff = Math.abs(d[i] - bg[i]) + Math.abs(d[i + 1] - bg[i + 1]) + Math.abs(d[i + 2] - bg[i + 2]);
      const a = Math.max(0, Math.min(1, (diff - 40) / 40));
      if (a > 0) for (let c = 0; c < 3; c++) o[i + c] = o[i + c] * (1 - a) + d[i + c] * a;
    }
  }
  return out;
}
