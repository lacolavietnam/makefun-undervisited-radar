// Undervisited Radar: rank the eligible games (visits < 25,000) of one snapshot
// most likely to break out (reach 100,000 total visits within 30 days).
//
// Method: two models fitted offline on the 12 public practice snapshots ship as
// constants below — a ridge regression on log future 30-day visits (its Gaussian
// tail past the breakout threshold gives one probability) and a logistic
// regression on the breakout label (a second probability). Their average is
// recalibrated per snapshot so the expected breakout count matches a linear map
// from the platform-wide drift of established games (the week-kind signal:
// viral weeks drift up, no-breakout weeks drift down). The list length (0..10)
// is chosen to maximize the average pass probability over the hidden bars
// 0.2 / 0.4 / 0.6 under a Poisson-binomial model of the breakout count; an
// empty list wins exactly when a no-breakout week is likely enough.
// Deterministic: no randomness, ties broken by game id.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// ---- fitted constants (feature order: see featureNames in the build notes) ----
const RIDGE_MU = [-1.9491886102170646, -1.4025527481757094, -0.3533216096679355, -2.4843826546199135, -1.3958432154903289, 0.12352616154429856, 0.17914760628792847, 0.4092143978787521, 4.768293759113773, 8.06029058782559, 0.052467210006016916, 13.898709677419369, 0.20590270507484632, 3.6516849955654798, 3.307286468734248, 0.3130202590612222, 80.15349859248195, -1.4216776888657894, 0.06508871391407502, 0.16673653907777258, -0.3662793724367619, 0.055621444743630406, 0.01494492899524822, 4.722664219546597];
const RIDGE_SD = [1.6755806379738114, 2.3750330975941667, 3.9115164673599843, 1.2223199473528847, 2.3819401844150585, 0.20431918463770768, 0.4147385936011858, 0.2999616350780361, 1.5501638829586974, 1.3149902108839395, 0.02984697592663667, 7.748135708201991, 0.18319944235857952, 1.480906496544965, 1.625396305796175, 0.5342555160359556, 272.51911787038586, 2.4379541300932686, 0.13162606327440465, 0.3324857023760053, 0.7611311851018241, 0.32246392446307254, 0.08596166689102136, 1.532151891355324];
const RIDGE_W = [7.975167928532757, 0.6022843591992262, -0.06972031331390457, -0.921683106964408, 1.1308402335740035, 0.7444738673943413, -0.20216551935791183, -0.06235948720018513, 0.014741454907780522, -0.35034723002245105, -1.2183018197226592, 0.07809880555371716, 0.040616625180257666, -0.5040347754194973, -0.08943748112938815, 0.0920355008085122, -0.02033563934711729, -0.06684860070067908, -0.17651744365296404, 0.040565978064089035, 0.11108227024956349, 0.03621599331295837, 0.0478918939029187, 0.22779016723384377, 1.3828098574934429];
const RIDGE_SIGMA = 0.6948332867270585;
const LOGREG_MU = [-1.9491886102170646, -1.4025527481757094, -0.3533216096679355, -2.4843826546199135, -1.3958432154903289, 0.12352616154429856, 0.17914760628792847, 0.4092143978787521, 4.768293759113773, 8.06029058782559, 0.052467210006016916, 13.898709677419369, 0.20590270507484632, 3.6516849955654798, 3.307286468734248, 0.3130202590612222, 80.15349859248195, -1.4216776888657894, 0.06508871391407502, 0.16673653907777258, -0.3662793724367619, 0.055621444743630406, 0.01494492899524822, 4.722664219546597];
const LOGREG_SD = [1.6755806379738114, 2.3750330975941667, 3.9115164673599843, 1.2223199473528847, 2.3819401844150585, 0.20431918463770768, 0.4147385936011858, 0.2999616350780361, 1.5501638829586974, 1.3149902108839395, 0.02984697592663667, 7.748135708201991, 0.18319944235857952, 1.480906496544965, 1.625396305796175, 0.5342555160359556, 272.51911787038586, 2.4379541300932686, 0.13162606327440465, 0.3324857023760053, 0.7611311851018241, 0.32246392446307254, 0.08596166689102136, 1.532151891355324];
const LOGREG_W = [-4.179592057182276, 0.046212796028502444, -0.04117723670907358, -0.1251663698918506, 0.1706771286281949, 0.27052871150213414, -0.1869830921880875, -0.02289953027028306, 0.38513819646137915, 0.1563303239600549, -0.18237635616734985, 0.3102246847324674, 0.16927897648032417, -0.09191216827000599, -0.25005784702227046, -0.11144906472330784, -0.1127581986604625, -0.0925259884941532, 0.03322400482723962, 0.012443436242654562, -0.022519417128527904, 0.0662021620542463, 0.08902364506753252, 0.5331614998623009, 0.5180270236361811];
const LAM_A = 5.953296251862146;
const LAM_B = 307.7376814791227;

const W_GAIN: number[] = [];
const IDEAL: number[] = [];
for (let i = 0; i < 10; i++) {
  W_GAIN.push(1 / Math.log2(i + 2));
  IDEAL.push((IDEAL[i - 1] ?? 0) + W_GAIN[i]);
}
const BARS = [0.2, 0.4, 0.6];
const MAXT = 45;

function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function median(values: number[]): number {
  const a = [...values].sort((x, y) => x - y);
  const mid = Math.floor(a.length / 2);
  return a.length % 2 === 1 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

interface LogLin { slope: number; level: number; r2: number }

function logLin(d: number[]): LogLin {
  const n = d.length;
  const mx = (n - 1) / 2;
  let my = 0;
  const ys: number[] = new Array(n);
  for (let i = 0; i < n; i++) { ys[i] = Math.log(d[i] + 1); my += ys[i]; }
  my /= n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { const dx = i - mx; sxx += dx * dx; sxy += dx * (ys[i] - my); }
  const slope = sxx > 0 ? sxy / sxx : 0;
  const level = Math.exp(my + slope * (n - 1 - mx)) - 1;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    const pred = my + slope * (i - mx);
    ssRes += (ys[i] - pred) * (ys[i] - pred);
    ssTot += (ys[i] - my) * (ys[i] - my);
  }
  const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;
  return { slope, level, r2 };
}

function gameFeatures(g: Game, driftEst: number): number[] {
  const d = g.daily_visits.length > 0 ? g.daily_visits : [0];
  const n = d.length;
  const visits = g.visits;
  const fav = g.favorites / Math.max(1, visits);
  const sess = g.avg_session_min;
  const age = g.days_since_release;
  let tot = 0, mxDay = 0;
  for (const v of d) { tot += v; if (v > mxDay) mxDay = v; }
  let last3 = 0;
  for (let i = Math.max(0, n - 3); i < n; i++) last3 += d[i];
  last3 /= 3;
  let first7 = 0;
  const n7 = Math.min(7, n);
  for (let i = 0; i < n7; i++) first7 += d[i];
  first7 /= n7;
  const fit = logLin(d);
  const slope = fit.slope;
  const slope7 = logLin(d.slice(n - Math.min(7, n))).slope;
  let firstNz = -1, daysLive = 0;
  for (let i = 0; i < n; i++) if (d[i] > 0) { if (firstNz < 0) firstNz = i; daysLive++; }
  let levelEw = 0;
  if (firstNz >= 0) {
    const suf = d.slice(firstNz);
    let wsum = 0, vsum = 0;
    for (let i = 0; i < suf.length; i++) {
      const w = Math.pow(0.7, suf.length - 1 - i);
      wsum += w; vsum += w * suf[i];
    }
    levelEw = vsum / wsum;
  }
  const level = Math.max(levelEw, 0.35 * last3);
  let slopeSuf = 0, levelSuf = 0;
  if (daysLive >= 3) {
    const f = logLin(d.slice(firstNz));
    slopeSuf = f.slope; levelSuf = f.level;
  } else if (daysLive > 0) {
    levelSuf = d[n - 1];
  }
  const spike = tot > 0 ? mxDay / tot : 0;
  const need = (100000 - visits) / 30;
  const s = Math.max(-0.1, Math.min(0.6, slope));
  const proj = (H: number, smult: number): number => {
    let total = 0;
    for (let t = 1; t <= 30; t++) total += level * Math.exp(s * smult * Math.min(t, H));
    return visits + total;
  };
  const logProj5 = Math.log(Math.max(proj(5, 1), 1) / 100000);
  const logProj10 = Math.log(Math.max(proj(10, 1), 1) / 100000);
  const logProj20 = Math.log(Math.max(proj(20, 1), 1) / 100000);
  const logProjFlat = Math.log(Math.max(visits + 30 * level, 1) / 100000);
  const logProj10Adj = Math.log(Math.max(proj(10, 1 + 8 * driftEst), 1) / 100000);
  const hGame = Math.min(25, Math.max(3, 4 + 55 * fav + 0.22 * sess));
  const projH = Math.log(Math.max(proj(hGame, 1), 1) / 100000);
  return [
    logProj5, logProj10, logProj20, logProjFlat, logProj10Adj,
    slope, slope7, fit.r2, Math.log(level + 1), Math.log(visits + 1),
    fav, sess, spike, Math.log(age + 1), Math.log(need / Math.max(level, 1)),
    slope * Math.sqrt(Math.max(daysLive, 1)), last3 / Math.max(first7, 1),
    projH, slope * fav * 10, slope * sess / 10, logProj10 * fav * 5,
    slope7 - slope, slopeSuf, Math.log(levelSuf + 1),
  ];
}

function solveSnapshot(games: Game[]): string[] {
  // Platform drift: median log-linear slope of the established games' daily
  // visits (the week-kind signal described in the rules).
  const estSlopes: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) estSlopes.push(logLin(g.daily_visits.length > 0 ? g.daily_visits : [0]).slope);
  }
  const driftEst = estSlopes.length > 0 ? median(estSlopes) : 0;

  const elig: { id: string; visits: number; p: number }[] = [];
  const logits: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const f = gameFeatures(g, driftEst);
    let muHat = RIDGE_W[0];
    let logit = LOGREG_W[0];
    for (let i = 0; i < 24; i++) {
      muHat += RIDGE_W[i + 1] * ((f[i] - RIDGE_MU[i]) / RIDGE_SD[i]);
      logit += LOGREG_W[i + 1] * ((f[i] - LOGREG_MU[i]) / LOGREG_SD[i]);
    }
    const thr = Math.log(Math.max(100000 - g.visits, 1));
    const pRidge = 0.5 * (1 + erf(((muHat - thr) / RIDGE_SIGMA) / Math.SQRT2));
    const pLog = sigmoid(logit);
    const p = Math.max(1e-6, Math.min(1 - 1e-6, 0.5 * pRidge + 0.5 * pLog));
    logits.push(Math.log(p / (1 - p)));
    elig.push({ id: String(g.id), visits: g.visits, p: 0 });
  }
  if (elig.length === 0) return [];

  // recalibrate: shift all logits by delta so the expected breakout count is lambda
  const lam = Math.max(LAM_A + LAM_B * driftEst, 0.02);
  let lo = -12, hi = 12;
  for (let it = 0; it < 60; it++) {
    const mid = (lo + hi) / 2;
    let sum = 0;
    for (const lg of logits) sum += sigmoid(lg + mid);
    if (sum < lam) lo = mid; else hi = mid;
  }
  const delta = (lo + hi) / 2;
  for (let i = 0; i < elig.length; i++) elig[i].p = sigmoid(logits[i] + delta);

  elig.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const p = elig.map((e) => e.p);
  const N = p.length;

  // suffix Poisson-binomial distributions of the breakout count
  const suf: number[][] = new Array(N + 1);
  suf[N] = new Array(MAXT + 1).fill(0); suf[N][0] = 1;
  for (let j = N - 1; j >= 0; j--) {
    const prev = suf[j + 1];
    const cur = new Array(MAXT + 1).fill(0);
    for (let t = 0; t <= MAXT; t++) {
      cur[t] = prev[t] * (1 - p[j]) + (t > 0 ? prev[t - 1] * p[j] : 0);
    }
    suf[j] = cur;
  }

  const passProb = (k: number): number => {
    if (k === 0) return suf[0][0];
    // enumerate subsets of the top-k picks: (probability, gain, hits)
    let subs: [number, number, number][] = [[1, 0, 0]];
    for (let i = 0; i < k; i++) {
      const next: [number, number, number][] = [];
      for (const [pr, gain, c] of subs) {
        next.push([pr * (1 - p[i]), gain, c]);
        next.push([pr * p[i], gain + W_GAIN[i], c + 1]);
      }
      subs = next;
    }
    const rest = suf[k];
    let total = 0;
    for (const bar of BARS) {
      let acc = 0;
      for (const [pr, gain, c] of subs) {
        if (pr <= 0) continue;
        for (let r = 0; r <= MAXT; r++) {
          if (rest[r] <= 0) continue;
          const nn = Math.max(k, Math.min(c + r, 10));
          if (gain / IDEAL[nn - 1] >= bar - 1e-12) acc += pr * rest[r];
        }
      }
      total += acc;
    }
    return total / BARS.length;
  };

  let bestK = 0, bestU = passProb(0);
  for (let k = 1; k <= Math.min(10, N); k++) {
    const u = passProb(k);
    if (u > bestU) { bestU = u; bestK = k; }
  }
  return elig.slice(0, bestK).map((e) => e.id);
}

function main(): void {
  const inDir = '/input';
  const outDir = '/output';
  let files: string[];
  try {
    files = readdirSync(inDir).filter((f) => f.endsWith('.in'));
  } catch {
    return;
  }
  mkdirSync(outDir, { recursive: true });
  for (const file of files) {
    const id = file.slice(0, -3);
    const snap = JSON.parse(readFileSync(join(inDir, file), 'utf8'));
    const games: Game[] = (snap.games as Record<string, unknown>[]).map((g) => ({
      id: String(g.id),
      visits: Number(g.visits),
      favorites: Number(g.favorites ?? 0),
      avg_session_min: Number(g.avg_session_min ?? 0),
      days_since_release: Number(g.days_since_release ?? 0),
      daily_visits: (g.daily_visits as number[]).map(Number),
    }));
    const ranked = solveSnapshot(games);
    writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + '\n');
  }
}

main();
