// Nonogram solver, entry 3: exact line solving + marginal-guided probing +
// marginal-guided DFS + local search (line-repair moves + single-cell polish).
//
// Every line is solved exactly by a forward/backward DP. A counting version
// of the same DP gives per-cell fill marginals; rows and columns combine
// into one belief per cell. Probing tries the most certain cells first (a
// proven fix, never a guess). Search branches on the most certain cell,
// likeliest value first, with chronological backtracking. For the big loose
// puzzles, where propagation barely moves, a local search takes over: its
// moves repair one whole violated line at a time (nearest valid placement),
// with single-cell min-conflicts moves to polish low costs.
//
// Deterministic: all budgets are counts of work (line solves / moves),
// never wall time; randomness comes only from a fixed-seed LCG. No clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const STUCK = 0;
const SOLVED = 1;
const CONTRADICTION = 2;

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
function dbg(msg: string): void {
  if (DEBUG) process.stderr.write(msg + '\n');
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Pooled scratch buffers for the line DPs (max side 70, max blocks 70).
// Every call fills only its used region with zeros first: a reused buffer
// is never trusted to still hold zeros.
// ---------------------------------------------------------------------------
const MAXL = 70;
const MAXK = 70;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwdB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwdB = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canEmpty = new Uint8Array(MAXL);
const _fillMark = new Int32Array(MAXL + 1);
const _fwdF = new Float64Array((MAXK + 1) * (MAXL + 1));
const _bwdF = new Float64Array((MAXK + 1) * (MAXL + 2));
const _flipF = new Float64Array((MAXK + 1) * (MAXL + 1));
const _flipEmptyPref = new Int32Array(MAXL + 1);
const _flipFilledPref = new Int32Array(MAXL + 1);
const _flipChoice = new Uint8Array((MAXK + 1) * (MAXL + 1));

// ---------------------------------------------------------------------------
// Exact line solving: forward/backward boolean DP over block placements.
// `line` holds UNKNOWN/FILLED/EMPTY; `out` receives the cells every valid
// placement agrees on (UNKNOWN where placements disagree).
// ---------------------------------------------------------------------------
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  const fwd = _fwdB;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = _bwdB;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = _canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = _fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Counting DP for one line: fills pFill[c] with P(cell c filled) over all
// placements consistent with the line (1/0 for known cells). Returns false
// when no placement fits. Counts fit in float64: at most 2^70 placements.
// ---------------------------------------------------------------------------
function lineMarginals(line: Int8Array, clue: number[], pFill: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  const fwd = _fwdF;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W1 + s - 1];
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total <= 0) return false;

  const W2 = L + 2;
  const bwd = _bwdF;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      pFill[c] = 1;
      continue;
    }
    if (line[c] === EMPTY) {
      pFill[c] = 0;
      continue;
    }
    let pEmpty = 0;
    for (let j = 0; j <= k; j++) pEmpty += fwd[j * W1 + c] * bwd[j * W2 + c + 1];
    pFill[c] = 1 - pEmpty / total;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Minimum flips for one complete line (no unknowns) to satisfy its clue.
// O(k*L) with prefix sums.
// ---------------------------------------------------------------------------
function lineMinFlips(line: Int8Array, clue: number[]): number {
  const L = line.length;
  const k = clue.length;
  const INF = 1e9;
  const W = L + 1;
  const f = _flipF;
  f.fill(INF, 0, (k + 1) * W);
  const emptyPref = _flipEmptyPref;
  const filledPref = _flipFilledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) f[i] = filledPref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = f[j * W + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const blockCost = emptyPref[i] - emptyPref[s];
        if (j === 1) {
          const cand = f[s] + blockCost;
          if (cand < best) best = cand;
        } else if (s >= 1) {
          const sep = line[s - 1] === FILLED ? 1 : 0;
          const cand = f[(j - 1) * W + s - 1] + sep + blockCost;
          if (cand < best) best = cand;
        }
      }
      f[j * W + i] = best;
    }
  }
  return f[k * W + L];
}

// Valid placement minimizing the sum of per-cell costs (costFill[x] when the
// cell is FILLED, costEmpty[x] when EMPTY). Returns the minimum total cost.
// Same DP shape as lineMinFlips, with arbitrary per-cell costs.
function weightedPlacement(
  L: number,
  clue: number[],
  costFill: Float64Array,
  costEmpty: Float64Array,
  out: Int8Array,
  rand: (() => number) | null = null,
): number {
  const k = clue.length;
  const INF = 1e18;
  const W = L + 1;
  const f = _flipF;
  const choice = _flipChoice;
  f.fill(INF, 0, (k + 1) * W);
  choice.fill(0, 0, (k + 1) * W);
  // Prefix sums of the per-cell costs.
  const fillPref = _flipFilledPref;
  const emptyPref = _flipEmptyPref;
  fillPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < L; i++) {
    fillPref[i + 1] = fillPref[i] + costFill[i]!;
    emptyPref[i + 1] = emptyPref[i] + costEmpty[i]!;
  }
  for (let i = 0; i <= L; i++) f[i] = emptyPref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = f[j * W + i - 1] + costEmpty[i - 1]!;
      let ch = 0;
      const s = i - len;
      if (s >= 0) {
        const blockCost = fillPref[i] - fillPref[s];
        if (j === 1) {
          const cand = f[s] + blockCost;
          if (cand < best || (cand === best && rand !== null && rand() < 0.5)) {
            best = cand;
            ch = 1;
          }
        } else if (s >= 1) {
          const cand = f[(j - 1) * W + s - 1] + costEmpty[s - 1]! + blockCost;
          if (cand < best || (cand === best && rand !== null && rand() < 0.5)) {
            best = cand;
            ch = 1;
          }
        }
      }
      f[j * W + i] = best;
      choice[j * W + i] = ch;
    }
  }
  for (let i = 0; i < L; i++) out[i] = EMPTY;
  let j = k;
  let i = L;
  while (j > 0 && i > 0) {
    if (choice[j * W + i] === 1) {
      const len = clue[j - 1]!;
      const s = i - len;
      for (let c = s; c < i; c++) out[c] = FILLED;
      i = j === 1 ? s : s - 1;
      j--;
    } else {
      i--;
    }
  }
  return f[k * W + L];
}

// Nearest valid placement of a line (min Hamming distance to `line`),
// written into `out`. `line` must be complete (FILLED/EMPTY only).
// `rand` (optional) breaks DP ties randomly for placement diversity.
function nearestValidLine(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  rand: (() => number) | null = null,
): void {
  const L = line.length;
  const k = clue.length;
  const INF = 1e9;
  const W = L + 1;
  const f = _flipF;
  const choice = _flipChoice;
  f.fill(INF, 0, (k + 1) * W);
  choice.fill(0, 0, (k + 1) * W);
  const emptyPref = _flipEmptyPref;
  const filledPref = _flipFilledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) f[i] = filledPref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = f[j * W + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      let ch = 0;
      const s = i - len;
      if (s >= 0) {
        const blockCost = emptyPref[i] - emptyPref[s];
        if (j === 1) {
          const cand = f[s] + blockCost;
          if (cand < best || (cand === best && rand !== null && rand() < 0.5)) {
            best = cand;
            ch = 1;
          }
        } else if (s >= 1) {
          const sep = line[s - 1] === FILLED ? 1 : 0;
          const cand = f[(j - 1) * W + s - 1] + sep + blockCost;
          if (cand < best || (cand === best && rand !== null && rand() < 0.5)) {
            best = cand;
            ch = 1;
          }
        }
      }
      f[j * W + i] = best;
      choice[j * W + i] = ch;
    }
  }
  for (let i = 0; i < L; i++) out[i] = EMPTY;
  let j = k;
  let i = L;
  while (j > 0 && i > 0) {
    if (choice[j * W + i] === 1) {
      const len = clue[j - 1]!;
      const s = i - len;
      for (let c = s; c < i; c++) out[c] = FILLED;
      i = j === 1 ? s : s - 1;
      j--;
    } else {
      i--;
    }
  }
}

// ---------------------------------------------------------------------------
// Work counter: budgets count line solves (or moves), never wall time.
// ---------------------------------------------------------------------------
interface Work {
  n: number;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const line = new Int8Array(Math.max(p.width, p.height));
  const out = new Int8Array(Math.max(p.width, p.height));
  for (let y = 0; y < p.height; y++) {
    for (let x = 0; x < p.width; x++) line[x] = grid[y * p.width + x];
    if (!solveLine(line.subarray(0, p.width), p.rows[y]!, out)) return false;
    for (let x = 0; x < p.width; x++) if (out[x] === UNKNOWN) return false;
  }
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) line[y] = grid[y * p.width + x];
    if (!solveLine(line.subarray(0, p.height), p.cols[x]!, out)) return false;
    for (let y = 0; y < p.height; y++) if (out[y] === UNKNOWN) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Line solving to a fixed point, with dirty-line tracking.
// Returns STUCK / SOLVED / CONTRADICTION. `budget` caps work.n.
// ---------------------------------------------------------------------------
function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  work: Work,
  dirtyR: Uint8Array | null = null,
  dirtyC: Uint8Array | null = null,
): number {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyR ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyC ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return STUCK;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return CONTRADICTION;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return STUCK;
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return CONTRADICTION;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
  return verifyGrid(p, grid) ? SOLVED : CONTRADICTION;
}

// ---------------------------------------------------------------------------
// Beliefs: per-cell P(filled) combining row and column counting marginals.
// Returns false when some line is unsatisfiable.
// ---------------------------------------------------------------------------
function computeBeliefs(p: Puzzle, grid: Int8Array, belief: Float64Array): boolean {
  const W = p.width;
  const H = p.height;
  const rowP = new Float64Array(W);
  const colP = new Float64Array(H);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!lineMarginals(line.subarray(0, W), p.rows[y]!, rowP)) return false;
    for (let x = 0; x < W; x++) belief[y * W + x] = rowP[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!lineMarginals(line.subarray(0, H), p.cols[x]!, colP)) return false;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) {
        belief[i] = grid[i] === FILLED ? 1 : 0;
        continue;
      }
      const r = Math.min(0.999999, Math.max(0.000001, belief[i]));
      const c = Math.min(0.999999, Math.max(0.000001, colP[y]));
      belief[i] = (r * c) / (r * c + (1 - r) * (1 - c));
    }
  }
  return true;
}

// Trial: set one cell, line-solve to a fixed point on a copy.
function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
  work: Work,
): { grid: Int8Array; status: number } {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const status = lineSolve(p, g, budget, work, dr, dc);
  return { grid: g, status };
}

// ---------------------------------------------------------------------------
// Marginal-guided probing: line-solve, then try the most certain unknown
// cells both ways. A value that contradicts is ruled out (proven fix); cells
// both trials agree on are fixed too. Repeats until a full pass moves
// nothing or the work budget runs out.
// ---------------------------------------------------------------------------
function probe(p: Puzzle, grid: Int8Array, budget: number, work: Work, maxTrialsPerPass: number): number {
  let st = lineSolve(p, grid, budget, work);
  if (st !== STUCK) return st;
  const belief = new Float64Array(grid.length);
  for (let pass = 0; pass < 200; pass++) {
    if (!computeBeliefs(p, grid, belief)) return CONTRADICTION;
    const order: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
    if (order.length === 0) return verifyGrid(p, grid) ? SOLVED : CONTRADICTION;
    order.sort((a, b) => Math.abs(belief[b]! - 0.5) - Math.abs(belief[a]! - 0.5));
    let moved = false;
    let trials = 0;
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= maxTrialsPerPass || work.n > budget) break;
      trials++;
      const a = trial(p, grid, cell, FILLED, budget, work);
      if (a.status === SOLVED) {
        grid.set(a.grid);
        return SOLVED;
      }
      const b = trial(p, grid, cell, EMPTY, budget, work);
      if (work.n > budget) return STUCK;
      if (b.status === SOLVED && a.status === CONTRADICTION) {
        grid.set(b.grid);
        return SOLVED;
      }
      if (a.status === CONTRADICTION && b.status === CONTRADICTION) return CONTRADICTION;
      let changed = false;
      if (a.status === CONTRADICTION) {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === CONTRADICTION) {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          st = lineSolve(p, grid, budget, work);
          if (st !== STUCK) return st;
        }
      }
      if (changed) moved = true;
    }
    if (!moved) return STUCK;
  }
  return STUCK;
}

// ---------------------------------------------------------------------------
// Cached marginals for DFS: per-line row/column marginals are recomputed
// only for lines whose cells changed since the last computation. This makes
// a DFS node's branching choice ~50x cheaper than full recomputation.
// ---------------------------------------------------------------------------
interface MargCache {
  rowMarg: Float64Array; // [y*W + x]
  colMarg: Float64Array; // [x*H + y]
  rowValid: Uint8Array;
  colValid: Uint8Array;
}

function makeMargCache(p: Puzzle): MargCache {
  return {
    rowMarg: new Float64Array(p.width * p.height).fill(0.5),
    colMarg: new Float64Array(p.width * p.height).fill(0.5),
    rowValid: new Uint8Array(p.height),
    colValid: new Uint8Array(p.width),
  };
}

function margInvalidateDiff(p: Puzzle, before: Int8Array, after: Int8Array, cache: MargCache): void {
  const W = p.width;
  for (let i = 0; i < before.length; i++) {
    if (before[i] !== after[i]) {
      cache.rowValid[(i / W) | 0] = 0;
      cache.colValid[i % W] = 0;
    }
  }
}

function margInvalidateAll(cache: MargCache): void {
  cache.rowValid.fill(0);
  cache.colValid.fill(0);
}

// Recompute stale lines, then combine row+column marginals into belief.
// Returns false when some line is unsatisfiable.
function margBeliefs(p: Puzzle, grid: Int8Array, belief: Float64Array, cache: MargCache): boolean {
  const W = p.width;
  const H = p.height;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    if (cache.rowValid[y]) continue;
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!lineMarginals(line.subarray(0, W), p.rows[y]!, cache.rowMarg.subarray(y * W, (y + 1) * W))) {
      return false;
    }
    cache.rowValid[y] = 1;
  }
  for (let x = 0; x < W; x++) {
    if (cache.colValid[x]) continue;
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!lineMarginals(line.subarray(0, H), p.cols[x]!, cache.colMarg.subarray(x * H, (x + 1) * H))) {
      return false;
    }
    cache.colValid[x] = 1;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) {
        belief[i] = grid[i] === FILLED ? 1 : 0;
        continue;
      }
      const r = Math.min(0.999999, Math.max(0.000001, cache.rowMarg[i]!));
      const c = Math.min(0.999999, Math.max(0.000001, cache.colMarg[x * H + y]!));
      belief[i] = (r * c) / (r * c + (1 - r) * (1 - c));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Marginal-guided DFS with chronological backtracking. Each frame snapshots
// the grid before its decision; on contradiction the last untried value is
// tried, otherwise the search pops further.
// ---------------------------------------------------------------------------
interface Frame {
  snap: Int8Array;
  cell: number;
  val: number;
  triedOther: boolean;
}

function dfs(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  work: Work,
  maxNodes: number,
  probeTrialsPerNode: number,
): number {
  const belief = new Float64Array(grid.length);
  const cache = makeMargCache(p);
  const stack: Frame[] = [];
  let nodes = 0;
  const backtrack = (): boolean => {
    while (stack.length > 0) {
      const fr = stack.pop()!;
      grid.set(fr.snap);
      margInvalidateAll(cache);
      if (!fr.triedOther) {
        fr.triedOther = true;
        stack.push(fr);
        grid[fr.cell] = fr.val === FILLED ? EMPTY : FILLED;
        return true;
      }
    }
    return false;
  };
  for (;;) {
    const before = grid.slice();
    let st = lineSolve(p, grid, budget, work);
    if (st === STUCK && probeTrialsPerNode > 0) {
      st = probe(p, grid, budget, work, probeTrialsPerNode);
    }
    margInvalidateDiff(p, before, grid, cache);
    if (st === SOLVED) return SOLVED;
    if (st === CONTRADICTION) {
      if (!backtrack()) return CONTRADICTION;
      continue;
    }
    if (work.n > budget || nodes >= maxNodes) return STUCK;
    if (!margBeliefs(p, grid, belief, cache)) {
      if (!backtrack()) return CONTRADICTION;
      continue;
    }
    let bestCell = -1;
    let bestCert = -1;
    let bestVal = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const cert = Math.abs(belief[i]! - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = i;
        bestVal = belief[i]! >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) return verifyGrid(p, grid) ? SOLVED : CONTRADICTION;
    nodes++;
    if (nodes % 500 === 0) dbg(`  dfs nodes=${nodes} unknown=${countUnknown(grid)} work=${work.n}`);
    stack.push({ snap: grid.slice(), cell: bestCell, val: bestVal, triedOther: false });
    grid[bestCell] = bestVal;
    cache.rowValid[(bestCell / p.width) | 0] = 0;
    cache.colValid[bestCell % p.width] = 0;
  }
}

// ---------------------------------------------------------------------------
// Deterministic LCG (mulberry32).
// ---------------------------------------------------------------------------
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Local search. Cost = sum over lines of min flips to satisfy the clue.
// Two move types:
//  - line repair (main): pick a violated line, try a few nearest valid
//    placements (random tie-breaks), apply the one with the best exact
//    total-cost delta; uphill moves accepted sometimes to escape plateaus.
//  - single-cell min-conflicts (polish): once the cost is low, sample cells
//    of a violated line and flip the best.
// Restarts from the best grid with a deterministic perturbation.
// Budget counts moves.
// ---------------------------------------------------------------------------
function localSearch(
  p: Puzzle,
  start: Int8Array,
  belief: Float64Array,
  maxMoves: number,
  seed: number,
): { grid: Int8Array; cost: number; moves: number } {
  const W = p.width;
  const H = p.height;
  const rand = rng(seed);
  const line = new Int8Array(Math.max(W, H));
  const lsLine = new Int8Array(Math.max(W, H)); // scratch for cost refreshes only
  const lineOut = new Int8Array(Math.max(W, H));
  const cf = new Float64Array(Math.max(W, H)); // per-cell cost of FILLED
  const ce = new Float64Array(Math.max(W, H)); // per-cell cost of EMPTY

  const grid = start.slice();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) grid[i] = belief[i]! >= 0.5 ? FILLED : EMPTY;
  }
  // Snap every row to its nearest valid placement: all row costs become 0.
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    nearestValidLine(line.subarray(0, W), p.rows[y]!, lineOut);
    for (let x = 0; x < W; x++) grid[y * W + x] = lineOut[x];
  }

  const rowCosts = new Float64Array(H);
  const colCosts = new Float64Array(W);
  const refreshRow = (y: number): number => {
    for (let x = 0; x < W; x++) lsLine[x] = grid[y * W + x];
    rowCosts[y] = lineMinFlips(lsLine.subarray(0, W), p.rows[y]!);
    return rowCosts[y]!;
  };
  const refreshCol = (x: number): number => {
    for (let y = 0; y < H; y++) lsLine[y] = grid[y * W + x];
    colCosts[x] = lineMinFlips(lsLine.subarray(0, H), p.cols[x]!);
    return colCosts[x]!;
  };
  let cost = 0;
  for (let y = 0; y < H; y++) cost += refreshRow(y);
  for (let x = 0; x < W; x++) cost += refreshCol(x);
  if (cost === 0) return { grid, cost, moves: 0 };
  dbg(`  ls start cost=${cost}`);

  let best = grid.slice();
  let bestCost = cost;
  let moves = 0;
  let sinceImprove = 0;
  const STALL = 1000;
  // Tabu: a line repaired at move m cannot be picked again until m + TABU.
  const TABU = 40;
  const tabuR = new Int32Array(H).fill(-1);
  const tabuC = new Int32Array(W).fill(-1);

  const pickViolated = (isRow: boolean): number => {
    if (isRow) {
      const s = Math.floor(rand() * H);
      for (let k = 0; k < H; k++) {
        const y = (s + k) % H;
        if (rowCosts[y]! > 0 && tabuR[y]! <= moves) return y;
      }
      for (let k = 0; k < H; k++) {
        const y = (s + k) % H;
        if (rowCosts[y]! > 0) return y;
      }
      return -1;
    }
    const s = Math.floor(rand() * W);
    for (let k = 0; k < W; k++) {
      const x = (s + k) % W;
      if (colCosts[x]! > 0 && tabuC[x]! <= moves) return x;
    }
    for (let k = 0; k < W; k++) {
      const x = (s + k) % W;
      if (colCosts[x]! > 0) return x;
    }
    return -1;
  };

  const sumCosts = (): number => {
    let s = 0;
    for (let y = 0; y < H; y++) s += rowCosts[y]!;
    for (let x = 0; x < W; x++) s += colCosts[x]!;
    return s;
  };

  while (moves < maxMoves) {
    if (cost === 0) break;
    if (sinceImprove > STALL) {
      // Soft restart: back to the best grid, perturb a few cells only, and
      // keep the rows as they are (no re-snap) so the good structure survives.
      grid.set(best);
      cost = 0;
      for (let y = 0; y < H; y++) cost += refreshRow(y);
      for (let x = 0; x < W; x++) cost += refreshCol(x);
      const nPerturb = Math.max(5, Math.floor(grid.length * 0.005));
      for (let k = 0; k < nPerturb; k++) {
        const cell = Math.floor(rand() * grid.length);
        grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
      }
      cost = 0;
      for (let y = 0; y < H; y++) cost += refreshRow(y);
      for (let x = 0; x < W; x++) cost += refreshCol(x);
      sinceImprove = 0;
      dbg(`  ls restart moves=${moves} cost=${cost} best=${bestCost}`);
      continue;
    }
    const anyBadRow = rowCosts.some((c) => c > 0);
    const anyBadCol = colCosts.some((c) => c > 0);
    const useRow = anyBadRow && (!anyBadCol || rand() < 0.5);

    if (cost <= 25) {
      // Polish: single-cell min-conflicts sampling. Used at low cost only:
      // mixed in at higher cost it breaks line structure and hurts.
      let bestCell = -1;
      let bestDelta = Infinity;
      const SAMPLES = 8;
      if (useRow) {
        const y = pickViolated(true);
        if (y < 0) break;
        const base = rowCosts[y]!;
        for (let s = 0; s < SAMPLES; s++) {
          const x = Math.floor(rand() * W);
          const cell = y * W + x;
          const oldC = colCosts[x]!;
          grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
          const delta = refreshRow(y) - base + (refreshCol(x) - oldC);
          grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
          rowCosts[y] = base;
          colCosts[x] = oldC;
          if (delta < bestDelta) {
            bestDelta = delta;
            bestCell = cell;
          }
        }
      } else {
        const x = pickViolated(false);
        if (x < 0) break;
        const base = colCosts[x]!;
        for (let s = 0; s < SAMPLES; s++) {
          const y = Math.floor(rand() * H);
          const cell = y * W + x;
          const oldR = rowCosts[y]!;
          grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
          const delta = refreshCol(x) - base + (refreshRow(y) - oldR);
          grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
          rowCosts[y] = oldR;
          colCosts[x] = base;
          if (delta < bestDelta) {
            bestDelta = delta;
            bestCell = cell;
          }
        }
      }
      if (bestCell < 0) break;
      if (bestDelta > 0 && rand() >= 0.25) {
        const y = (bestCell / W) | 0;
        const x = bestCell % W;
        if (useRow) bestCell = y * W + Math.floor(rand() * W);
        else bestCell = Math.floor(rand() * H) * W + x;
      }
      const y = (bestCell / W) | 0;
      const x = bestCell % W;
      grid[bestCell] = grid[bestCell] === FILLED ? EMPTY : FILLED;
      refreshRow(y);
      refreshCol(x);
      cost = sumCosts();
      moves++;
    } else {
      // Best-response line repair: for the violated line, the exact cost
      // delta of flipping each of its cells is computed (each crossing line
      // holds exactly one flipped cell, so the deltas decompose exactly),
      // then the valid placement minimizing the total delta is found by a
      // weighted DP. This is the optimal single-line move given the rest.
      let bestDelta = Infinity;
      if (useRow) {
        const y = pickViolated(true);
        if (y < 0) break;
        for (let x = 0; x < W; x++) {
          const cell = y * W + x;
          const cur = grid[cell];
          const oldC = colCosts[x]!;
          grid[cell] = cur === FILLED ? EMPTY : FILLED;
          const d = refreshCol(x) - oldC;
          grid[cell] = cur;
          colCosts[x] = oldC;
          if (cur === FILLED) {
            cf[x] = 0;
            ce[x] = d;
          } else {
            cf[x] = d;
            ce[x] = 0;
          }
        }
        const dpTotal = weightedPlacement(W, p.rows[y]!, cf, ce, lineOut, rand);
        bestDelta = -rowCosts[y]! + dpTotal;
        // Simulated annealing: uphill moves accepted with prob exp(-d/T),
        // T cooling linearly from 6 to 0.3 over the move budget.
        const tempR = 6 * (1 - moves / maxMoves) + 0.3;
        if (bestDelta > 0 && rand() >= Math.exp(-bestDelta / tempR)) {
          moves++;
          continue;
        }
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== grid[y * W + x]) {
            grid[y * W + x] = lineOut[x]!;
            refreshCol(x);
          }
        }
        refreshRow(y);
        tabuR[y] = moves + TABU;
      } else {
        const x = pickViolated(false);
        if (x < 0) break;
        for (let y = 0; y < H; y++) {
          const cell = y * W + x;
          const cur = grid[cell];
          const oldR = rowCosts[y]!;
          grid[cell] = cur === FILLED ? EMPTY : FILLED;
          const d = refreshRow(y) - oldR;
          grid[cell] = cur;
          rowCosts[y] = oldR;
          if (cur === FILLED) {
            cf[y] = 0;
            ce[y] = d;
          } else {
            cf[y] = d;
            ce[y] = 0;
          }
        }
        const dpTotal = weightedPlacement(H, p.cols[x]!, cf, ce, lineOut, rand);
        bestDelta = -colCosts[x]! + dpTotal;
        const tempC = 6 * (1 - moves / maxMoves) + 0.3;
        if (bestDelta > 0 && rand() >= Math.exp(-bestDelta / tempC)) {
          moves++;
          continue;
        }
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== grid[y * W + x]) {
            grid[y * W + x] = lineOut[y]!;
            refreshRow(y);
          }
        }
        refreshCol(x);
        tabuC[x] = moves + TABU;
      }
      cost = sumCosts();
      moves++;
    }
    if (moves % 2000 === 0) dbg(`  ls moves=${moves} cost=${cost} best=${bestCost}`);
    if (cost < bestCost) {
      bestCost = cost;
      best.set(grid);
      sinceImprove = 0;
    } else {
      sinceImprove++;
    }
  }
  return { grid: best, cost: bestCost, moves };
}

// ---------------------------------------------------------------------------
// Orchestration per puzzle.
// ---------------------------------------------------------------------------
function solveOne(p: Puzzle, idx: number): { grid: Int8Array; solved: boolean; work: number; moves: number } {
  const N = p.width * p.height;
  const big = N >= 2400;
  const work: Work = { n: 0 };
  const grid = new Int8Array(N); // all UNKNOWN
  // Budgets in line solves. Big loose puzzles barely move under search
  // (each decision fixes ~0 cells), so the DFS gets a large node budget
  // with cached marginals (cheap nodes) and the local search gets the rest.
  const probeBudget = big ? 400000 : 120000;
  const dfsBudget = big ? 3000000 : 300000;
  const dfsNodes = big ? 20000 : 2000;
  const probeTrialsNode = big ? 0 : 60;

  let st = probe(p, grid, probeBudget, work, big ? 400 : 1000);
  dbg(`i${String(idx + 1).padStart(3, '0')} probe st=${st} unknown=${countUnknown(grid)} work=${work.n}`);
  if (st === SOLVED) return { grid, solved: true, work: work.n, moves: 0 };
  // DFS only for small puzzles: on the big loose puzzles it thrashes
  // (unknown oscillates ~3000 over thousands of nodes) and its partial
  // grid makes a worse local-search start than the probe grid.
  if (!big && st !== CONTRADICTION) {
    const g2 = grid.slice();
    const w2: Work = { n: work.n };
    const dst = dfs(p, g2, dfsBudget, w2, dfsNodes, probeTrialsNode);
    work.n = w2.n;
    dbg(`i${String(idx + 1).padStart(3, '0')} dfs st=${dst} unknown=${countUnknown(g2)} work=${work.n}`);
    if (dst === SOLVED) return { grid: g2, solved: true, work: work.n, moves: 0 };
    grid.set(g2);
  }
  // Local search from the propagated partial grid.
  const belief = new Float64Array(N).fill(0.5);
  computeBeliefs(p, grid, belief);
  const ls = localSearch(p, grid, belief, big ? 9000 : 20000, 0x9e3779b9 + idx * 7919);
  dbg(`i${String(idx + 1).padStart(3, '0')} localsearch cost=${ls.cost} moves=${ls.moves}`);
  if (ls.cost === 0 && verifyGrid(p, ls.grid)) {
    return { grid: ls.grid, solved: true, work: work.n, moves: ls.moves };
  }
  // Unresolved: output the best grid we have (unknowns as empty).
  return { grid: ls.grid, solved: false, work: work.n, moves: ls.moves };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solveOne(p, Number(id.slice(1)) - 1);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
