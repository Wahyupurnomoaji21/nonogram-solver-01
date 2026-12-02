// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Reads every puzzle under MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
// and writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output): one row
// per line, '#' filled and '.' empty.
//
// Method (all my own code, written for this entry):
//   1. Exact line solving: for every row and column, a forward/backward
//      dynamic program over the clue blocks enumerates which cells can be
//      filled or empty in some placement consistent with the known cells.
//      Cells forced in every placement are fixed; the lines are re-solved
//      to a fixed point through dirty-line worklists.
//   2. Probing: an unknown cell is tried filled and empty (each trial is a
//      fresh propagation on a copy). A value that contradicts is ruled out;
//      cells both trials agree on are fixed. A few capped passes.
//   3. Belief propagation: a weighted line DP turns each line's clue and
//      the current cell beliefs into posterior marginals; row and column
//      posteriors are combined (naive Bayes) and iterated with damping,
//      so information flows across the whole grid and the most certain
//      cells stand out sharply.
//   4. Decimation search: depth-first search branches on the globally
//      most certain cell from the belief-propagation marginals, trying
//      the majority value first and propagating at every node, with
//      chronological backtracking. Beliefs are refreshed as the search
//      descends.
//      so two runs on the same set write byte-identical answers. If a
//      puzzle exhausts its budget, the remaining unknowns are filled by
//      placement majority, so the answer is always in the stated format.
//
// No network, no clock reads, no randomness, no files outside /input,
// /output and this program's own directory.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const clue = (line: string): number[] => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? '0'));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving with placement counting
// ---------------------------------------------------------------------------
//
// solveLine(line, clue, forced, fillWays, emptyWays, wantCounts) answers
// whether any placement of the blocks fits the known cells, and fills
// `forced` with the value every placement agrees on (UNKNOWN where they
// disagree). With wantCounts it also fills fillWays/emptyWays with capped
// placement counts, used to pick branch cells and values.
//
// Dynamic programs over the line, both directions:
//   fwd[j][i]: the first j blocks fit inside cells [0, i).
//   bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
// A cell can be empty when some split j has fwd[j][c] and bwd[j][c+1]; a
// cell can be filled when some block j placed at [s, s+len) covers it with
// both sides feasible. Counting variants of the same recurrences give the
// placement counts, capped so they never overflow a double.

const COUNT_CAP = 1e12;

let fwdB = new Uint8Array(0);
let bwdB = new Uint8Array(0);
let fwdC = new Float64Array(0);
let bwdC = new Float64Array(0);

function ensureTables(cells: number): void {
  if (fwdB.length < cells) {
    fwdB = new Uint8Array(cells);
    bwdB = new Uint8Array(cells);
    fwdC = new Float64Array(cells);
    bwdC = new Float64Array(cells);
  }
}

function solveLine(
  line: Int8Array,
  clue: number[],
  forced: Int8Array,
  fillWays: Float64Array,
  emptyWays: Float64Array,
  wantCounts: boolean,
): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  ensureTables((k + 1) * W2 + W2);
  // The DP tables are reused across calls: zero the region this call
  // uses, since the recurrences read edge entries (fwd[j][0], bwd[j][L])
  // that the loops below never write.
  fwdB.fill(0, 0, (k + 1) * W1);
  bwdB.fill(0, 0, (k + 1) * W2);
  if (wantCounts) {
    fwdC.fill(0, 0, (k + 1) * W1);
    bwdC.fill(0, 0, (k + 1) * W2);
  }

  // Prefix counts of known EMPTY / FILLED cells, for O(1) range tests.
  const preEmpty = new Int32Array(L + 1);
  const preFilled = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preEmpty[i + 1] = preEmpty[i] + (line[i] === EMPTY ? 1 : 0);
    preFilled[i + 1] = preFilled[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => preEmpty[b] - preEmpty[a] === 0;
  const noFilled = (a: number, b: number): boolean => preFilled[b] - preFilled[a] === 0;

  // Forward feasibility: fwd[j * W1 + i].
  for (let i = 0; i <= L; i++) fwdB[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwdB[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwdB[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1;
        }
      }
      fwdB[base + i] = ok ? 1 : 0;
    }
  }
  if (fwdB[k * W1 + L] !== 1) return false;

  // Backward feasibility: bwd[j * W2 + i].
  for (let i = 0; i <= L; i++) bwdB[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdB[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwdB[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1;
        }
      }
      bwdB[base + i] = ok ? 1 : 0;
    }
  }

  // Which cells can be empty, which can be filled.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwdB[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwdB[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwdB[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwdB[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canE = canEmpty[c] === 1;
    if (!canFill && !canE) return false;
    if (line[c] !== UNKNOWN) {
      forced[c] = line[c];
    } else {
      forced[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
  }

  if (!wantCounts) return true;

  // Placement counts, capped: fwdC[j][i] ways for the first j blocks in
  // [0, i); bwdC[j][i] ways for blocks j..k-1 in [i, L). The two cases
  // (cell i-1 left empty, block j-1 ends at i) are disjoint.
  const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);
  for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ways = 0;
      if (fwdB[base + i - 1] === 1 && line[i - 1] !== FILLED) ways += fwdC[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwdB[s] === 1) ways += fwdC[s];
        } else if (s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1) {
          ways += fwdC[prev + s - 1];
        }
      }
      fwdC[base + i] = cap(ways);
    }
  }
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ways = 0;
      if (line[i] !== FILLED && bwdB[base + i + 1] === 1) ways += bwdC[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwdB[k * W2 + e] === 1) ways += bwdC[k * W2 + e];
        } else if (e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1) {
          ways += bwdC[next + e + 1];
        }
      }
      bwdC[base + i] = cap(ways);
    }
  }
  for (let c = 0; c < L; c++) {
    let eWays = 0;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) {
        eWays += fwdC[j * W1 + c] * bwdC[j * W2 + c + 1];
        if (eWays > COUNT_CAP) eWays = COUNT_CAP;
      }
    }
    emptyWays[c] = eWays;
    let fWays = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0 || s + len > L) continue;
        if (!noEmpty(s, s + len)) continue;
        const e = s + len;
        let leftWays = 0;
        if (j === 0) {
          if (fwdB[s] === 1) leftWays = fwdC[s];
        } else if (s >= 1 && line[s - 1] !== FILLED && fwdB[j * W1 + s - 1] === 1) {
          leftWays = fwdC[j * W1 + s - 1];
        }
        if (leftWays === 0) continue;
        let rightWays = 0;
        if (j === k - 1) {
          if (bwdB[k * W2 + e] === 1) rightWays = bwdC[k * W2 + e];
        } else if (e < L && line[e] !== FILLED && bwdB[(j + 1) * W2 + e + 1] === 1) {
          rightWays = bwdC[(j + 1) * W2 + e + 1];
        }
        fWays += leftWays * rightWays;
        if (fWays > COUNT_CAP) fWays = COUNT_CAP;
      }
    }
    fillWays[c] = fWays;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point (work-budgeted, dirty-line worklists)
// ---------------------------------------------------------------------------

type Work = { used: number; limit: number };

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

function gridSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const line = new Int8Array(Math.max(p.w, p.h));
  const forced = new Int8Array(Math.max(p.w, p.h));
  const fw = new Float64Array(Math.max(p.w, p.h));
  const ew = new Float64Array(Math.max(p.w, p.h));
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) line[x] = grid[y * p.w + x];
    if (!solveLine(line.subarray(0, p.w), p.rows[y], forced, fw, ew, false)) return false;
    for (let x = 0; x < p.w; x++) if (forced[x] !== line[x]) return false;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) line[y] = grid[y * p.w + x];
    if (!solveLine(line.subarray(0, p.h), p.cols[x], forced, fw, ew, false)) return false;
    for (let y = 0; y < p.h; y++) if (forced[y] !== line[y]) return false;
  }
  return true;
}

// Propagate grid in place. dirtyRows/dirtyCols (optional) seed the
// worklists; without them every line starts dirty.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  dirtyRows?: Uint8Array | null,
  dirtyCols?: Uint8Array | null,
): PropStatus {
  const W = p.w;
  const H = p.h;
  const rowLine = new Int8Array(W);
  const rowForced = new Int8Array(W);
  const colLine = new Int8Array(H);
  const colForced = new Int8Array(H);
  const fw = new Float64Array(Math.max(W, H));
  const ew = new Float64Array(Math.max(W, H));

  const rowQ: number[] = [];
  const colQ: number[] = [];
  const rowIn = new Uint8Array(H);
  const colIn = new Uint8Array(W);
  const pushRow = (y: number): void => {
    if (!rowIn[y]) {
      rowIn[y] = 1;
      rowQ.push(y);
    }
  };
  const pushCol = (x: number): void => {
    if (!colIn[x]) {
      colIn[x] = 1;
      colQ.push(x);
    }
  };
  if (dirtyRows) {
    for (let y = 0; y < H; y++) if (dirtyRows[y]) pushRow(y);
  } else {
    for (let y = 0; y < H; y++) pushRow(y);
  }
  if (dirtyCols) {
    for (let x = 0; x < W; x++) if (dirtyCols[x]) pushCol(x);
  } else {
    for (let x = 0; x < W; x++) pushCol(x);
  }

  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const y = rowQ.pop() as number;
      rowIn[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowLine[x] = grid[y * W + x];
        if (rowLine[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.used > work.limit) return 'budget';
      if (!solveLine(rowLine.subarray(0, W), p.rows[y], rowForced, fw, ew, false)) {
        return 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (rowForced[x] !== rowLine[x]) {
          grid[y * W + x] = rowForced[x];
          pushCol(x);
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop() as number;
      colIn[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colLine[y] = grid[y * W + x];
        if (colLine[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.used > work.limit) return 'budget';
      if (!solveLine(colLine.subarray(0, H), p.cols[x], colForced, fw, ew, false)) {
        return 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (colForced[y] !== colLine[y]) {
          grid[y * W + x] = colForced[y];
          pushRow(y);
        }
      }
    }
  }
  if (!gridSolved(grid)) return 'stuck';
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing: try an unknown cell both ways; rule out contradictions, keep
// agreements. Capped by a trial count so the budget survives for search.
// ---------------------------------------------------------------------------

function probe(p: Puzzle, grid: Int8Array, work: Work, maxTrials: number): PropStatus {
  let status = propagate(p, grid, work);
  if (status !== 'stuck') return status;
  const W = p.w;
  const H = p.h;
  for (let pass = 0; pass < 6; pass++) {
    // The trial cap is per pass: each pass's fixes sharpen the next
    // pass's trials, so a cap spanning all passes would starve the
    // later, most productive ones.
    let trials = 0;
    // Order the unknown cells: lines with the fewest unknowns first.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    const cells: number[] = [];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowUnknown[y]++;
          colUnknown[x]++;
          cells.push(y * W + x);
        }
      }
    }
    if (cells.length === 0) return verifyGrid(p, grid) ? 'solved' : 'contradiction';
    cells.sort((a, b) => {
      const ra = Math.min(rowUnknown[(a / W) | 0], colUnknown[a % W]);
      const rb = Math.min(rowUnknown[(b / W) | 0], colUnknown[b % W]);
      return ra - rb || a - b;
    });
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= maxTrials || work.used > work.limit) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[y] = 1;
      dc[x] = 1;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      trials++;
      const sa = propagate(p, trialA, work, dr, dc);
      if (sa === 'solved') {
        grid.set(trialA);
        return 'solved';
      }
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      trials++;
      const sb = propagate(p, trialB, work, dr, dc);
      if (sb === 'solved' && sa === 'contradiction') {
        grid.set(trialB);
        return 'solved';
      }
      if (sa === 'budget' || sb === 'budget') return 'stuck';
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      if (sa === 'contradiction') {
        grid.set(trialB);
        moved = true;
        continue;
      }
      if (sb === 'contradiction') {
        grid.set(trialA);
        moved = true;
        continue;
      }
      // Both trials live: fix every cell they agree on.
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
          grid[i] = trialA[i];
          agreed = true;
        }
      }
      if (agreed) {
        moved = true;
        status = propagate(p, grid, work);
        if (status !== 'stuck') return status;
      }
    }
    if (!moved) return 'stuck';
  }
  return propagate(p, grid, work);
}

// ---------------------------------------------------------------------------
// Greedy decimation with backjumping
// ---------------------------------------------------------------------------
//
// Fix the single most certain unknown cell from the belief-propagation
// marginals, propagate after every fix, and repeat. A fix that
// contradicts is flipped to the other value; if both values contradict,
// the error is an earlier decision, so the search jumps back jumpK
// decisions, flips that one, and resumes. The jump matters: on the
// practice set the culprit decision is about a hundred fixes back, so
// flipping the last decision (or the last few) still contradicts, while
// a jump of a hundred walks straight to a solution. The stack keeps a
// snapshot per decision, so any jump restores the exact grid.
//
// The beliefs are only a guide — every fix is checked by propagation —
// so a wrong belief costs a backtrack, never a wrong answer.

type Decision = { cell: number; value: number; snapshot: Int8Array };

function greedyDecimate(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  jumpK: number,
  maxBacktracks: number,
): 'solved' | 'failed' {
  let belief: Float64Array | null = null;
  let sinceRefresh = 0;
  let backtracks = 0;
  const stack: Decision[] = [];
  for (let step = 0; step < 6000; step++) {
    if (gridSolved(grid)) return 'solved';
    if (work.used > work.limit) return 'failed';
    if (belief === null || sinceRefresh >= 64) {
      belief = computeBeliefs(p, grid, work, 8);
      sinceRefresh = 0;
    }
    let cell = -1;
    let best = -1;
    let first = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const bias = Math.abs(belief[i] - 0.5);
      if (bias > best) {
        best = bias;
        cell = i;
        first = belief[i] >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return 'failed';
    const saved = grid.slice();
    const y = (cell / p.w) | 0;
    const x = cell % p.w;
    const dr = new Uint8Array(p.h);
    const dc = new Uint8Array(p.w);
    dr[y] = 1;
    dc[x] = 1;
    grid[cell] = first;
    let s = propagate(p, grid, work, dr, dc);
    if (s === 'contradiction') {
      grid.set(saved);
      grid[cell] = first === FILLED ? EMPTY : FILLED;
      s = propagate(p, grid, work, dr, dc);
      if (s === 'contradiction') {
        if (stack.length < jumpK || backtracks >= maxBacktracks) return 'failed';
        backtracks++;
        for (let j = 0; j < jumpK - 1; j++) stack.pop();
        const target = stack.pop()!;
        grid.set(target.snapshot);
        grid[target.cell] = target.value === FILLED ? EMPTY : FILLED;
        const ty = (target.cell / p.w) | 0;
        const tx = target.cell % p.w;
        const tr = new Uint8Array(p.h);
        const tc = new Uint8Array(p.w);
        tr[ty] = 1;
        tc[tx] = 1;
        const s2 = propagate(p, grid, work, tr, tc);
        if (s2 === 'contradiction') return 'failed';
        if (s2 === 'solved') return 'solved';
        stack.push({
          cell: target.cell,
          value: grid[target.cell],
          snapshot: target.snapshot,
        });
        belief = null;
        sinceRefresh = 0;
        continue;
      }
    }
    if (s === 'solved') return 'solved';
    stack.push({ cell, value: grid[cell], snapshot: saved });
    sinceRefresh++;
  }
  return 'failed';
}

// ---------------------------------------------------------------------------
// Depth-first search with propagation at every node
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Belief propagation: weighted line DP + iterated row/column marginals
// ---------------------------------------------------------------------------
//
// linePost answers, for one line, the posterior probability that each cell
// is filled, given the clue and a per-cell fill prior. It is the same
// forward/backward dynamic program as the exact line solver, but with
// weights: a placement's weight is the product of its cells' priors, so
// F[j][i] is the total weight of the first j blocks inside [0, i) and
// B[j][i] the same for blocks j..k-1 inside [i, L). A cell's fill weight
// is the sum over the feasible block placements covering it (added with a
// difference array over each placement's span); its empty weight is the
// sum over the splits that leave it empty. The ratio is the posterior.
//
// computeBeliefs iterates that over every row and column, combining the
// two directions per cell by naive Bayes with damping, until the beliefs
// stop moving or the iteration cap is hit. The beliefs are only a guide
// for the search order — correctness always comes from propagation and
// exhaustive backtracking — so their staleness costs time, never truth.

let wF = new Float64Array(0);
let wB = new Float64Array(0);
let wE = new Float64Array(0);
let wPrior = new Float64Array(0);
let wPrefF = new Float64Array(0);
let wZeroF = new Int32Array(0);
let wDiff = new Float64Array(0);

function ensureW(tables: number, line: number): void {
  if (wF.length < tables) {
    wF = new Float64Array(tables);
    wB = new Float64Array(tables);
  }
  if (wE.length < line) {
    wE = new Float64Array(line);
    wPrior = new Float64Array(line);
    wPrefF = new Float64Array(line);
    wZeroF = new Int32Array(line);
    wDiff = new Float64Array(line);
  }
}

function linePost(
  line: Int8Array,
  clue: number[],
  q: Float64Array,
  out: Float64Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  ensureW((k + 1) * W2 + W2, L + 1);
  // The weighted tables are reused across calls: zero the region this
  // call uses, since the recurrences read edge entries (F[j][0], B[j][L])
  // that the loops below never write. Stale values there silently
  // corrupt the posteriors (and the search that trusts them).
  wF.fill(0, 0, (k + 1) * W1);
  wB.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) {
      wPrior[i] = 1;
      wE[i] = 0;
    } else if (line[i] === EMPTY) {
      wPrior[i] = 0;
      wE[i] = 1;
    } else {
      const qq = q[i] < 1e-6 ? 1e-6 : q[i] > 0.999999 ? 0.999999 : q[i];
      wPrior[i] = qq;
      wE[i] = 1 - qq;
    }
  }
  wPrefF[0] = 1;
  wZeroF[0] = 0;
  for (let i = 0; i < L; i++) {
    wPrefF[i + 1] = wPrefF[i] * (wPrior[i] === 0 ? 1 : wPrior[i]);
    wZeroF[i + 1] = wZeroF[i] + (wPrior[i] === 0 ? 1 : 0);
  }
  const prodF = (a: number, b: number): number =>
    wZeroF[b] - wZeroF[a] > 0 ? 0 : wPrefF[b] / wPrefF[a];
  for (let i = 0; i <= L; i++) wF[i] = i === 0 ? 1 : wF[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = wF[j * W1 + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const pr = prodF(s, i);
        if (pr > 0) {
          if (j === 1) v += wF[s] * pr;
          else if (s >= 1) v += wF[(j - 1) * W1 + s - 1] * wE[s - 1] * pr;
        }
      }
      wF[j * W1 + i] = v;
    }
  }
  const Z = wF[k * W1 + L];
  if (!(Z > 0)) return false;
  for (let i = L; i >= 0; i--) wB[k * W2 + i] = i === L ? 1 : wB[k * W2 + i + 1] * wE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = wB[j * W2 + i + 1] * wE[i];
      const en = i + len;
      if (en <= L) {
        const pr = prodF(i, en);
        if (pr > 0) {
          if (j === k - 1) v += wB[k * W2 + en] * pr;
          else if (en < L) v += wE[en] * wB[(j + 1) * W2 + en + 1] * pr;
        }
      }
      wB[j * W2 + i] = v;
    }
  }
  for (let c = 0; c <= L; c++) wDiff[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c] === FILLED ? 1 : 0;
      continue;
    }
    let pe = 0;
    for (let j = 0; j <= k; j++) pe += wF[j * W1 + c] * wE[c] * wB[j * W2 + c + 1];
    out[c] = -pe;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const pr = prodF(s, s + len);
      if (pr === 0) continue;
      const en = s + len;
      const left = j === 0 ? wF[s] : s >= 1 ? wF[j * W1 + s - 1] * wE[s - 1] : 0;
      if (left === 0) continue;
      const right =
        j === k - 1 ? wB[k * W2 + en] : en < L ? wE[en] * wB[(j + 1) * W2 + en + 1] : 0;
      const w = left * pr * right;
      if (w === 0) continue;
      wDiff[s] += w;
      wDiff[en] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += wDiff[c];
    if (line[c] !== UNKNOWN) continue;
    const pf = run;
    const pe = -out[c];
    out[c] = pf / (pf + pe);
  }
  return true;
}

function computeBeliefs(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  iters: number,
): Float64Array {
  const W = p.w;
  const H = p.h;
  // Proper loopy belief propagation with separate messages. Each cell has
  // exactly two factors (its row, its column). The message from a row
  // factor to a cell is the line posterior computed with the COLUMN
  // messages as priors, divided by the cell's own column message (in
  // odds), so no evidence is counted twice; the column message is
  // symmetric. The belief is the normalized product of the two messages.
  // A naive row-times-column product of posteriors double-counts the
  // evidence and turns overconfident: on the practice set it steered the
  // search into contradictions hundreds of decisions deep, while these
  // messages walk the greedy path to a solution with no wrong fix.
  const mr = new Float64Array(W * H).fill(0.5);
  const mc = new Float64Array(W * H).fill(0.5);
  const b = new Float64Array(W * H);
  const line = new Int8Array(Math.max(W, H));
  const q = new Float64Array(Math.max(W, H));
  const out = new Float64Array(Math.max(W, H));
  const clampP = (v: number): number =>
    v < 1e-9 ? 1e-9 : v > 1 - 1e-9 ? 1 - 1e-9 : v;
  const divOdds = (post: number, other: number): number => {
    const oPost = clampP(post) / (1 - clampP(post));
    const oOther = clampP(other) / (1 - clampP(other));
    const o = oPost / oOther;
    return o / (1 + o);
  };
  for (let it = 0; it < iters; it++) {
    let maxCh = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x];
        q[x] = mc[y * W + x];
      }
      if (!linePost(line.subarray(0, W), p.rows[y], q.subarray(0, W), out.subarray(0, W))) {
        continue;
      }
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const upd = 0.5 * mr[i] + 0.5 * divOdds(out[x], mc[i]);
        const d = Math.abs(upd - mr[i]);
        if (d > maxCh) maxCh = d;
        mr[i] = upd;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x];
        q[y] = mr[y * W + x];
      }
      if (!linePost(line.subarray(0, H), p.cols[x], q.subarray(0, H), out.subarray(0, H))) {
        continue;
      }
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const upd = 0.5 * mc[i] + 0.5 * divOdds(out[y], mr[i]);
        const d = Math.abs(upd - mc[i]);
        if (d > maxCh) maxCh = d;
        mc[i] = upd;
      }
    }
    for (let i = 0; i < b.length; i++) {
      if (grid[i] !== UNKNOWN) {
        b[i] = grid[i] === FILLED ? 1 : 0;
        continue;
      }
      const a = mr[i] * mc[i];
      const bb = (1 - mr[i]) * (1 - mc[i]);
      b[i] = a + bb > 0 ? a / (a + bb) : 0.5;
    }
    if (maxCh < 0.002) break;
  }
  return b;
}

type SearchCtx = {
  nodes: number;
  nodeLimit: number;
  belief: Float64Array | null;
  beliefDepth: number;
  maxDepth: number;
  depth: number;
};

function dfsInner(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  ctx: SearchCtx,
  dirtyRows?: Uint8Array | null,
  dirtyCols?: Uint8Array | null,
): Int8Array | null {
  if (ctx.nodes > ctx.nodeLimit || work.used > work.limit) return null;
  ctx.nodes++;
  // Only the lines the parent's branch touched can have changed: seeding
  // the worklists with them (instead of every line) makes each node cost
  // a handful of line solves rather than a whole pass.
  const status = propagate(p, grid, work, dirtyRows, dirtyCols);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  // Branch on the globally most certain unknown cell from the belief
  // propagation marginals. Beliefs are refreshed when the search has
  // descended 64 levels past the depth they were computed at: refreshing
  // by node count wastes most of the refreshes on backtrack churn, where
  // the beliefs barely change, while refreshing by depth keeps them fresh
  // exactly along the path being walked. They only order the search —
  // both values are always tried — so stale beliefs cost time, never
  // correctness.
  if (ctx.belief === null || ctx.depth - ctx.beliefDepth >= 64) {
    ctx.belief = computeBeliefs(p, grid, work, 8);
    ctx.beliefDepth = ctx.depth;
  }
  const belief = ctx.belief;
  let cell = -1;
  let bestBias = -1;
  let first = FILLED;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const bias = Math.abs(belief[i] - 0.5);
    if (bias > bestBias) {
      bestBias = bias;
      cell = i;
      first = belief[i] >= 0.5 ? FILLED : EMPTY;
    }
  }
  if (cell < 0) return null;
  const order = first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const by = (cell / p.w) | 0;
  const bx = cell % p.w;
  for (const value of order) {
    const child = grid.slice();
    child[cell] = value;
    const dr = new Uint8Array(p.h);
    const dc = new Uint8Array(p.w);
    dr[by] = 1;
    dc[bx] = 1;
    const found = dfs(p, child, work, ctx, dr, dc);
    if (found !== null) return found;
    if (ctx.nodes > ctx.nodeLimit || work.used > work.limit) return null;
  }
  return null;
}

// Depth-tracking wrapper around the search: the deepest decision level
// reached tells whether wrong choices are refuted quickly (shallow) or
// stay silent for a long time (deep).
function dfs(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  ctx: SearchCtx,
  dirtyRows?: Uint8Array | null,
  dirtyCols?: Uint8Array | null,
): Int8Array | null {
  ctx.depth++;
  if (ctx.depth > ctx.maxDepth) ctx.maxDepth = ctx.depth;
  try {
    return dfsInner(p, grid, work, ctx, dirtyRows, dirtyCols);
  } finally {
    ctx.depth--;
  }
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: propagate, probe, search, then a majority fill so the
// answer is always in the stated format.
// ---------------------------------------------------------------------------

// Work budget per puzzle, in line solves. Tuned so the whole set stays far
// inside the 60 s wall on the grader: local runs use a small fraction of it.
function workLimit(p: Puzzle): number {
  const cells = p.w * p.h;
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 120000;
  return 240000;
}

function majorityFill(p: Puzzle, grid: Int8Array): void {
  const W = p.w;
  const H = p.h;
  const line = new Int8Array(Math.max(W, H));
  const forced = new Int8Array(Math.max(W, H));
  const fw = new Float64Array(Math.max(W, H));
  const ew = new Float64Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    solveLine(line.subarray(0, W), p.rows[y], forced, fw, ew, true);
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        grid[y * W + x] = fw[x] >= ew[x] ? FILLED : EMPTY;
      }
    }
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  const work: Work = { used: 0, limit: workLimit(p) };
  let status = propagate(p, grid, work);
  if (status === 'stuck' && p.w * p.h > 2500) {
    // The big puzzles are where greedy decimation shines: it walks
    // straight to a solution in about a second, and its backjump covers
    // the case where an early decision turns out wrong. It works on a
    // copy, so a failure leaves the grid untouched for the probe/search
    // below, and its spent work is refunded to the search budget.
    const greedy = grid.slice();
    const spent = work.used;
    if (greedyDecimate(p, greedy, work, 100, 8) === 'solved') return greedy;
    work.used = spent;
  }
  if (status === 'stuck') {
    // Probing pays on the small and medium puzzles and barely moves the
    // big ones, so the big ones keep only a short probe before the search.
    const trials = p.w * p.h <= 900 ? 2000 : p.w * p.h <= 2500 ? 4000 : 1500;
    status = probe(p, grid, work, trials);
  }
  if (status === 'stuck') {
    const ctx: SearchCtx = {
      nodes: 0,
      nodeLimit: 20000,
      belief: null,
      beliefDepth: 0,
      maxDepth: 0,
      depth: 0,
    };
    const found = dfs(p, grid, work, ctx);
    if (found !== null) return found;
  } else if (status === 'solved') {
    return grid;
  }
  if (!gridSolved(grid)) majorityFill(p, grid);
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: one run answers the whole set.
// ---------------------------------------------------------------------------

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
