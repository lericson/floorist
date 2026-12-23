// The wall segments visible in an occupancy grid: a port of
// floorist.predict.visible_segments (floorist/g2/annotate_ms.py and
// floorist/polylines), exact down to the order of the segments, which the
// model sees.
//
// Segments are arrays [[x0, y0], [x1, y1]] in metres, origin at the grid
// centre, x along columns and y up (against rows).

export const UNKNOWN = 0, FREE = 1, OCCUPIED = 2, WINDOW_BIT = 4, WINDOW = OCCUPIED | WINDOW_BIT;

// Marching squares lookup: corner sum -> segment between corner positions
// (dx, drow), as floorist.g2.marching_square._lut.
const LUT = (() => {
  const pos = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const weights = [1, 2, 4, 8];
  const adjacent = (u, v) => Math.abs(pos[u][0] - pos[v][0]) + Math.abs(pos[u][1] - pos[v][1]) === 1;
  const lut = new Array(16).fill(null);
  for (let u = 0; u < 4; u++)
    for (let v = u + 1; v < 4; v++)
      if (adjacent(u, v)) lut[weights[u] + weights[v]] = [pos[u], pos[v]];
  for (let u = 0; u < 4; u++)
    for (let v = 0; v < 4; v++)
      for (let w = u + 1; w < 4; w++)
        if (u !== v && v !== w && adjacent(u, v) && adjacent(v, w))
          lut[weights[u] + weights[v] + weights[w]] = [pos[u], pos[w]];
  return lut;
})();

// Segments of the occupied/unknown boundary, as [[row, col], [row, col]]
// pixel indices of the endpoints, in the order and orientation that
// recover_all + sort_vertices + LocatedGrid.ij(floor=True) give.
export function marchPixels(gridmap, Q) {
  const g = Uint8Array.from(gridmap);
  // dilate_occupied_into_unknown, from the original values.
  const orig = Uint8Array.from(gridmap);
  const at = (i, j) => (0 <= i && i < Q && 0 <= j && j < Q) ? orig[i*Q + j] : 0;
  for (let i = 0; i < Q; i++)
    for (let j = 0; j < Q; j++) {
      if (orig[i*Q + j] !== UNKNOWN) continue;
      const bits = at(i - 1, j) | at(i + 1, j) | at(i, j - 1) | at(i, j + 1);
      if ((bits & (OCCUPIED | FREE)) === OCCUPIED) g[i*Q + j] = OCCUPIED;
    }
  const occ = (i, j) => (g[i*Q + j] & OCCUPIED) ? 1 : 0;
  const unk = (i, j) => g[i*Q + j] === UNKNOWN;
  const out = [];
  for (let i = 0; i < Q - 1; i++)
    for (let j = 0; j < Q - 1; j++) {
      if (unk(i, j) || unk(i, j + 1) || unk(i + 1, j) || unk(i + 1, j + 1)) continue;
      const index = occ(i, j) + 4*occ(i, j + 1) + 2*occ(i + 1, j) + 8*occ(i + 1, j + 1);
      const seg = LUT[index];
      if (!seg) continue;
      // pos is (dx, drow); x grows with columns, y shrinks with rows.
      let a = [i + seg[0][1], j + seg[0][0]], b = [i + seg[1][1], j + seg[1][0]];
      // sort_vertices: x1 <= x2, then y1 <= y2.
      if (b[1] < a[1] || (b[1] === a[1] && b[0] > a[0])) [a, b] = [b, a];
      out.push([a, b]);
    }
  return out;
}

// LocatedGrid.xy for integer pixel indices of a Q×Q grid covering S×S metres.
export function pixelsToXY(segs, Q, S) {
  const c = S*(1/Q), oij = Q/2;
  const xy = ([i, j]) => {
    const pi = (i + 0.5) - oij, pj = (j + 0.5) - oij;
    return [(pi*0 + pj*c) + 0.0, (pi*-c + pj*0) + 0.0];
  };
  return segs.map(([a, b]) => [xy(a), xy(b)]);
}

const EPS = 2.220446049250313e-16, NORM_TOL2 = 1e-24, Y_TOL = 1e-4;

// One pass of _expand_overlapping_segbyseg over segs (flat Float64Array, 4 per segment).
function expandOverlapping(s, where) {
  const N = where.length;
  let numUpdated = 0;
  const update = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (!where[i]) continue;
    let ax_i = s[4*i], ay_i = s[4*i + 1], bx_i = s[4*i + 2], by_i = s[4*i + 3];
    if (bx_i < ax_i || (bx_i === ax_i && by_i < ay_i)) {
      [ax_i, bx_i] = [bx_i, ax_i];
      [ay_i, by_i] = [by_i, ay_i];
    }
    const vx = bx_i - ax_i, vy = by_i - ay_i;
    const norm2 = vx*vx + vy*vy;
    if (!(NORM_TOL2 < norm2)) throw new Error('zero-length segment in dedupe');
    const Mxx = vx/norm2, Mxy = vy/norm2, Myx = -Mxy, Myy = Mxx;
    let ax_i_ = 0.0, ay_i_ = 0.0, bx_i_ = 1.0, by_i_ = 0.0;
    update.fill(0);
    for (let j = 0; j < N; j++) {
      if (!where[j]) continue;
      let ax_j = s[4*j], ay_j = s[4*j + 1], bx_j = s[4*j + 2], by_j = s[4*j + 3];
      ax_j -= ax_i; ay_j -= ay_i;
      let ax_j_ = Mxx*ax_j + Mxy*ay_j;
      let ay_j_ = Myx*ax_j + Myy*ay_j;
      bx_j -= ax_i; by_j -= ay_i;
      let bx_j_ = Mxx*bx_j + Mxy*by_j;
      let by_j_ = Myx*bx_j + Myy*by_j;
      if (bx_j_ < ax_j_ || (bx_j_ === ax_j_ && by_j_ < ay_j_)) {
        [ax_j_, bx_j_] = [bx_j_, ax_j_];
        [ay_j_, by_j_] = [by_j_, ay_j_];
      }
      if (Y_TOL < Math.abs(ay_j_) || Y_TOL < Math.abs(by_j_)) continue;
      if (bx_i_ < ax_j_ || bx_j_ < ax_i_) continue;
      update[j] = 1;
      if (ax_j_ < ax_i_) ax_i_ = ax_j_;
      if (bx_i_ < bx_j_) bx_i_ = bx_j_;
    }
    const ax_n = vx*ax_i_ + -vy*ay_i_ + ax_i;
    const ay_n = vy*ax_i_ + vx*ay_i_ + ay_i;
    const bx_n = vx*bx_i_ + -vy*by_i_ + ax_i;
    const by_n = vy*bx_i_ + vx*by_i_ + ay_i;
    const changed = EPS < Math.abs(ax_i - ax_n) || EPS < Math.abs(ay_i - ay_n) ||
                    EPS < Math.abs(bx_i - bx_n) || EPS < Math.abs(by_i - by_n);
    for (let j = 0; j < N; j++)
      if (update[j]) {
        where[j] = 0;
        if (changed) numUpdated++;
      }
    where[i] = 1;
    if (changed) {
      s[4*i] = ax_n; s[4*i + 1] = ay_n; s[4*i + 2] = bx_n; s[4*i + 3] = by_n;
    }
  }
  return numUpdated;
}

const lexCompare = (a, b) => {
  for (let k = 0; k < 4; k++) {
    if (a[k] < b[k]) return -1;
    if (a[k] > b[k]) return 1;
  }
  return 0;
};

// floorist.polylines.dedupe
export function dedupe(segs) {
  let rows = segs.map(([[x0, y0], [x1, y1]]) => [x0, y0, x1, y1])
                 .filter(([x0, y0, x1, y1]) => NORM_TOL2 < (x1 - x0)**2 + (y1 - y0)**2);
  const N = rows.length;
  const s = new Float64Array(4*N);
  rows.forEach((r, i) => s.set(r, 4*i));
  const where = new Uint8Array(N).fill(1);
  for (let it = 0; ; it++) {
    if (expandOverlapping(s, where) === 0) break;
    if (it > N*N) throw new Error('dedupe did not converge');
  }
  rows = [];
  for (let i = 0; i < N; i++) if (where[i]) rows.push([s[4*i], s[4*i + 1], s[4*i + 2], s[4*i + 3]]);
  // np.unique(axis=0): sorted rows, without repeats.
  rows.sort(lexCompare);
  const out = [];
  for (const r of rows) if (!out.length || lexCompare(out[out.length - 1], r) !== 0) out.push(r);
  return out.map(([x0, y0, x1, y1]) => [[x0, y0], [x1, y1]]);
}

// unique_inplace in floorist/polylines/intersect.py: selection sort with
// deduplication of arr[0:n], in place; returns the new length.
function uniqueInplace(arr, n) {
  let iwrite = 0, xwrite = 0.0;
  for (let i = 0; i < n; i++) {
    const xi = arr[i];
    let imin = i, xmin = xi;
    for (let j = i + 1; j < n; j++) {
      const xj = arr[j];
      if (xj < xmin) { imin = j; xmin = xj; }
    }
    if (i === 0 || xwrite < xmin) {
      xwrite = xmin;
      arr[iwrite] = xmin;
      iwrite++;
    }
    arr[imin] = xi;
  }
  return iwrite;
}

const isclose = (a, b) => Math.abs(a - b) <= 1e-8 + 1e-5*Math.abs(b);

// floorist.polylines.split_along: split segs wherever segments in along cross.
export function splitAlong(segs, along) {
  if (!segs.length) return [];
  const m = along.length;
  const xInts = new Float64Array(m + 2);
  const out = [];
  for (const [[tx, ty], [bx, by]] of segs) {
    const xi = bx - tx, yi = by - ty;
    const norm = Math.sqrt(xi*xi + yi*yi);
    if (norm === 0) continue;
    const Rxx = xi/norm, Ryx = yi/norm, Rxy = -Ryx, Ryy = Rxx;
    const x1i_ = 0.0, x2i_ = norm;
    let numInt = 0;
    xInts[numInt++] = x1i_;
    for (const [[x1j, y1j], [x2j, y2j]] of along) {
      const x1j_ = (x1j - tx)*Rxx + (y1j - ty)*Ryx;
      const y1j_ = (x1j - tx)*Rxy + (y1j - ty)*Ryy;
      const x2j_ = (x2j - tx)*Rxx + (y2j - ty)*Ryx;
      const y2j_ = (x2j - tx)*Rxy + (y2j - ty)*Ryy;
      if (y1j_ === y2j_) continue;
      const sj = y1j_/(y1j_ - y2j_);
      if (!(0.0 <= sj && sj <= 1.0)) continue;
      const xjInt = x1j_ + sj*(x2j_ - x1j_);
      if (!(x1i_ < xjInt && xjInt < x2i_)) continue;
      xInts[numInt++] = xjInt;
    }
    xInts[numInt++] = x2i_;
    numInt = uniqueInplace(xInts, numInt);
    let prev = null;
    for (let j = 0; j < numInt; j++) {
      const xj_ = xInts[j];
      const v = [Rxx*xj_ + tx, Ryx*xj_ + ty];
      if (prev) prev[1] = v;
      if (j < numInt - 1) {
        prev = [v, null];
        out.push(prev);
      }
    }
  }
  return out.filter(([[x0, y0], [x1, y1]]) => !(isclose(x0, x1) && isclose(y0, y1)));
}

// numpy's default argsort for float64 (introsort, npysort/quicksort.cpp,
// aquicksort_), so that ties come out in the same order.
const less = (a, b) => a < b || (b !== b && a === a);

function aheapsort(v, a, off, n) {
  // a[off .. off+n-1], 1-based in the original.
  const A = (k) => a[off + k - 1];
  const set = (k, x) => { a[off + k - 1] = x; };
  let i, j, l, tmp;
  for (l = n >> 1; l > 0; --l) {
    tmp = A(l);
    for (i = l, j = l << 1; j <= n;) {
      if (j < n && less(v[A(j)], v[A(j + 1)])) j += 1;
      if (less(v[tmp], v[A(j)])) { set(i, A(j)); i = j; j += j; } else break;
    }
    set(i, tmp);
  }
  for (; n > 1;) {
    tmp = A(n); set(n, A(1)); n -= 1;
    for (i = 1, j = 2; j <= n;) {
      if (j < n && less(v[A(j)], v[A(j + 1)])) j++;
      if (less(v[tmp], v[A(j)])) { set(i, A(j)); i = j; j += j; } else break;
    }
    set(i, tmp);
  }
}

export function argsort(v) {
  const num = v.length;
  const t = Array.from({length: num}, (_, i) => i);
  if (num < 2) return t;
  const SMALL_QUICKSORT = 15;
  const swap = (x, y) => { const tmp = t[x]; t[x] = t[y]; t[y] = tmp; };
  let pl = 0, pr = num - 1;
  const stack = [], depthStack = [];
  let cdepth = 2*Math.floor(Math.log2(num));
  for (;;) {
    if (cdepth < 0) {
      aheapsort(v, t, pl, pr - pl + 1);
    } else {
      while (pr - pl > SMALL_QUICKSORT) {
        const pm = pl + ((pr - pl) >> 1);
        if (less(v[t[pm]], v[t[pl]])) swap(pm, pl);
        if (less(v[t[pr]], v[t[pm]])) swap(pr, pm);
        if (less(v[t[pm]], v[t[pl]])) swap(pm, pl);
        const vp = v[t[pm]];
        let pi = pl, pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do ++pi; while (less(v[t[pi]], vp));
          do --pj; while (less(vp, v[t[pj]]));
          if (pi >= pj) break;
          swap(pi, pj);
        }
        const pk = pr - 1;
        swap(pi, pk);
        if (pi - pl < pr - pi) {
          stack.push(pi + 1, pr);
          pr = pi - 1;
        } else {
          stack.push(pl, pi - 1);
          pl = pi + 1;
        }
        depthStack.push(--cdepth);
      }
      for (let pi = pl + 1; pi <= pr; ++pi) {
        const vi = t[pi], vp = v[vi];
        let pj = pi, pk = pi - 1;
        while (pj > pl && less(vp, v[t[pk]])) t[pj--] = t[pk--];
        t[pj] = vi;
      }
    }
    if (!stack.length) break;
    pr = stack.pop();
    pl = stack.pop();
    cdepth = depthStack.pop();
  }
  return t;
}

// sorted_segments(segs, (0, 0)): by distance from the origin to the nearest point of each segment.
export function distanceOrder(segs) {
  const dists = segs.map(([[x0, y0], [x1, y1]]) => {
    const vx = x1 - x0, vy = y1 - y0;
    let T = ((0 - x0)*vx + (0 - y0)*vy)/(vx*vx + vy*vy);
    if (T < 0.0) T = 0.0;
    if (1.0 < T) T = 1.0;
    const px = T*vx + x0, py = T*vy + y0;
    return Math.sqrt(px*px + py*py);
  });
  return argsort(dists).map((i) => segs[i]);
}

// unit_grid-based dicing grid lines come from config.json (dice_grid), as
// Python computes them.
export function visibleSegments(gridmap, {Q, S, dice_grid}) {
  let segs = pixelsToXY(marchPixels(gridmap, Q), Q, S);
  segs = dedupe(segs);
  segs = splitAlong(segs, dice_grid);
  segs = splitAlong(segs, segs);
  segs = distanceOrder(segs);
  return segs.map(([[x0, y0], [x1, y1]]) => [[Math.fround(x0), Math.fround(y0)], [Math.fround(x1), Math.fround(y1)]]);
}
