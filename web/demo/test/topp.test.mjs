// node test/topp.test.mjs: topP in js/model.js erases exactly what a full
// sort does (topPReference, the straightforward port of top_p_logits in
// floorist/model/sample.py), on random logits with ties, flat and peaked rows.
import {topP, mulberry32} from '../js/model.js';

function topPReference(logits, p) {
  const n = logits.length;
  const order = Array.from({length: n}, (_, i) => i).sort((a, b) => logits[b] - logits[a]);
  const max = logits[order[0]];
  let z = 0;
  for (let i = 0; i < n; i++) z += Math.exp(logits[i] - max);
  let cum = 0;
  for (const i of order) {
    const pi = Math.exp(logits[i] - max)/z;
    if (p < cum) logits[i] = -Infinity;
    cum += pi;
  }
  return logits;
}

const random = mulberry32(7);
let cases = 0, failures = 0;
for (const n of [1, 2, 3, 10, 1000, 14643]) {
  for (const scale of [0, 0.1, 1, 5, 30]) {
    for (const ties of [false, true]) {
      for (const p of [0, 0.1, 0.5, 0.8, 0.95, 0.999, 1]) {
        // Ties: logits rounded to a coarse grid, so many are exactly equal.
        const row = Float64Array.from({length: n}, () => {
          const v = scale*(random()*2 - 1)**3*4;
          return ties ? Math.round(v) : v;
        });
        const want = topPReference(Array.from(row), p);
        const got = Array.from(topP(Float64Array.from(row), p));
        cases++;
        if (got.some((v, i) => v !== want[i])) {
          failures++;
          console.log(`FAIL n=${n} scale=${scale} ties=${ties} p=${p}: ` +
                      `${got.filter(isFinite).length} kept vs ${want.filter(isFinite).length}`);
        }
      }
    }
  }
}
console.log(`${cases - failures}/${cases} top-p cases match the full sort`);
process.exit(failures ? 1 : 0);
