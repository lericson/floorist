// node web/demo/test/visible.test.mjs: the JS visible segments match Python's (golden_visible.json).
import fs from 'node:fs';
import {marchPixels, pixelsToXY, dedupe, splitAlong, visibleSegments} from '../js/visible.js';

const golden = JSON.parse(fs.readFileSync(process.argv[2] ?? new URL('golden_visible.json', import.meta.url)));
const {Q, S, dice_grid} = golden;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
let failures = 0;
for (const s of golden.samples) {
  const g = Uint8Array.from(Buffer.from(s.gridmap, 'base64'));
  const st = s.stages;
  const stages = {};
  stages.march_ij = marchPixels(g, Q);
  stages.dedupe = dedupe(pixelsToXY(stages.march_ij, Q, S));
  stages.dice = splitAlong(stages.dedupe, dice_grid);
  stages.self = splitAlong(stages.dice, stages.dice);
  const vis = visibleSegments(g, golden);
  const bad = Object.keys(stages).filter((k) => !same(stages[k], st[k]));
  if (bad.length || !same(vis, s.visible)) {
    failures++;
    const k = bad[0] ?? 'visible';
    const [mine, theirs] = k === 'visible' ? [vis, s.visible] : [stages[k], st[k]];
    const i = mine.findIndex((x, i) => !same(x, theirs[i]));
    console.log(`FAIL ${s.source}: first differing stage ${k} (${mine.length} vs ${theirs.length} segments),` +
                ` first difference at ${i}: ${JSON.stringify(mine[i])} vs ${JSON.stringify(theirs[i])}`);
  }
}
console.log(`${golden.samples.length - failures}/${golden.samples.length} samples match`);
process.exit(failures ? 1 : 0);
