// node test/bench_sampling.mjs [ONNX_DIR]: decoding speed with top-p
// sampling in onnxruntime-node (CPU), and the share of it spent in the JS
// sampling step (FlooristModel.nextToken), on the golden test grids.
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-node';
import {visibleSegments} from '../js/visible.js';
import {FlooristModel, mulberry32} from '../js/model.js';

const here = path.dirname(new URL(import.meta.url).pathname);
const dir = process.argv[2] ?? path.join(here, '..', 'model');
const cfg = JSON.parse(fs.readFileSync(path.join(dir, 'config.json')));
const golden = JSON.parse(fs.readFileSync(path.join(here, 'golden_greedy.json')));
const model = await FlooristModel.load(ort, cfg, async (name) => path.join(dir, name));

let tokens = 0, total = 0, sampling = 0;
const nextToken = model.nextToken.bind(model);
model.nextToken = (...args) => {
  const t0 = performance.now();
  const tok = nextToken(...args);
  sampling += performance.now() - t0;
  return tok;
};
for (const s of golden.samples) {
  const g = Uint8Array.from(Buffer.from(s.gridmap, 'base64'));
  const cross = await model.encode(g, visibleSegments(g, cfg.model));
  const t0 = performance.now();
  const seq = await model.sample(cross, {topP: 0.8, random: mulberry32(1), maxNumSegments: 150});
  total += performance.now() - t0;
  tokens += seq.length - 1;
}
console.log(`${tokens} tokens: ${(1000*tokens/total).toFixed(1)} tokens/s, ` +
            `sampling step ${(sampling/tokens).toFixed(2)} ms/token (${(100*sampling/total).toFixed(0)} % of decoding)`);
