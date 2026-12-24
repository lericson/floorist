// node test/model.test.mjs [ONNX_DIR]: the JS pipeline (visible segments,
// encoder, cached greedy decoding) gives PyTorch's greedy tokens
// (golden_greedy.json). ONNX_DIR defaults to ../model, made with
//   python -m floorist.onnx_export web/demo/model
// Only an fp32 export (--dtype fp32) must match exactly; with weights stored
// as int8 or fp16, greedy decoding may take another branch at a near-tie, so
// the test then only requires most sequences to match.
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-node';
import {visibleSegments} from '../js/visible.js';
import {FlooristModel} from '../js/model.js';

const here = path.dirname(new URL(import.meta.url).pathname);
const dir = process.argv[2] ?? path.join(here, '..', 'model');
const cfg = JSON.parse(fs.readFileSync(path.join(dir, 'config.json')));
const golden = JSON.parse(fs.readFileSync(path.join(here, 'golden_greedy.json')));
const model = await FlooristModel.load(ort, cfg, async (name) => path.join(dir, name));

let failures = 0, steps = 0, stepTime = 0, encTime = 0;
for (const s of golden.samples) {
  const g = Uint8Array.from(Buffer.from(s.gridmap, 'base64'));
  const vis = visibleSegments(g, cfg.model);
  let t0 = performance.now();
  const cross = await model.encode(g, vis);
  encTime += performance.now() - t0;
  t0 = performance.now();
  const tokens = await model.sample(cross, {greedy: true, maxNumSegments: golden.max_num_segments});
  stepTime += performance.now() - t0;
  steps += tokens.length - 1;
  const k = tokens.findIndex((x, i) => x !== s.tokens[i]);
  const ok = tokens.length === s.tokens.length && k < 0;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${s.source}: ${tokens.length} tokens` +
              (ok ? '' : `, first difference at ${k}: ${tokens[k]} vs ${s.tokens[k]}`));
}
console.log(`${golden.samples.length - failures}/${golden.samples.length} token sequences match;` +
            ` encoder ${(encTime/golden.samples.length).toFixed(0)} ms, decoder step ${(stepTime/steps).toFixed(1)} ms (onnxruntime-node CPU)`);
const exact = (cfg.model.weights ?? 'fp32') === 'fp32';
if (!exact) console.log(`(weights stored as ${cfg.model.weights}: exact match not required)`);
process.exit(failures > (exact ? 0 : golden.samples.length/2) ? 1 : 0);
