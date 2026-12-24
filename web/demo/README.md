# Floorist demo in the browser

A static version of the old Flask demo (`floorist.g2.web`, removed): drive a robot around a floor
plan with the arrow keys, and press Enter to predict the walls it has not seen.
Everything runs in the browser, with no server: the LIDAR simulation and
occupancy grid (as before), the wall segments visible in the grid, and the
model, through [onnxruntime-web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
(WebAssembly; `?ep=webgpu` tries WebGPU).

## Running it locally

```sh
python -m floorist.onnx_export web/demo/model     # from lericson/floorist; or --model-from DIR
web/demo/tools/fetch_ort.sh                       # optional: onnxruntime-web next to the page
cd web/demo && python -m http.server 8000     # then open http://localhost:8000/
```

The page loads onnxruntime-web (15 MB for WebAssembly, 30 MB with WebGPU)
from `vendor/onnxruntime-web/` if `tools/fetch_ort.sh` put it there, and from
jsdelivr otherwise. `REGISTRY=https://registry.npmmirror.com
web/demo/tools/fetch_ort.sh` downloads it from a mirror, which is much faster than
jsdelivr in China.

The page loads the model from `./model/` by default; `?model=URL` loads it from
elsewhere, such as `?model=https://huggingface.co/lericson/floorist/resolve/main/onnx/`
once the export is uploaded there. `?map=FILE.svg` picks the floor plan, and
`?ep=webgpu` tries WebGPU, and `?worker=0` runs the model on the page instead
of in a Web Worker.

## Files

- `index.html`, `app.js`, `lib.js`: the demo page, from the old `floorist/g2/static`
  (`index.html`, `appnew.js`, `lib.js`), with the server request replaced by
  in-browser prediction. The page draws each predicted wall as soon as both of
  its endpoints are sampled.
- `js/runner.js`: the model behind a message interface (load, predict;
  replies stream each wall). `js/worker.js` runs it in a Web Worker, so the page
  stays responsive while it decodes. If the worker fails to load the model
  within a minute, or with `?worker=0`, it runs on the page instead, yielding to
  the browser every 50 ms so walls still appear as they are sampled.
- `js/visible.js`: `floorist.predict.visible_segments` in JavaScript: marching
  squares, `dedupe`, `split_along` and the distance ordering, including numpy's
  argsort, so the segments and their order are exactly Python's.
- `js/model.js`: context tokens, the decoding loop of `floorist.model.sample`
  (top-p, temperature, the same token masks), and tokens back to segments.
- `model/` (not in git): `encoder.onnx`, `decoder.onnx` and `config.json`
  from `python -m floorist.onnx_export`.
- `test/`: `npm test` checks `topP` in `js/model.js` against a full-sort port
  of `top_p_logits` (`topp.test.mjs`), `js/visible.js` against Python on 36 test samples
  (`golden_visible.json`) and the whole JS pipeline, with greedy decoding in
  onnxruntime-node, against PyTorch's greedy tokens (`golden_greedy.json`).
  `tools/` makes the golden files and compares an export with PyTorch
  (`verify_onnx.py`). `node test/e2e.mjs [wasm|webgpu]` drives headless
  Firefox (puppeteer-core) through loading, moving and predicting, checks
  that walls appear while the prediction runs, and saves screenshots;
  `MEMORY=N` adds N rounds of moving and predicting, printing the browser's
  memory after each. `node test/bench_sampling.mjs` measures decoding with
  top-p sampling in onnxruntime-node and the time spent in the JS sampling step.

## The ONNX export

`encoder.onnx` takes the occupancy grid (uint8 codes) and the context tokens of
the visible segments, and returns each decoder layer's cross-attention keys and
values. `decoder.onnx` is one decoding step: a token, its position and the
self-attention cache in; next-token logits and the extended cache out.

Weights are stored as int8 with a scale per row by default (78 MB in all;
`--dtype fp16` gives 154 MB, `fp32` 307 MB). Computation is float32 either way:
onnxruntime turns the stored weights back into float32 when it loads the model.
On 100 test samples (37,334 tokens) the test loss of the int8 and fp16 exports
equals PyTorch's to four decimals (1.0472 bits/token).

## Speed

Headless Firefox 147 on an M1 Mac (`node test/e2e.mjs [wasm|webgpu]`):

| Backend | Model load | Decoding |
|---|---|---|
| WebAssembly (default), model in a worker | 6–11 s, once 214 s | 37 tokens/s over a 225-token prediction (23 before the faster top-p) |
| WebGPU (`?ep=webgpu`) | 175 s | 9 tokens/s (before the worker) |

WebGPU keeps the cross-attention keys and values and the self-attention cache on
the GPU between steps; headless Firefox's WebGPU may still not be representative
of a real browser. WebAssembly runs single-threaded unless the page is
cross-origin isolated (COOP/COEP headers), which GitHub Pages cannot set. For
comparison, onnxruntime-node on the CPU decodes 71 tokens/s with top-p sampling
(`test/bench_sampling.mjs`); the JS sampling step takes 0.8 ms of each token.
Top-p sorts only the logits within a margin of the largest one (the cut almost
always falls among them) instead of all 14,643, which used to take 13 ms per
token, half of decoding. The slow load was the
first session's creation fetching onnxruntime's WebAssembly binary from the CDN
with an empty cache; `tools/fetch_ort.sh` puts it next to the page.

## Third-party files

- `50057022.svg` (test set) and `50052753.svg` (training set): KTH floor plans
  (Aydemir et al., 2012), redistributed as part of the KTH floor plan dataset.
- `pixi-sound.js`: @pixi/sound v6.0.0, MIT licensed (see its header).
- Loaded from CDNs, pinned: pixi.js 8.1.0 (cdnjs, MIT; with a subresource
  integrity hash, which equals that of npm's `dist/pixi.js`) and
  onnxruntime-web 1.31.1 (jsdelivr, MIT) unless `vendor/onnxruntime-web/`
  exists. onnxruntime-web has no integrity check: the worker loads it with
  `import()`, and it fetches its own `.wasm`, neither of which can carry one.
- `bonk.mp3`: the sound of the robot hitting a wall.
