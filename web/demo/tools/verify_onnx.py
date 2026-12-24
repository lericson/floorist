"""Compare an ONNX export (floorist.onnx_export) with the PyTorch model on test samples.

Usage: [MODEL=lericson/floorist] verify_onnx.py ONNX_DIR NUM_SAMPLES [ARROW...]

MODEL is the PyTorch model, a Hub repo id or a floorist.hub directory.

Teacher-forced, one decoder step per token as in the browser. Prints the
largest log-probability difference and the test loss of both."""

import os
import sys
import time

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import torch

from floorist.hub import from_pretrained
from floorist.onnx_export import context_tokens

onnx_dir, num = sys.argv[1], int(sys.argv[2])
paths = sys.argv[3:] or ['ds/test/A0043001_0510034691_Layout1.arrow', 'ds/test/A0043002_50057024.arrow']
model, cfg = from_pretrained(os.environ.get('MODEL', 'lericson/floorist'), device='cpu')
opts = ort.SessionOptions()
enc = ort.InferenceSession(f'{onnx_dir}/encoder.onnx', opts, providers=['CPUExecutionProvider'])
dec = ort.InferenceSession(f'{onnx_dir}/decoder.onnx', opts, providers=['CPUExecutionProvider'])
L = len(model.decoder.layers)
H, Dh = 8, model.embed_dim // 8
LOG2E = np.log2(np.e)

rows = []
for p in paths:
    t = pa.ipc.open_file(p).read_all()
    idx = np.linspace(0, t.num_rows - 1, num // len(paths)).astype(int)
    for i in idx:
        rows.append((np.array(t.column('gridmap_cells')[i].as_py(), np.uint8).reshape(1, 121, 121),
                     np.array(t.column('input_segments')[i].as_py(), np.float32).reshape(-1, 2, 2),
                     np.array(t.column('predict_segments')[i].as_py(), np.float32).reshape(-1, 2, 2)))

maxdiff, nll_pt, nll_ox, ntok, steps, step_time = 0.0, 0.0, 0.0, 0, 0, 0.0
for grid, ctx, tgt in rows:
    seq = model.target_segemb.sequences([torch.as_tensor(tgt)])[0]
    from floorist.types import Batch, Example
    ex = Example(context=Example.Modalities(image=torch.as_tensor(grid[0]), segments=torch.as_tensor(ctx),
                                            sequence=None))
    batch = Batch[torch.Tensor].from_examples([ex])
    with torch.no_grad():
        lp_pt = model.logits(batch.contexts, [seq[:-1]])[0, :len(seq) - 1].numpy()
    cross = enc.run(None, {'gridmap': grid, 'context_tokens': context_tokens(model, ctx)})
    past = [np.zeros((1, H, 0, Dh), np.float32) for _ in range(2*L)]
    lp_ox = []
    for pos, tok in enumerate(seq[:-1].tolist()):
        feeds = {'token': np.array([[tok]], np.int64), 'position': np.array([pos], np.int64)}
        feeds.update({f'past_{kv}_{l}': past[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        feeds.update({f'cross_{kv}_{l}': cross[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        t0 = time.perf_counter()
        out = dec.run(None, feeds)
        step_time += time.perf_counter() - t0; steps += 1
        logits, past = out[0][0], out[1:]
        lp_ox.append(logits - np.logaddexp.reduce(logits.astype(np.float64)))
    lp_ox = np.array(lp_ox)
    maxdiff = max(maxdiff, float(np.abs(lp_ox - lp_pt).max()))
    tg = seq[1:].numpy()
    nll_pt += -lp_pt[np.arange(len(tg)), tg].sum(); nll_ox += -lp_ox[np.arange(len(tg)), tg].sum(); ntok += len(tg)
print(f'{onnx_dir}: {len(rows)} samples, {ntok} tokens')
print(f'  max |log p| difference: {maxdiff:.2e}')
print(f'  loss PyTorch {nll_pt/ntok*LOG2E:.4f} bits, ONNX {nll_ox/ntok*LOG2E:.4f} bits')
print(f'  decoder step: {step_time/steps*1000:.1f} ms (onnxruntime CPU, Python)')
