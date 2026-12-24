"""Greedy decoding with the PyTorch model, as a reference for the JS sampling loop.

Usage: make_golden_greedy.py MODEL_DIR OUT.json NUM_SAMPLES MAX_SEGMENTS [ARROW...]

Same masks as floorist.model.sample.sample, but argmax instead of multinomial."""

import base64
import json
import sys

import numpy as np
import pyarrow as pa
import torch

from floorist.model.tokenize import NUM_VERTICES_PER_SEGMENT, TOK_START, TOK_STOP
from floorist.hub import from_pretrained
from floorist.predict import visible_segments
from floorist.types import Batch, Example

model_dir, out, num, max_segs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
paths = sys.argv[5:]
model, cfg = from_pretrained(model_dir, device='cpu')
Q = cfg.dataset.Q


@torch.no_grad()
def greedy(gridmap, visible, min_num_segments=1):
    ex = Example(context=Example.Modalities(image=torch.as_tensor(gridmap), segments=torch.as_tensor(visible),
                                            sequence=None))
    contexts = model.encode_contexts(Batch[torch.Tensor].from_examples([ex]).contexts)
    model.decoder.reset_cache()
    seq = torch.tensor([[TOK_START]])
    while True:
        t = seq.shape[-1] - 1
        num_segs = t // NUM_VERTICES_PER_SEGMENT
        if max_segs <= num_segs:
            break
        probs = torch.softmax(model.logits(contexts, seq, start_at=t)[0, -1].float(), dim=-1)
        probs[TOK_START] = 0.0
        if t % NUM_VERTICES_PER_SEGMENT or num_segs < min_num_segments:
            probs[TOK_STOP] = 0.0
        tok = int(probs.argmax()) if probs.sum() >= 1e-9 else TOK_STOP
        seq = torch.concat((seq, torch.tensor([[tok]])), dim=-1)
        if tok == TOK_STOP:
            break
    toks = seq[0].tolist()
    return toks if toks[-1] == TOK_STOP else toks + [TOK_STOP]


samples = []
for p in paths:
    t = pa.ipc.open_file(p).read_all()
    for i in np.linspace(0, t.num_rows - 1, num // len(paths)).astype(int):
        g = np.array(t.column('gridmap_cells')[i].as_py(), np.uint8).reshape(Q, Q)
        vis = visible_segments(g, cfg)
        toks = greedy(g, vis)
        samples.append({'source': f'{p}:{i}', 'gridmap': base64.b64encode(g.tobytes()).decode(),
                        'tokens': toks, 'walls': model.target_segemb.decode(torch.tensor(toks)).tolist()})
        print(samples[-1]['source'], len(toks), 'tokens', flush=True)
with open(out, 'w') as f:
    json.dump({'max_num_segments': max_segs, 'samples': samples}, f)
