# Research notes

Findings from analysing the pretrained Floorist model (`pretrained/base_model`,
key `8yJzIz`) and the code, and the plan for what to try next. Analysis
scripts are in `runs/analysis/` (not versioned).

## Findings

### Training cost

- On an Apple M1 (8-core GPU) the paper config trains at ~1.1 s per half batch
  (batch 3, `accumulate_steps=2`, i.e. ~2.2 s per optimizer step). One
  optimizer step is ~1.4 TFLOP; the M1 peaks around 2.6 TFLOPS, so we are at
  ~30 % utilisation. Backward is 2/3 of the time, the decoder most of forward.
- 4 hours from scratch reached 4.4 bits validation after 6,000 optimizer
  steps. That tracks the 2023 base run (7.9 bits at 2,400 steps); the paper
  model trained for millions of steps. From scratch to paper quality on the M1
  would take months, so: fine-tune from `--training.init_from`, or use a real GPU.
- bf16 autocast on MPS is 25 % slower, fp16 7 % faster. Batching the
  per-sample Python loops gained 1.5 %. The cost is the transformer itself.
- MPS memory: batch 6 peaks at ~8.5 GB, over a 16 GB Mac's ~10.7 GB GPU budget.
  Use the `small_gpu` training preset (batch 3, accumulation 2).

### What the model's parameters do

- ReZero gates are all clearly non-zero, growing with depth (decoder up to
  |0.51|, ViT up to |0.37|). Gate size alone does not prove usage; a per-layer
  ablation (zero a layer, measure test loss) would.
- The three vertex tables (input, context, output projection; 22.5 M of 77 M
  parameters) are used: 99.8 % of target and 96.6 % of context vertex tokens
  occur in data, rows moved far from init (norm ~1.4 vs ~0.26), and 270–300
  of 512 dimensions carry 90 % of the variance.
- The tables are spatially structured (`runs/analysis/vertex_embeddings.png`,
  principal components over the 121×121 vertex grid):
  - input embedding: fine concentric rings around the robot, i.e. a radial
    sinusoidal code of distance. Consistent with target segments being
    sorted by distance from the robot;
  - output projection: lattices with the 6-cell dicing period, where target
    vertices concentrate;
  - context embedding: noisier, with a radial falloff; context vertices are
    rarer (73.6 % occur 10+ times).
- Additive structure explains about half: row + column + radius + dicing
  phase embeddings (594 rows) give R² 0.58 (input), 0.52 (output), 0.33
  (context). Axis-aligned Fourier features up to K=32 give 0.50–0.60. So a
  structured embedding should be a prior plus a per-vertex residual, not a
  replacement.

### Where the loss goes

On 600 samples of a held-out test plan (A0043004/0510035341), pretrained
base model, 1.16 bits/token overall:

| Tokens | Loss (bits/token) |
|---|---|
| first endpoint of a segment | 1.78 |
| second endpoint | 0.54 |
| STOP | 0.35 |

- **The cost is in deciding where the next wall starts.** Given the first
  endpoint, the second is cheap.
- **Endpoint order within a segment is arbitrary in the data** (51 % nearer
  endpoint first; segments are sorted by distance, but not oriented). The
  model predicts the orientation well, preferring the true first endpoint
  91 % of the time, but still spends 0.32 bits per segment on it: 13.8 % of
  the loss. Canonical orientation would remove that and make the sequence a
  deterministic function of the wall set.
- **Dicing bounds every segment to one 6×6-vertex dicing cell** (max offset 6
  per axis in data; only 32 distinct offsets on an axis-aligned plan, (0, 6)
  and (6, 0) make up 45 %). But the model already knows: only 0.16 % of
  second-endpoint mass falls outside the cell, so masking would save 0.002
  bits. Not worth it.

### Architecture

- Floorist's decoder feed-forward reuses the cross-attention's `norm2`; `norm3`
  is dead. Fixed in the `flooral` model type; Floorist weights convert exactly
  (`python -m floorist.g2.to_flooral`, identical logits).
- The decoder normalises the residual stream itself before each sublayer
  (`tgt = norm(tgt)`), not only the sublayer input, and one ReZero gate scales
  all three sublayers of a layer.
- Target positions are only the segment index + which-endpoint embeddings;
  there is no positional encoding in attention, and spatial position is only
  implicit in the vertex token identity.

### Set-ness and ordering (discussion)

- Autoregression implies an order. A canonical order (a deterministic function
  of the set) gives an exact distribution over sets, so sorting by distance is
  sound; the open question is only which order is easiest to learn.
- Making a segment one token (symmetric embedding, no positions, random order)
  breaks input = output: the output needs a factorised or ~1.2 M-way (vertex ×
  offset) softmax, and a separate second-endpoint head gets less compute than a
  decoder step. Not pursued for now.
- Relative offset tokens for the second endpoint were rejected: downstream
  tokens should see both endpoints as absolute vertices.

## Results: vertex embedding A/B (2026-12-20/21, overnight on the M1)

Setup (`runs/ab/`, scripts `make_data.sh`, `sweep.sh`, `ab.sh`, `train.sh`; log
in `runs/ab/STATUS.md`):

- **Data:** 24 training plans, one per training building (seeded draw, list in
  `runs/ab/train_plans.txt`), at most 300 paths per plan
  (`--sampler.max_num_paths=300`): 224,672 samples. Validation on three
  plans from the held-out test buildings A0043001, A0043002 and A0043004:
  34,766 samples (100 batches of 3 per validation).
- **Model:** `flooral` (norm fix, canonical endpoints) with
  `vertex_embedding` = `table`, `structured` and `fourier`.
- **Training:** `trainings.short`: batch 3 × 2 accumulation (effective 6),
  4,000 optimizer steps, 200 warmup steps, cosine decay to 0.1×, AdamW.
  One run per arm, from scratch.
- **Learning rate sweep** (flooral, 300 optimizer steps, validation at step
  200): 1e-4 → 13.16 bits, 3e-4 → 12.36, 1e-3 → 9.60, 3e-3 → 8.13. Still
  improving at 3e-3; 2e-3 was used, since short sweeps favour higher rates
  than are best for longer runs. The paper's 1e-4 is far too low for short
  runs.

Validation loss on held-out buildings (bits/token):

| Optimizer step | `table` | `structured` | `fourier` |
|---|---|---|---|
| 500 | 7.04 | 5.41 | 4.84 |
| 1,000 | 6.24 | 4.86 | 4.50 |
| 2,000 | 5.51 | 4.28 | 4.00 |
| 3,000 | 5.07 | 3.91 | 3.70 |
| 3,750 (last validation) | **4.88** | **3.72** | **3.56** |
| accuracy at the end | 30.9 % | 37.4 % | 40.9 % |

- Both structured embeddings win clearly. `structured` reaches `table`'s
  final loss after ~1,000 optimizer steps, `fourier` after ~500, i.e. 4× and
  8× fewer steps. `fourier` stays ahead of `structured` throughout.
- The gap shrinks with training (table − fourier: 2.2 bits at step 500, 1.3 at
  the end), as expected if the plain table is learning the same structure
  slowly. Whether it closes completely at convergence is open.
- **Where the gain is** (`runs/analysis/orient_ab.py`, saved models from
  optimizer step 3,000, 300 samples of the A0043004 plan), bits/token:

  | Arm | Overall | First endpoint | Second endpoint | STOP |
  |---|---|---|---|---|
  | `table` | 5.24 | 7.67 | 2.84 | 2.14 |
  | `structured` | 4.06 | 5.60 | 2.53 | 2.00 |
  | `fourier` | 3.84 | 5.31 | 2.37 | 1.81 |

  Most of the gain (−2.4 bits) is on first endpoints, where the loss is.
- Caveats: one seed per arm; far from convergence (the pretrained Floorist
  is at ~1.1 bits on test data after millions of steps); the learning rate
  was picked on the `table` arm. The differences are large compared to step
  to step validation noise (~0.05–0.1 bits).
- Curves: `runs/ab/ab_curves.png`. Models (optimizer step 3,000, since
  weights are saved every 1,000 optimizer steps and not at the end):
  `runs/ab/<arm>/model.pt`.

## Plan

Done: canonical endpoint order (in `flooral`), the A/B dataset and the
vertex embedding A/B (above).

1. **Make `fourier` the default vertex embedding for new models**, and run
   the remaining A/B arms against `flooral_vfourier` as the new baseline.
2. **2D rotary spatial encoding** (next arm): rotate queries and keys by each
   token's (x, y) — vertex positions for segment tokens, patch centres for
   image tokens — in self- and cross-attention, so attention depends on spatial
   offsets. Aimed at the expensive part: placing the next wall relative to
   what has been seen and to the grid evidence. Does not address endpoint
   pairing.
3. **Save the final model** at the end of training (now only every
   `save_steps`), so analyses use the last weights.
4. **Per-layer ablation** of the pretrained model, to confirm which layers carry
   weight.
5. **Full training** of whatever wins on a real GPU (Berzelius, or rented),
   after making the CUDA path fast (bf16 autocast, SDPA, `torch.compile`).
