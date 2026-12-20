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

## Plan

1. **Canonical endpoint order** (data/annotation): nearer endpoint first, ties
   by vertex index. Removes the 0.32 bits/segment orientation cost and makes
   target sequences a function of the wall set. Needs regenerated (or
   re-annotated) data, so do it before generating the A/B dataset.
2. **A/B dataset:** ~20 training plans from training buildings, plus the test
   buildings (A0043001, A0043002, A0043004) held out; ship the split as lists
   of `.arrow` files. Seeded, canonical orientation.
3. **Vertex embedding A/B** on `flooral`: `flooral` (plain table),
   `flooral_vstruct` (row + column + radius + dicing phase + residual),
   `flooral_vfourier` (learned map of Fourier features + residual). Same
   steps on the M1 (~3,000 optimizer steps each); compare validation curves on
   held-out buildings, overall and split by first/second endpoint.
4. **2D rotary spatial encoding** (next arm): rotate queries and keys by each
   token's (x, y) — vertex positions for segment tokens, patch centres for
   image tokens — in self- and cross-attention, so attention depends on spatial
   offsets. Aimed at the expensive part: placing the next wall relative to
   what has been seen and to the grid evidence. Does not address endpoint
   pairing.
5. **Per-layer ablation** of the pretrained model, to confirm which layers carry
   weight.
6. **Full training** of whatever wins on a real GPU (Berzelius, or rented),
   after making the CUDA path fast (bf16 autocast, SDPA, `torch.compile`).
