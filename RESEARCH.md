# Research notes

Findings from analysing the pretrained Floorist model (`pretrained/base_model`,
key `8yJzIz`) and the code, and the plan for what to try next. Analysis
scripts are in `runs/analysis/` (not versioned).

The experiments below ran on the code at the `pre_restructure` tag, where
Flooral was a set of flags on the floorist model type (`vertex_embedding`,
`canonical_endpoints`, `canonical_order`, `mask_memory`, `decoder.layer`,
`decoder.rope2d`) and modules lived under `floorist/g2/`. Now `floorist/` is
the paper's model only, and `flooral/` is one fixed definition: the
canonical order, Fourier vertex embeddings with the residual, the pre-norm
decoder and the memory mask, without RoPE. The structured vertex table, RoPE
and `to_flooral` (converting Floorist weights) were dropped; the
`pre_restructure` tag has them. `floorist.g2.evaluate` is now
`floorist.evaluate` (`flooral.evaluate` for flooral models).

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
  |0.51|, ViT up to |0.37|). The per-layer ablation below confirms that every
  layer is used.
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

On 600 samples of A0043004/0510035341, pretrained base model, 1.16
bits/token overall. Caveat (found 2026-12-23): this plan is not fully held
out for the pretrained model; part of it was in its training set (see
`TODO.md`). The per-layer ablation below uses the same plan. Flooral never
trained on it.

| Tokens | Loss (bits/token) |
|---|---|
| first endpoint of a segment | 1.78 |
| second endpoint | 0.54 |
| STOP | 0.35 |

- **The cost is in deciding where the next wall starts.** Given the first
  endpoint, the second is cheap.
- **Endpoint order within a segment is lexicographic in the data, but random in
  training.** Endpoints are sorted by (x, y): 100 % of input segments and
  84 % of targets (dedupe and splitting reverse some); nearer-first holds for
  only ~50 %. But the training jitter (`g2/jitter.py`, the 8 symmetries of
  the square) rotates and flips segments without re-sorting their endpoints,
  so each sample's order follows one of 8 lexicographic rules, and the model
  cannot tell which. The model still picks the true first endpoint 91 % of
  the time, but spends 0.32 bits per segment on orientation: 13.8 % of the
  loss. Canonical endpoints (nearer first, applied at tokenization after
  jitter and unchanged by the symmetries) remove this in flooral;
  re-sorting lexicographically after jitter would have fixed Floorist too.
- **Dicing bounds every segment to one 6×6-vertex dicing cell** (max offset 6
  per axis in data; only 32 distinct offsets on an axis-aligned plan, (0, 6)
  and (6, 0) make up 45 %). But the model already knows: only 0.16 % of
  second-endpoint mass falls outside the cell, so masking would save 0.002
  bits. Not worth it.

### Per-layer ablation (2026-12-22)

`runs/analysis/ablate.py`: pretrained base model, 300 samples of the held-out
plan A0043004/0510035341, one residual branch replaced by zero at a time
(output in `runs/analysis/ablate.txt` and `ablate_all.txt`). Baseline 1.158
bits/token, 81.1 %. Increase in loss (bits/token):

| Decoder layer (gate) | whole layer | self-attention | cross-attention | feed-forward |
|---|---|---|---|---|
| 0 (−0.08) | +0.48 | +0.16 | +0.01 | +0.06 |
| 1 (−0.10) | +0.73 | +0.51 | +0.05 | +0.04 |
| 2 (+0.13) | +0.65 | +0.88 | +0.06 | +0.05 |
| 3 (−0.23) | +0.59 | +0.34 | +0.03 | +0.11 |
| 4 (−0.24) | +0.78 | +0.28 | +0.05 | +0.23 |
| 5 (−0.51) | **+6.24** | +2.34 | +0.22 | +1.04 |
| all six | | | +0.95 | +5.67 |

| ViT layer | attention | feed-forward |
|---|---|---|
| 0 | −0.00 | +0.21 |
| 1 | +0.53 | +0.11 |
| 2 | +0.02 | +0.25 |
| all three, both | +1.03 | |

- **Every decoder layer carries weight**: removing any one costs 0.5–0.8
  bits, 40–70 % on top of the baseline's 1.16. There is no dead layer to prune.
  The gates do not predict this: layer 0's gate is 0.08, yet removing it costs
  0.48 bits.
- **The last layer is critical** (+6.2 bits, accuracy 17 %). It is the only
  one that feeds the output projection directly, and it has the largest gate.
- **Self-attention is the main work in every layer.** Cross-attention costs
  little in any single layer (0.01–0.06, 0.22 in the last), but all six
  together cost 0.95 bits: the model reads the map and context segments
  redundantly, in several layers. Feed-forward is similar: small per layer
  except the last, catastrophic all at once (+5.7).
- Effects are not additive: in layer 2, removing only self-attention (+0.88)
  hurts more than removing the whole layer (+0.65). The RZTX layer normalises
  the residual stream after each sublayer, so removing one sublayer shifts
  what the later ones see.
- **The image encoder is used**: zeroing all ViT blocks (leaving patch and
  position embeddings) costs 1.03 bits. Its first attention block does
  nothing (−0.003); the second carries most of the attention's value (+0.53).
  For comparison, the paper's retrained "no image encoder" model (exp_2a) is
  only 0.27 bits worse, so a model trained without the map compensates for
  much of it.
- Zero-ablation measures how much the model relies on a branch as trained,
  not how much a smaller model would lose; both differ from retraining.

### Architecture

- Floorist's decoder feed-forward reuses the cross-attention's `norm2`; `norm3`
  is dead. Fixed in the `flooral` model type; Floorist weights convert exactly
  (`python -m floorist.g2.to_flooral` at `pre_restructure`, identical logits).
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
- Seen in the streaming demo (2026-12-23): distance order plus the 6-cell
  dicing makes the model emit short "linelets" ring by ring in a spiral
  outward from the robot, not walls one at a time. Every long wall is many
  dice-sized pieces placed at different times. Smarter orders (following each
  wall) were tried before and rejected: the smarter the order, the more the
  network has to work out just to emit segments in it, while distance order
  is a local rule (the nearest segment not yet emitted). What remains worth
  trying is the same distance order with coarser or no dicing: the order rule
  is unchanged and sequences get shorter, but the second endpoint gets
  harder. Dicing bounds it to the first endpoint's tile, which is why it is
  cheap now (0.54 bits vs 1.78 for the first).

### Exposure bias, random order and set prediction (discussion, 2026-12-24)

- **Distance order narrows the training prefixes.** Every training prefix is
  "all segments nearer than some radius, complete". When sampling emits a
  farther segment while a nearer one is missing, or a phantom wall, the
  prefix has a hole never seen in training, and nothing teaches the model to
  recover (exposure bias).
- **Random target order** (reshuffled each time an example is seen) covers
  arbitrary prefixes, but each step must spread mass over all remaining
  segments: per-token loss goes up by roughly the order's entropy, without the
  walls being predicted any worse.
- **Hungarian matching is for parallel set prediction** (DETR); its
  autoregressive analogue is a set-valued next-token loss,
  −log Σ_{s remaining} p(s). The model then picks its own order and is never
  penalised for which wall it names next. With random-order prefixes this is
  order-agnostic set generation. 2023 had a `matching` option ('optimal' with
  a Hungarian cost map, 'diagonal'); it was unused and removed in the
  release cleanup (still in `traj` on `floorist-old`).
- **Comparisons across these need a set-level metric** (information-gain error,
  or the likelihood of the whole wall set): bits per token change meaning.
- **Cheapest first test:** distance order with noise on the sort keys in
  training, so prefixes sometimes have holes.
- **Set prediction (DETR/MapTR-style query objects)** is viable: MapTR predicts
  vectorised map polylines with learned queries and Hungarian matching. Gains:
  no exposure bias, one forward pass (fast demo), no order to learn. Costs:
  - it gives per-query marginals (a wall and an existence probability), not
    coherent joint samples: "the corridor turns left or right" becomes two
    half-confident walls instead of two clean alternatives. Fine if
    information gain only needs marginals; worse for sampling layouts;
  - one-shot coordination between queries trains slowly (DETR ~500 epochs;
    DN-DETR/DINO denoising and deformable attention help a lot), far more
    than an M1 allows;
  - a fixed query count, and regressed polyline coordinates instead of vertex
    tokens: a different model end to end.
  Autoregression avoids one-shotting the prediction, which was the reason for
  choosing it; keep it as the main model and attack exposure bias inside it.

### Ideas from MapTR for the autoregressive model

1. **Denoising prefixes** (from DN-DETR/MapTR training): corrupt the prefix during
   training by dropping, jittering or inserting segments, and keep the target
   as the true remaining set. This is the autoregressive form of denoising
   queries, and it attacks exposure bias directly.
2. **Permutation-equivalent endpoints** in the loss instead of a canonical rule:
   the first endpoint's target is either end, −log(p(a) + p(b)), and the
   second is then determined. The model picks the orientation it finds easy;
   canonical endpoints impose one.
3. **Walls as polylines, not diced pieces:** MapTR predicts each element as a
   polyline with a fixed number of points. A wall would become a few tokens
   (start, end, or a short polyline) instead of many dice-sized pieces, which
   also removes the spiral of linelets and shortens sequences. Dicing's cheap
   second endpoint is lost; check the cost.
4. **Hierarchy:** MapTR's instance queries plus point queries. The
   autoregressive version: a token that commits to "a wall near here"
   (coarse), then its exact points (fine). Close to first endpoint then
   second, but with a coarse step.
5. **Deep supervision:** DETR and MapTR put the loss on every decoder layer.
   Cheap to add (shared projection on each layer's output). It may speed up
   training, and the ablation shows the earlier layers already do real work.
6. **Local cross-attention around the current point** (MapTR's deformable
   attention on bird's-eye-view features): attend mostly to image patches
   near the previous vertex. Cheaper, and a stronger spatial prior than 2D
   RoPE was.
7. **A direction term:** MapTR adds an edge-direction loss. Here, an auxiliary
   head regressing the segment's continuous direction or length could
   sharpen the second endpoint.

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

## Results: decoder, RoPE and vertex feature A/B (2026-12-21, on the M1)

Same data and recipe as the first A/B (24 training buildings, held-out
validation, `trainings.short`, 4,000 optimizer steps), plus gradient clipping
at 1.0. Runs in `runs/ab2/`, log in `runs/ab2/STATUS.md`, curves in
`runs/ab2/ab2_curves.png`. All arms are `flooral` (canonical endpoints,
Fourier vertex embeddings) unless noted.

Validation loss on held-out buildings (bits/token) by optimizer step:

| Run | 500 | 1,000 | 2,000 | 3,000 | 3,750 | accuracy |
|---|---|---|---|---|---|---|
| A/B 1 table, rztx, lr 2e-3, no clip | 7.04 | 6.24 | 5.51 | 5.07 | 4.88 | 30.9 % |
| A/B 1 fourier, rztx, lr 2e-3, no clip | 4.84 | 4.50 | 4.00 | 3.70 | 3.56 | 40.9 % |
| fourier, rztx, lr 2e-3 | 4.89 | 4.47 | 4.17 | 3.90 | 3.63 | 39.0 % |
| fourier, prenorm, lr 2e-3 | 4.94 | 4.52 | 4.02 | 3.61 | 3.39 | 42.9 % |
| prenorm, no vertex residual, lr 2e-3 | 4.97 | 4.57 | 4.06 | 3.66 | 3.49 | 42.9 % |
| prenorm, no radius features, lr 2e-3 | 6.27 | 5.78 | 4.87 | 4.25 | 4.02 | 38.2 % |
| fourier, prenorm, lr 1e-3 | 4.77 | 4.22 | 3.54 | 3.08 | 2.94 | 51.7 % |
| **fourier, prenorm, lr 5e-4** (2026-12-22) | 4.82 | 4.11 | 3.25 | 2.97 | **2.85** | **53.2 %** |
| fourier, prenorm + RoPE, lr 1e-3 | 4.53 | 4.00 | 3.52 | 3.19 | 3.04 | 51.5 % |

Findings:

- **The pre-norm decoder beats Floorist's RZTX layer**: 3.39 vs 3.63 bits with
  everything else equal (both clipped). Without clipping it diverged at lr
  2e-3 (`flooral_noclip_diverged`, training loss 4.7 → 10.4 around step 500);
  with clipping it trains, and at **lr 1e-3 it reaches 2.94 bits**, the best
  result so far, from 4.88 for the first A/B's plain baseline.
- **The learning rate sweep from the first A/B does not carry over**: RZTX
  liked 2e-3, the pre-norm decoder does much better at 1e-3 (2.94 vs 3.39).
  `trainings.short` now uses 1e-3 and clipping at 1.0.
- **2D RoPE did not help.** At lr 2e-3 it diverged even with clipping
  (`flooral_rope_unstable_lr2e-3`). At 1e-3 it learns faster early (4.00 vs
  4.22 at step 1,000) but finishes worse (3.04 vs 2.94). The vertex tokens
  and Fourier embeddings already carry absolute position, so relative
  rotations may mostly add a second, competing position code. Not worth
  keeping in this form; if revisited, try it only in cross-attention, or with
  QK-norm for stability.
- **The radius features matter a lot**: removing them costs 0.63 bits at the
  end (4.02 vs 3.39) and much more early. Distance from the robot is the main
  structure in the vertex embeddings, consistent with the distance ordering.
- **The per-vertex residual helps a little**: without it, 3.49 vs 3.39 bits,
  with 22.5 M fewer parameters (54.7 M vs 77.2 M). A good trade if size
  matters.
- Clipping slightly hurt the RZTX decoder (3.63 vs 3.56, one run each, so
  possibly noise).
- Caveats as before: one seed per arm, far from convergence, M1-sized runs.

Follow-up (2026-12-22): **lr 5e-4 beats 1e-3**, 2.85 vs 2.94 bits (53.2 vs
51.7 %). The two are even at step 500; from step 1,000 on, 5e-4 leads by
0.1–0.3 bits, more than the validation noise. `trainings.short` now uses
5e-4. Whether lower still (2.5e-4) is better is open; the trend from 2e-3 to
5e-4 suggests the optimum is near, and longer runs tend to prefer lower peaks.

## Flooral vs the 2023 Floorist training run

The base model's validation curve survives only as an SVG plot in
`notebooks/Loss_Curves.ipynb` (the run directory is lost); digitised from the
plot's axes. That run used batch 6, no accumulation, constant lr 1e-4, the full
training set and `andy`'s test set, so this compares the recipe as a whole
(architecture, embeddings, learning rate, schedule), not the architecture
alone. Examples seen are batches × batch size, so 3 × 2 accumulation counts
the same as 6 × 1.

| Flooral (lr 5e-4) | after | Floorist 2023 reaches it after | ratio |
|---|---|---|---|
| 4.82 bits | 3,000 examples | 94,000 | 31× |
| 3.81 bits | 7,500 | 180,000 | 24× |
| 3.25 bits | 12,000 | 227,000 | 19× |
| 2.97 bits | 16,500 | 259,000 | 16× |
| 2.85 bits | 22,500 | 270,000 | 12× |

Floorist 2023 reached its final 1.17 bits after 4.8 M examples (~800 k steps).

- Flooral gets there 12–31× sooner, but the ratio shrinks steadily, so most of
  it is probably the much higher learning rate early on and cannot be
  extrapolated to the end.
- On the M1 a run sees ~2.5 examples/s, so 4.8 M examples is ~22 days.
  Training to the paper's loss from scratch is not realistic on this machine,
  even at a several-fold speedup; it needs a GPU.

## Overnight run on the release split (2026-12-23/24, on the M1)

`runs/night/flooral_mask`: `flooral` with `mask_memory` (padding masked out of
cross-attention, STOP embedded with the segment count), `trainings.overnight`
(15,000 optimizer steps, batch 3 × 2, lr 3e-4, 500 warmup steps, cosine to
0.1×, clipping 1.0), on all 156 training plans at 50 paths each (286,139
samples, `ds/train`), validated on the released test set (`ds/test`, 100
batches). 9.5 h, 90,000 examples seen.

| Examples seen | 6 k | 12 k | 24 k | 36 k | 48 k | 60 k | 72 k | 84 k |
|---|---|---|---|---|---|---|---|---|
| Validation (bits/token) | 4.42 | 3.45 | 2.76 | 2.36 | 2.10 | 1.91 | 1.80 | 1.73 |
| Accuracy | 30.8 % | 42.8 % | 54.0 % | 60.5 % | 65.0 % | 68.1 % | 69.6 % | 71.0 % |

Full released test set (`floorist.g2.evaluate`, 15,873 samples): **1.734
bits/token, 70.7 %**, against the pretrained Floorist's 1.116 bits, 82.1 %
(4.8 M examples, ~800 k steps).

- Better than every A/B run (best 2.85 bits after 22,500 examples on 24 plans),
  and still improving at the end (−0.04 bits per 6,000 examples while the
  learning rate had decayed to its floor), so longer training would help.
- The 2023 run's validation curve (digitised, `andy` test set, so only
  roughly comparable) was at ~4.7 bits after 100 k examples; this run is at
  1.73 after 90 k.
- Model: `runs/night/flooral_mask/model.pt` (not published).

**Control: the same run with `mask_memory` off** (`runs/night/flooral_nomask`,
2026-12-24; crashed once with MPS out-of-memory at batch 20,800 while the
demo ran in Firefox, resumed from batch 20,000):

| Examples seen | 6 k | 18 k | 36 k | 48 k | 54 k | 60 k | 72 k | 84 k | full test set |
|---|---|---|---|---|---|---|---|---|---|
| mask on (bits) | 4.42 | 3.01 | 2.36 | 2.10 | 1.99 | 1.91 | 1.80 | 1.72 | **1.734**, 70.7 % |
| mask off (bits) | 4.33 | 2.98 | 2.43 | 2.22 | 2.09 | 1.96 | 1.80 | 1.75 | **1.735**, 71.1 % |

- **No measurable effect at the end**: 1.734 vs 1.735 bits. The masked run
  was ahead by up to 0.12 bits mid-run (48–54 k examples), and the gap closed
  as the learning rate decayed. That is within what one seed per arm can
  tell apart.
- Keep `mask_memory` on for flooral: it costs nothing, removes the
  count-dependent attention sink, and makes the context's STOP carry the
  segment count. But it is not a source of gains.

## Canonical segment order (2026-12-24)

The data's distance order is computed in the original frame before
quantization. On the vertex grid, 19.4 % of adjacent target pairs are at equal
distance (dicing makes many equidistant pieces), and their order comes from
sub-cell positions the model never sees, so it has to guess at a fifth of
segment boundaries. `model.canonical_order` re-sorts each set when tokenizing,
with one rule for vertices, key = (squared radius, row-major index), the
index ordering (i, j) lexicographically: endpoints by key, segments
lexicographically by their endpoints' keys, so first endpoints come in
nondecreasing key order. On the test data this is the same order as sorting
by the closest point on each segment: for 100 % of segments the closest point
is an endpoint, since dicing cuts walls on a 6-cell grid through the robot's
cell (60 = 6·10), exactly at the foot of the perpendicular. It reorders 95 %
of test sequences and moves 12.6 % of tokens; it costs 0.6 ms per batch of 6
on CPU (a training step is ~1 s). It is part of the `flooral` definition since
the restructuring.

**Trained** (`runs/night/flooral_corder`, 2026-12-24, the overnight recipe with
the mask on, otherwise identical to `flooral_mask`; 8.6 h):

| Examples seen | 6 k | 18 k | 36 k | 48 k | 54 k | 60 k | 72 k | 84 k | full test set |
|---|---|---|---|---|---|---|---|---|---|
| data order (`flooral_mask`) | 4.42 | 3.01 | 2.36 | 2.10 | 1.99 | 1.91 | 1.80 | 1.72 | 1.734 bits, 70.7 % |
| canonical order | 4.28 | 2.76 | 2.11 | 1.81 | 1.70 | 1.64 | 1.54 | 1.52 | **1.497 bits, 77.1 %** |

- **Canonical order is 0.24 bits/token better on the full test set, and 6.4
  points more accurate,** ahead from the first validation on and by about
  0.25–0.3 bits through most of the run. The largest single gain so far.
- The losses are comparable: both are the likelihood of the same wall set
  serialized by a deterministic rule. The data's rule breaks ties by sub-cell
  positions the model cannot see, so part of what canonical order removes is
  order entropy the model could never learn; the accuracy gain suggests the
  walls also get easier to predict.
- Evaluated twice: with the pre-restructure code (`floorist.g2.evaluate
  --model.canonical_order=true`) and with the new `flooral.evaluate`;
  identical to 4 decimals.
- Still 0.38 bits from the pretrained Floorist's 1.116 after ~2 % of its
  training examples, and still improving at the end.

## Spiral order (2026-12-25)

The radial key above still hops across the robot: segments at nearly the same
distance are usually on opposite sides, so consecutive first endpoints were 36
cells apart on average (median 27). Flooral's vertex key is now the vertex's
rank along a square spiral out from the robot (ring max(|u|, |v|), each ring
walked counter-clockwise from +u; `flooral.tokenize.spiral_rank`), which
halves that: mean 18 cells, median 6 (one dicing tile), with 56 % of steps
within 6 cells against 28 %. Same rule otherwise: endpoints by key, segments by
their endpoints' keys. `runs/night/spiral_order.html` draws both orders on a
test sample and over the grid.

**Trained** (`runs/night/flooral_spiral`, commit 85f8acb, the same recipe and
data as `flooral_corder`; 10.7 h):

| Examples seen | 6 k | 18 k | 36 k | 48 k | 54 k | 60 k | 72 k | 84 k | full test set |
|---|---|---|---|---|---|---|---|---|---|
| radial order (`flooral_corder`) | 4.28 | 2.76 | 2.11 | 1.81 | 1.70 | 1.64 | 1.54 | 1.52 | 1.497 bits, 77.1 % |
| spiral order | 3.87 | 2.67 | 1.87 | 1.65 | 1.62 | 1.48 | 1.40 | 1.37 | **1.348 bits, 79.3 %** |

- **The spiral is 0.15 bits/token better on the full test set** (2.2 points of
  accuracy), ahead at every validation but one early one (12 k examples: 3.20
  vs 3.13); together with canonical order, 0.39
  bits better than the data's order (1.734).
- Unlike the radial run, this gain is not order entropy removed: both orders are
  deterministic functions of the wall set. The spiral is simply easier to
  continue, since the next segment is usually next to the last one.
- Now 0.23 bits from the pretrained Floorist's 1.116, after ~2 % of its
  training examples, and still improving at the end.
- The run took 10.7 h against the radial run's 8.6 h for the same steps;
  the order costs nothing per step (a table lookup), and the slowdown was not
  investigated.

**Continued to 60,000 batches** (`runs/night/flooral_spiral_60k`, 2026-12-26;
`--training.resume` from the 30k run with `--training.training_steps=60000`,
13.8 h). The cosine schedule is recomputed over the new length, so the rate
jumped from 3e-5 back to 1.65e-4 (a warm restart) and decayed to 3e-5 again:

| Examples seen | 90 k (30k end) | 96 k | 108 k | 120 k | 132 k | 144 k | 156 k | 174 k | full test set |
|---|---|---|---|---|---|---|---|---|---|
| validation bits | 1.36 | 1.42 | 1.33 | 1.32 | 1.26 | 1.21 | 1.19 | 1.20 | **1.191 bits, 81.5 %** |

- **0.16 bits/token better than at 30k** on the full test set (1.348 → 1.191),
  2.2 points of accuracy (79.3 → 81.5 %).
- The restart cost one bad validation (1.42 at 96 k examples) and was back
  below the 30k model's 1.36 by 108 k (6,000 batches after it).
- Now 0.08 bits from the pretrained Floorist (1.116 bits, 82.1 %), and 0.6
  points of accuracy, after ~4 % of its training examples. Validation was
  flat over the last 6,000 batches (1.19–1.20) as the rate reached its floor.
- Samples are not Floorist-quality yet, by eye: they still put walls in space the
  robot saw as free, which the per-token loss barely registers.

**Continued to 120,000 batches** (`runs/night/flooral_spiral_120k`, 2026-12-26/27;
resumed from the 60k model with `--training.training_steps=120000`, 16.3 h).
Another warm restart: the rate went from 3e-5 to 1.66e-4 and decayed to 3e-5
again.

| Examples seen | 180 k (60k end) | 186 k | 210 k | 240 k | 270 k | 300 k | 330 k | 354 k | full test set |
|---|---|---|---|---|---|---|---|---|---|
| validation bits | 1.18 | 1.26 | 1.25 | 1.19 | 1.11 | 1.09 | 1.05 | 1.04 | **1.057 bits, 83.3 %** |

- **Better than the pretrained Floorist on the test set**, by its own measure:
  1.057 against 1.116 bits/token and 83.3 against 82.1 % accuracy, after
  ~8 % of its training examples; 0.13 bits better than at 60k.
- This restart took longer to recover: validation was back below the 60k
  model's level after ~18,000 batches (at 78k), against ~6,000 last time.
- Still improving at the end (1.05 → 1.04 over the last 8,000 batches).
- **But the samples look much worse than Floorist's** (the user, by eye):
  lower loss does not give better floor plans. See "Sample quality" below.

## Sample quality: Flooral ignores the occupancy grid (2026-12-27)

The 120k spiral model beats the pretrained Floorist on test loss (1.057
against 1.116 bits/token), but its samples look much worse: walls through
space the robot saw as free. Scripts and outputs in
`runs/night/sample_quality/`; the side-by-side page is
`runs/night/sample_quality/samples.html`.

**Not the sampler.** Flooral samples with its key/value cache, which the loss
never exercises; but the cached log-probabilities match a full uncached pass
to 3e-5 (`check_cache.py`). Both models use the same sampler and settings
(top-p 0.8).

**Measured on samples** (`sample_metrics.py`: 60 test contexts × 3 samples,
the same contexts for every model; precision and recall of sampled against
true unseen walls within two grid cells):

| | Floorist | Flooral 30k | 60k | 120k |
|---|---|---|---|---|
| sampled wall length in seen-free cells (true walls: 2.3 %) | **3.8 %** | 16.4 % | 16.2 % | 14.2 % |
| precision | **64.9 %** | 38.2 % | 43.2 % | 46.0 % |
| recall | **48.0 %** | 29.2 % | 32.4 % | 32.9 % |

Flooral puts four times as much wall in free space, and 90,000 more batches
(test loss 1.35 → 1.06) barely change that. Floorist finds Flooral's samples
very unlikely (7.7 bits/token), while Flooral finds Floorist's about as likely
as its own (0.92 against 0.71; `free_running.py`).

**Cause: Flooral does not use the grid** (`grid_reliance.py`, 800 test
examples, teacher-forced bits/token of the true walls):

| | real grid | grid blanked (all unknown) | visible walls removed |
|---|---|---|---|
| Floorist | 1.119 | 1.981 (+0.86) | 1.136 (+0.02) |
| Flooral 30k | 1.353 | 1.356 (+0.003) | 1.822 (+0.47) |
| Flooral 120k | 1.060 | 1.067 (+0.007) | 1.640 (+0.58) |

The two models solve the task from opposite inputs: Floorist from the grid,
ignoring the visible walls; Flooral from the visible walls, ignoring the grid.
The visible walls are extracted from the grid, so for the loss the grid adds
little beyond them, except where the robot saw free space, i.e. where walls
are *not*. That is a small share of the loss but exactly what keeps samples
out of free space.

- The image does reach Flooral's decoder: its image tokens change with the
  grid (62 % relative difference, real against blank), and 8–42 % of the
  cross-attention goes to them, but the loss gradient per image token is 10×
  smaller than per segment token (Floorist: the reverse).
- **Flooral's ViT never trained**: its ReZero gates are still ~0 (|α| ≤ 0.002)
  at 30k and 120k, against −0.02 to −0.37 in Floorist. With α ≈ 0 the ViT
  layers are skipped and only the linear patch embedding carries the image;
  their own weights get gradients scaled by α and random-walk under Adam.
- By token position, Flooral 120k is worse than Floorist on the first ~100
  tokens (the walls nearest the robot, first in spiral order, where the grid
  says most: 1.32/1.20 against 1.10/1.02 bits) and better later (0.9 against
  1.1 at tokens 200–400), where sequence regularities dominate.

Why Floorist learned the grid and Flooral did not is not established. The
likely candidates: Flooral's Fourier vertex features make the visible walls an
easy, precise input (Floorist embeds vertices with a learned table), and
Floorist trained on ~13× more examples. Next: train Flooral on the grid alone
(no visible walls), to see whether this architecture learns the grid when the
shortcut is gone; then, if so, a way to keep both inputs, e.g. dropping the
visible walls at random during training, or starting the ViT's gates open.

**Grid only** (`runs/night/flooral_gridonly`, 30k batches, 2026-12-27;
`--model.modalities=["context_gridmap", "target_segments"]`, no visible walls;
the first run to log `val_metrics.csv`): if the visible walls were a shortcut
that starved the image path, Flooral should learn the grid without them. It
does not, or barely:

| batch | 2k | 10k | 18k | 24k | 28k |
|---|---|---|---|---|---|
| validation bits | 3.95 | 2.04 | 1.72 | 1.62 | 1.58 |
| cost of blanking the grid | +0.004 | +0.018 | +0.062 | +0.090 | +0.100 |

- Full test set 1.577 bits/token, 76.3 % (Flooral with walls at the same
  budget: 1.348, 79.3 %).
- Samples (same 60 contexts × 3): 26.0 % of the wall length in free space,
  precision 23.5 %, recall 13.3 % (Flooral 30k: 16.4 / 38.2 / 29.2;
  Floorist: 3.8 / 64.9 / 48.0).
- Its ViT's ReZero gates ended at |α| ≤ 0.006: the encoder layers stayed off,
  as in the runs with walls.
- With nothing but the grid, and barely using it, it still reaches 1.58 bits:
  most of what Flooral learns in 30k batches is the sequence prior (typical
  wall layouts in spiral order), not the scene. Floorist, too, scores 1.98
  bits with its grid blanked.

So the visible walls are not what keeps Flooral from the grid: its image path
learns very slowly whatever else it gets (the grid's worth grew to +0.1 bits,
against Floorist's +0.86). Next (running, `runs/night/flooral_vitinit`):
Flooral with both inputs and its image encoder initialized from Floorist's
trained ViT (`--training.init_from_prefix=image_encoder.`, gates open from
the start). If it then uses the grid, training the encoder from scratch is
the bottleneck (zero-initialized gates; pretraining or open gates fix it); if
it still ignores the grid, the problem is in how the decoder reads the memory.

**Floorist's trained ViT** (`runs/night/flooral_vitinit`, 30k batches,
2026-12-27/28): normal Flooral (grid and visible walls, spiral order) with its
image encoder initialized from the pretrained Floorist's
(`--training.init_from_prefix=image_encoder.`; the rest from scratch). It
uses the grid from the start and the samples come close to Floorist's:

| | Floorist | Flooral 30k | grid only | **Floorist ViT** | Flooral 120k |
|---|---|---|---|---|---|
| test bits/token | 1.116 | 1.348 | 1.577 | **1.099** | 1.057 |
| test accuracy | 82.1 % | 79.3 % | 76.3 % | **83.2 %** | 83.3 % |
| cost of blanking the grid | +0.86 | +0.003 | +0.10 | **+0.82** | +0.007 |
| cost of removing the walls | +0.02 | +0.47 | – | **+0.002** | +0.58 |
| walls in free space | 3.8 % | 16.4 % | 26.0 % | **6.3 %** | 14.2 % |
| precision | 64.9 % | 38.2 % | 23.5 % | **59.3 %** | 46.0 % |
| recall | 48.0 % | 29.2 % | 13.3 % | **47.1 %** | 32.9 % |

(samples: the same 60 test contexts × 3; costs: 800 test examples, bits/token)

- **The bottleneck was training the image encoder from scratch.** With a
  trained one, the decoder learned to read it: the grid's worth grew from
  +0.17 bits at batch 2k to +0.59 at 10k and +0.84 at 22k. Like Floorist,
  it now ignores the visible walls instead.
- Its ViT gates stayed open (α −0.02…−0.29, as loaded).
- 1.099 bits on the test set after 30k batches, better than Floorist (1.116)
  and 0.25 better than Flooral at the same budget; recall equals Floorist's,
  precision is 6 points short, walls in free space 6.3 % against 3.8 %.
- **Not as predicted by token role** (`ptrue.py`): its second-endpoint loss is
  1.04 bits (Flooral 120k 1.00, Floorist 0.51) and first-endpoint 1.15. The
  grid's help is spread over both roles; Floorist's cheap wall ends are not
  simply "reading the grid". STOP stays poor (1.47 against 0.27, 60 tokens).
- More duplicate walls per sample than the others (3.4 against Floorist's
  0.27); not investigated.

Next, cheapest first: a longer run with this initialization (the spiral run
gained 0.29 bits from 30k to 120k); open gates from scratch
(`--model.re_zero=false`), to see whether Flooral can learn its own encoder
without Floorist's; then retrain the encoder jointly from the start with a
higher learning rate for it.

**Mapping all of Floorist into Flooral** (2026-12-28/29;
`flooral.from_floorist`; `python -m flooral.from_floorist FLOORIST.pt OUT.pt`
writes the state dict for `--training.init_from`). Every Floorist weight has a Flooral
counterpart: image encoder and output projection exactly (Floorist's token
rows go into Flooral's per-vertex residual tables, the Fourier maps zeroed),
attention split into q/k/v, feed-forward and norms one to one, the per-layer
ReZero weight into all three gates. Run Floorist's way, the mapped weights
reproduce Floorist bit for bit at every layer. But Flooral's decoder is
pre-norm, while Floorist renormalizes the residual stream before each sublayer;
that alone breaks it, from the first layer on (Floorist's first operation
normalizes the input embedding, pre-norm keeps the raw one). Zero-shot on 60
test contexts: 9.90 bits/token in Floorist's own order (Floorist 1.133; KL 9.1
bits, top-1 agreement 5.6 %), 10.65 in spiral order against 14.03 for a random
start. Floorist itself on spiral-ordered targets, unchanged: 7.47 bits.

**Fine-tuned from the mapped weights** (`runs/night/flooral_mapped`, 30k
batches, overnight recipe, `--training.init_from=` the mapped state dict):
the damage is repaired within ~2,000 batches (validation 1.22 bits) and it
ends far ahead of everything else:

| | Floorist | Flooral 30k | Floorist ViT | **from Floorist weights** |
|---|---|---|---|---|
| test bits/token | 1.116 | 1.348 | 1.099 | **0.810** |
| test accuracy | 82.1 % | 79.3 % | 83.2 % | **87.2 %** |
| cost of blanking the grid | +0.86 | +0.003 | +0.82 | **+0.86** |
| walls in free space | 3.8 % | 16.4 % | 6.3 % | **3.7 %** |
| precision | 64.9 % | 38.2 % | 59.3 % | **66.9 %** |
| recall | 48.0 % | 29.2 % | 47.1 % | **49.9 %** |
| bits on first / second endpoints | 1.76 / 0.51 | 1.50 / 1.17 | 1.15 / 1.04 | **0.72 / 0.90** |

- It matches or beats Floorist on every sample measure and is 0.31 bits/token
  better on the test set: Floorist's grounding plus the spiral order's
  predictable wall starts (0.72 bits, the best of any model).
- Wall ends (0.90) are better than any Flooral from scratch but not Floorist's
  0.51; STOP is 1.00 bits against Floorist's 0.27 (60 tokens).
- Validation was still falling at the end (0.80 at batch 30k), so longer
  training should help further.
- The run died once of MPS out-of-memory (batch 3,000; the third such crash
  on the M1, with plenty of system memory free): the cached MPS buffers
  fragment with varying sequence lengths. The trainer now releases the cache
  at every report step (b08efd4), and `runs/night/resume_until_done.sh`
  resumes a run from its checkpoint after a crash. No crash since.

**120k** (`runs/night/flooral_mapped_120k`): the same run continued to
120,000 batches (`--training.resume=true --training.training_steps=120000`).
Its cosine schedule is recomputed over the new length, so the learning rate
jumped from 3e-5 back to 2.6e-4 at batch 30k (a warm restart). Validation
first rose to about 0.86 bits, and only fell below the 30k end (0.80) after
about 55k batches, as the rate decayed back to 3e-5. It finished with no crashes.

| | 30k | **120k** |
|---|---|---|
| test bits/token | 0.810 | **0.769** |
| test accuracy | 87.2 % | **87.7 %** |
| test bits with the grid blanked (true walls) | 1.663 (+0.86) | 1.626 (+0.86) |
| walls in free space | 3.7 % | 3.6 % |
| precision | 66.9 % | 66.7 % |
| recall | 49.9 % | 50.7 % |
| zero-length walls per sample | 0.09 | 0.05 |
| duplicate walls per sample | 0.46 | **0.09** |
| bits on first / second endpoints / STOP (8 validation batches) | 0.70 / 0.90 / 0.87 | 0.65 / 0.88 / 1.00 |

- Four times the training buys 0.04 bits/token on the test set (5 %), and
  p(true) has a slightly higher median (0.992 against 0.989).
- In samples, precision, recall and walls in free space are unchanged
  within noise (60 contexts × 3 samples). The visible gain is cleaner
  output: duplicate walls fall from 0.46 to 0.09 per sample.
- The grid is used exactly as much (+0.86 bits when blanked), so the extra
  training refined the decoder, not the grounding.
- Training loss ended at 0.69 against 0.75 on validation, so the run is close
  to the point of diminishing returns at this size and data.

## Plan

Done: canonical endpoints, vertex embedding A/B (fourier), pre-norm decoder
(flooral default), saving the final model, RoPE (tested, not adopted),
learning rate for the new baseline (5e-4: 2.85 bits), per-layer ablation of
the pretrained Floorist (every layer used, see above).

Longer runs: done (120k batches, 1.057 bits, below Floorist's 1.116), but see
"Sample quality": the loss no longer tracks what matters.

1. **Make Flooral use the occupancy grid.** Candidates, cheapest first:
   - *Grid only*: done, see "Sample quality": the image path learns very
     slowly even without the visible walls.
   - *Floorist's ViT*: done, see "Sample quality": with a trained encoder
     Flooral uses the grid and its samples come close to Floorist's.
   - *All of Floorist's weights, mapped*: done, the best model so far
     (0.810 bits, samples at Floorist's level).
   - *ViT gates open*: `--model.re_zero=false` starts every gate at 1 (the
     ViT's alphas and the decoder's gates; the decoder becomes a standard
     pre-norm transformer). Tests whether the zero-initialized ViT is the
     trap: with α = 0 the ViT layers get no gradient, so the image tokens stay
     a linear patch embedding the decoder learns to ignore.
   - *Visible-wall dropout*: drop the visible walls (all, or a random subset)
     for a share of training examples, so the grid must carry the
     prediction sometimes; keeps both inputs at test time.
   - *Decoder normalization*: Floorist's decoder renormalizes the residual
     stream before every sublayer, Flooral's is pre-norm; this may change how
     much gradient reaches the memory (image tokens get 10× less than segment
     tokens in Flooral, the reverse in Floorist). An A/B if the above don't
     settle it.
   - *Visible-wall embedding*: Floorist's learned per-vertex table vs
     Flooral's Fourier features; the latter may make the walls too easy an
     input.
2. **Validate on samples, not just loss.** Add the free-space share (and
   precision/recall against the true walls) of a few validation samples to
   loss.csv, so a run shows whether its samples improve; the scripts in
   `runs/night/sample_quality/` are the starting point.
3. **Full training** on a real GPU (Berzelius, or rented), after making the
   CUDA path fast (bf16 autocast, `torch.compile`).
