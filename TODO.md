# Release TODO

This branch was extracted from the `traj` research branch. It contains only the
code that the Floorist model, its data generation and its evaluation import.
Research findings and the experiment plan are in `RESEARCH.md`.

## Next: project structure and one definition of Flooral (after the demo is out)

- [x] (`polylines/`, `lisa/`, `floorist/`, `flooral/`; one `config.toml`; tests in each package) **Rethink the package layout.** `floorist/g2/` holds several models
      (Floorist, Flooral and its A/B variants, the CNN baseline's pieces), the
      training loop, sampling, evaluation, data loading and export. Split it
      by role: data generation (`lisa`, annotation), datasets, models (one
      module per model), training, evaluation and export, with a small
      public API (`hub`, `predict`).
- [x] (`web/`, `web/build.sh`) **One website tree.** `site/` (project page, lericson.se/floorist/) and
      `demo/` (lericson.se/floorist/demo/) are built and deployed separately,
      and deploying `site/` with `rsync --delete` would wipe the demo on the
      server. Merge them into one tree that mirrors the URLs (`web/`, with
      the demo, its tests and tools in `web/demo/`), one build script that
      produces the deployable tree (page, demo with the Hub model URL, no
      tests, `node_modules`, local model or vendored onnxruntime), and one
      deploy: `rsync -a --delete build/ moln:project_pages/floorist/`.
- [x] (`flooral/`; the `flooral_mask` night run's weights load, trained without canonical order) **One definition of Flooral, no feature flags.** Today Flooral is
      `floorist` plus flags spread over the config: `canonical_endpoints`,
      `canonical_order`, `mask_memory`, `vertex_embedding`,
      `vertex_features`, `vertex_residual`, `decoder.layer`,
      `decoder.rope2d`, and A/B sections (`flooral_vtable`, `flooral_vstruct`,
      `flooral_rope`, `flooral_nores`, `flooral_noradius`,
      `flooral_vfourier_rztx`, `flooral_rztx` with `to_flooral`). Fix the
      winners into the `flooral` type (canonical endpoints and order, memory
      mask with embedded STOP, pre-norm decoder, Fourier vertex embeddings
      with residual), drop the losing variants, and keep `floorist` exactly as
      trained. Canonical order is not backward compatible: it changes
      Floorist's context inputs and the sequences its test loss is measured
      on, so it must not apply to `floorist`. The A/B results stay in
      `RESEARCH.md` and git history; old A/B checkpoints won't load in `HEAD`
      afterwards.

## Replication status

- The pretrained `base_model` (July 2023) was trained at tag
  `runs/exp_1a_121/20230629_130929` (`1b7332d`) on `dataset_15x15_121x121_andy`,
  which is lost. `make_dataset.sh` regenerates the dataset from the KTH XMLs.
- On the `tiny_dataset` grids, regenerated `predict_segments` match `andy`
  exactly. Input segments are clean wall outlines like `andy`'s, at ~80 per item
  (andy: ~102, mostly extra corner ticks; `floorist.md` gives 75 for all of
  andy). The chevron artefacts came from inexact batched `conv2d` on CPU in
  `marching_square.march` (fixed).
- Training: use a current torch. torch 2.1 on MPS ran at ~30 s/step; torch 2.16
  on MPS runs at ~1.4 s/step (batch 6, paper config).
- `lisa --seed` (default 0 in `make_dataset.sh`) makes generation reproducible;
  paths still differ from the original 2023 run, which was unseeded.
- The split is in `splits/train.txt` and `splits/test.txt` (test: the 9 plans
  of A0043001 and A0043002, as in `test_dirpaths.txt`). In 2023, training
  did not read that list: validation was the first 2.5 % of examples in file
  order (`loader.split`), which is those 9 plans plus the first part of
  A0043004/0510035341, whose other part was trained on. Table I used the 9
  clean plans; Table II's loss is the training log's validation loss, so it
  includes part of 0510035341.
- The released test set is generated from published robot paths
  (`splits/test_paths/`, 50 per plan, 15,873 samples), with
  `make_dataset.sh --plans=splits/test.txt --paths=splits/test_paths`.
- Datasets are Arrow IPC files, one per floor plan (`lisa/dataset.py`).
  `make_dataset.sh` writes them directly. Old stackarrs directories (such as
  `tiny_dataset`) convert with `python -m lisa.dataset convert DIR... -o OUT`,
  keeping their segments. The split lists should name `.arrow` files.

## Experiments and paper results

Runs never set `comment`. The paper evaluation (`notebooks/Floorist_Eval_Summary.ipynb`
on `traj`, "EVALUATION and FIGURES for PAPER") names models by the first 6
characters of the urlsafe base64 SHA-256 of `model.pt`, the key `predict.py`
writes. Loss curves (`notebooks/Loss_Curves.ipynb`) name runs directly.

| Experiment | Checkpoint (key) | Used in |
|---|---|---|
| `exp_1a_121` | `pretrained/base_model` (`8yJzIz`) | IG evaluation, 15x15 m, lidar r=4.5 and r=9; loss curves "base" |
| `exp_1a_121_30` | not local (`PmiXvI`) | IG evaluation, 30x30 m, r=4.5 and r=9 |
| `exp_4_cnn` | not local (`KM2uyo`, likely) | "dense" comparison in the 15x15 evaluation; loss curves "unet" |
| `exp_1a_121_shared` | not local | loss curves "shared" |
| `exp_2a_121_nogrid` | not local | loss curves "nogrid" |
| `exp_2b_121_nosegs` | not local | loss curves "nosegs" |
| `exp_3a_121_nowindow` | `pretrained/no_windows` (`gXAjUK`), run `20230919_173112` | loss curves "nowindow" |

Also in the loss curves: `yuge_model/test` and `yuge_model/accum`, which are not in this repo.

## Paper numbers to reproduce

From "Beyond the Frontier: Predicting Unseen Walls from Occupancy Grids by
Learning from Floor Plans" (Ericson, Jensfelt; https://lericson.se/papers/Ericson_2024_Floorist.pdf).

Table II, test set, loss in bits per token and maximum-likelihood token accuracy:

| Model | Loss (bits) | Accuracy (%) |
|---|---|---|
| Floorist 15x15 m (`exp_1a_121`) | 1.13 | 81.7 |
| No window labels (`exp_3a`) | 1.17 | 81.3 |
| Shared vertex embedding (`exp_1a_121_shared`) | 1.20 | 80.8 |
| No context segments (`exp_2b`) | 1.23 | 80.1 |
| No image encoder (`exp_2a`) | 1.40 | 78.1 |

Reproduced (`floorist.g2.evaluate`, pretrained `base_model`, regenerated test set from
`test_dirpaths.txt`, every 10th sample, stopped at 87 %): **1.17 bits, 81.4 %**
vs. published 1.13 bits, 81.7 %. On 600 samples of the held-out plan
A0043004/0510035341 (Arrow pipeline): 1.16 bits. The regenerated input segments are cleaner than
`andy`'s (~80 vs ~102 per sample) and the trajectories differ (unseeded 2023
run), so the model sees a slightly shifted input distribution.

Table I, median absolute error of predicted information gain (cells), lidar r=4.5 m:
naive 1195, U-Net 452, Floorist 15x15 236, Floorist 30x30 276. At r=9 m:
15x15 1475, 30x30 796.

Setup as stated: AdamW, weight decay 1e-2 (the torch default), lr 1e-4, batch 6
(30x30: batch 2), 10 % dropout, jitter by the 8 symmetries of the square, top-p
0.8 for all generation, training stopped when validation loss stopped improving,
train/test split by building.

## Before publishing on GitHub

- [x] License: MIT (`LICENSE`), for the code and the weights.
- [x] `pyproject.toml`: URLs, description, extras.
- [x] Floor plans, split and test paths on the Hub as `lericson/kth-floorplans`
      (private); model as `lericson/floorist` (private). No generated data.
- [x] GitHub: old repo renamed `lericson/floorist-old` and archived; this
      branch pushed as `main` of a new private `lericson/floorist`; CI passes.
- [x] `exp_*` scripts and `select_gpu.sh` replaced by config sections (README table).
- [x] README: install, data, training, evaluation, citation (RA-L 9(8), DOI from Crossref).
- [x] Pretrained-model tables filled in from `runs/baseline/` (1.116 / 82.1 %, nowindow 1.123 / 81.9 %).
- [ ] Add a minimal "train on a tiny dataset" path and a CI smoke test.
- [x] `floorist/cnn` kept (U-Net baseline); SETR option removed.
- [x] (old demo removed; `demo/` keeps pixi-sound's MIT notice) `floorist/g2/static`: pixi-sound v6 is MIT (keep its notice). `bonk.mp3`
      is of unknown origin but too short to be copyrightable.

## Before going public (repo review, 2026-12-23)

- [x] Hugging Face model repo `lericson/floorist` is public (2026-12-24), with
      the ONNX export in `onnx/` for the demo.
- [x] (redeployed with the code link 2026-12-24) The demo at lericson.se/floorist/demo/ is built by
      `web/build.sh` (with the project page; model from the Hub, onnxruntime
      from jsdelivr) and deployed to `~lericson/project_pages/floorist/` on
      moln. The deployed copy leaves out the "code" link while the GitHub
      repo is private: rebuild and redeploy when it goes public.

- [x] (2026-12-24) **At publish time**, not before: delete `lericson/floorist` on GitHub and
      create it again (public), so the feed shows "lericson created a
      repository"; push `main` and the tag `ral_2023`. Needs
      `gh auth refresh -h github.com -s delete_repo` first. Then make the Hub
      repos `lericson/floorist` and `lericson/kth-floorplans` public.

- [ ] **Rewrite history** to drop `notebooks/` (6 notebooks up to 13 MB with
      outputs, `Makefile`, `job.sh`), added by the extraction commit and removed
      in `966201a`. `git filter-repo --path notebooks --invert-paths`, then
      force-push `main`. Do it when no one else is committing to the branch.
- [x] Dead code and debug branches removed: the `matching` option,
      `make_costmap`, `_item_loss*`, `logits_checked`; the `if not '...':` and
      `if 0:` blocks; `icp_pixel_coords` (unused, and broken: undefined names);
      `_save_vert_heatmap`; ~150 lines of commented-out code in 24 files.
      Pretrained logits are bit-identical.
- [x] `g2/model.py` FIXME on START/STOP in the context: the context sequence
      keeps both. In the memory, START is a learned embedding and STOP and
      the padding up to `max_num_tokens` (1002 positions) are zero vectors.
      Cross-attention has no key padding mask, so the model attends to
      `1001 - 2*num_segments` identical zero keys (key and value biases) next
      to the 400 image tokens. Kept as is (the trained weights depend on it);
      now a comment. The 2023 code had the same: only the target was masked
      (`tgt_mask`, `tgt_key_padding_mask`), never the memory.
- [x] `model.mask_memory`: a memory key padding mask (the padding after the
      context's STOP out of cross-attention). STOP itself is embedded, as the
      STOP token embedding plus the segment number embedding of segment N, so
      it tells the number of context segments; Floorist zeroed it, so its
      STOP row in the token table was never used. On for `flooral` (new models only), off
      for `floorist` and `flooral_rztx`; old run configs load with it off.
      The ONNX export supports it (encoder output `memory_bias`, decoder
      input of the same name). Untested in training so far.
- [ ] Decide what of `RESEARCH.md` and `TODO.md` goes public. Suggestion:
      keep `RESEARCH.md` (as notes), turn the open TODO items into GitHub
      issues and delete `TODO.md`.
- [x] ty instead of mypy (`[tool.ty]`, CI runs `uvx ty check`); `stubs/` and
      `[tool.mypy]` removed.
- [x] `polylines.outline.reachable` never yielded (`heap = heapify(...)` is
      None) from 2023-05-27 (`e744207`) on, so outline tracing never followed
      the walls across gaps. Fixed, behind `sampler.outline_follow_graph`
      (default false = the paper's and the released test set's behaviour,
      verified identical on all 165 plans). With it on, outlines change in 131
      plans (29 % more segments, +0.9 % length) and the exterior/interior
      window split in 21 plans (1-7 windows each): facade windows wrongly
      called interior are cut out of the walls (see-through for the LIDAR,
      missing from the targets), 181 m of 116 km of walls. 2 plans fail with
      it (as with the pre-May recursive version, which fails on 3) and fall
      back. Consider turning it on for new (Flooral) datasets.
- [x] The Flask demo (`floorist/g2/web.py`, `floorist/g2/static`) is removed; `demo/` replaces it.
- [ ] `g2/print_module_tree.py` is a development tool; keep or drop.

## Hugging Face

Hugging Face Hub is basically GitHub for model weights (and datasets). A "model
repo" there is a git repo that holds a weights file plus a README ("model card").
People run models from it in one of these ways:

1. `transformers`/`diffusers` integration: `AutoModel.from_pretrained("you/floorist")`.
   This is only for architectures those libraries know, so it is not realistic here.
2. **`huggingface_hub.PyTorchModelHubMixin`** (recommended): subclass the mixin in
   your own `nn.Module`. Then `model.push_to_hub("lericson/floorist")` uploads
   `model.safetensors` + `config.json`, and
   `Floorist.from_pretrained("lericson/floorist")` downloads and builds it. The
   user still runs `pip install floorist` from GitHub. The Hub only stores the weights.
3. A **Space**: a small hosted demo app (Gradio). `floorist/g2/web.py` could
   become one later.

The datasets would go in a separate Hub *dataset* repo, if the license allows it.
`datasets` is built on Arrow, but loads Parquet (or its own Arrow stream cache)
rather than our IPC files. Publishing is a Parquet export, a few lines of pyarrow:
`pq.write_table(pa.ipc.open_file(path).read_all(), out)` per plan, with the
fixed-size lists kept (`datasets` reads them as `Sequence(length=n)`). The plan
metadata (walls, config) is in the schema metadata, which Parquet keeps, but
`datasets` drops it, so also write it as a JSON file per plan, and describe the
columns in the dataset card. Sidecar columns (predictions, evaluation results)
are not part of the dataset.

What the mixin requires of the code:

- [x] Instead of the mixin, `floorist/hub.py` has `save_pretrained` and
      `from_pretrained` (config.json with the resolved config, plus
      model.safetensors; Hub repo id or directory, with subfolder).
      `release/stage_model.sh` stages lericson/floorist; exported logits
      are identical to `model.pt`'s.
- [x] **The model must be constructible from plain kwargs.** `model_from_config()`
      now takes a `FlooristConfig` (`floorist/config.py`), which
      `config.to_dict()` and `config.from_dict()` turn into a plain dict and
      back. Still to do: a `PyTorchModelHubMixin` wrapper whose `__init__` takes
      that dict, so the mixin can serialise it to `config.json`.
- [x] Save weights as safetensors, not `model.pt` pickles. Drop non-trainable
      constants (`mask`, `ind_i`, `ind_j`, `vertex_grid_inds*`) from the state dict
      by making them non-persistent buffers or computing them on the fly.
- [x] Remove the import-time self-tests (`_bitchroma_test`, `embed._selftest`) and
      module-level asserts. Move them to `tests/`.
- [x] (the published safetensors use current names) Keep `load_state_dict` renaming only for loading old checkpoints. Convert
      the published checkpoint once.
- [x] (`release/model_card.md`) Write a model card covering intended use, training data, resolution and
      scale (121×121 grid over 15 m), the input format (bit-packed occupancy
      grid + segments) and limitations.
- [x] (`floorist/predict.py`) Provide a `predict(gridmap, segments) -> segments` function that hides
      tokenisation and sampling.

## Issues found along the way

- [x] (`cnn` extra) `floorist/cnn/model.py` imports `torchvision`, which is not a
      dependency. Add it to an extra (e.g. `cnn`) or import it lazily.
- [ ] Dataset Arrow metadata stores the absolute local path of the source XML
      (`source`, e.g. `/Users/.../A0043004/....xml`). Store it relative to
      the floor plan directory, or only `building/plan.xml`.
- [ ] `loss.csv` and `--training.*_steps` count batches, not optimizer steps
      or examples, so runs with gradient accumulation are not comparable by
      step. Add an examples-seen column (`runs/ab2/plot.py` converts).
- [ ] Pins: `numpy<2.0` (numba < 0.60) and `pyarrow<23` (needs numpy 2).
      Moving to numpy 2 needs a newer numba.
- [ ] `ds/kth_floorplans` has empty per-plan directories next to the XMLs
      (local artefact; the staging script copies XMLs only).

## Network design issues (found by reading the code)

Correctness / robustness:

- [ ] **ViT patching drops a pixel row and column.** 121×121 with `patch_size=6`
      gives 20×20 patches covering 120×120. The last row and column of the grid
      are never seen. Use Q=121 with a 1-pixel pad, or choose patch 11.
- [x] Constants (masks, index grids, `vertex_grid_size`, token counts) were
      `nn.Parameter(..., requires_grad=False)`, so they sat in the optimizer and
      in checkpoints. Now non-persistent buffers or ints; `load_state_dict`
      drops them from old checkpoints.
- [x] `RZTXDecoderLayer` had a training-batch-sized hidden-state cache that
      recomputed keys and values over the whole prefix each step and capped the
      inference batch size. It is now in `decoder.py` with the pre-norm layer's
      per-layer key/value cache (SDPA), same parameter names, so checkpoints
      load unchanged. `trafo.py` is gone.
- [x] `logits()` reimplemented `log_softmax`; now uses `torch.log_softmax`.
- [x] `PixelDownsamplerEncoder` (`squeeze()` bug), `ImageEmbedding` and
      `MLPMixerEncoder` (`0/0`, dead paths): removed with their configs, since no
      config used them.

Modelling:

- [ ] **Vertex vocabulary is a flat Q² = 14 641-token embedding.** The tables
      take about 22 M of the 77 M parameters. `model.vertex_embedding` now offers
      `structured` and `fourier` alternatives; see `RESEARCH.md` for the analysis
      and the planned A/B.
- [ ] `max_num_segments_embed = 500` is a hard cap with learned per-index
      embeddings. Sequences beyond it raise an error.
- [x] Per-sample Python loops in embedding and loss are batched
      (bit-identical). They were not the bottleneck: only 1.5 % faster on MPS.
- [ ] The `matching` option ('optimal'/'diagonal', costmap + scipy LSAP) is dead
      code. `loss()` always calls `_loss_seqs`, never `_item_loss`. Remove it
      along with `make_costmap`.
- [ ] Training in float32 only. On an M1, bf16 autocast is 25 % slower and fp16
      7 % faster; on CUDA, try bf16 autocast plus SDPA/flash attention (also
      noted in `floorist.md`: "just use flash attention").
- [x] Decoder feed-forward reused `norm2`; fixed in the `flooral` model type
      (`floorist` unchanged, `python -m floorist.g2.to_flooral` converts weights).
