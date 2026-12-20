# Release TODO

This branch was extracted from the `traj` research branch. It contains only the
code that the Floorist model, its data generation and its evaluation import.
Research findings and the experiment plan are in `RESEARCH.md`.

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
- Ship the train and test split as explicit lists, split by building
  (`test_dirpaths.txt` holds plans from A0043001, A0043002 and A0043004).
  `exp_*/experiment` currently trains on every plan directory.
- Datasets are Arrow IPC files, one per floor plan (`floorist/dataset.py`).
  `make_dataset.sh` writes them directly. Old stackarrs directories (such as
  `tiny_dataset`) convert with `python -m floorist.dataset convert DIR... -o OUT`,
  keeping their segments. The split lists should name `.arrow` files.
  `exp_*/experiment` globs `dataset_15x15_121x121_andy/*`, which works for a
  directory of `.arrow` files too (sidecar directories are skipped).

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

- [ ] Pick a license. `pyproject.toml` currently says "Ask me and I'll tell you".
      MIT or Apache-2.0 for the code, and say separately what applies to weights.
- [ ] Fix `pyproject.toml`: the homepage URL and the authors. (Subpackages and
      `matplotlib` are done; `numba` is pinned below 0.60.)
- [ ] Find out whether the KTH floor plan dataset may be redistributed. If not,
      document how to get it and run `make_dataset.sh`.
- [ ] Remove hard-coded paths: `/ds/kth_floorplans/...` in `exp_*/experiment`,
      `../../env/bin/python3`, `select_gpu.sh` (cluster specific).
- [ ] `exp_*/run` makes git tags on every run. Keep it, but document it.
- [ ] Add a citation (BibTeX) and a link to the paper in the README.
- [ ] Add a minimal "train on a tiny dataset" path and a CI smoke test.
- [ ] Decide on `floorist/cnn` (dense-prediction baseline). The `setr` encoder
      option refers to third-party SETR code that was deliberately left out
      (its license is unknown). Remove that branch or vendor SETR with its license.
- [ ] `floorist/g2/static` uses pixi-sound. Check its license, or drop `web.py`.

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

- [ ] **The model must be constructible from plain kwargs.** `model_from_config()`
      now takes a `FlooristConfig` (`floorist/config.py`), which
      `config.to_dict()` and `config.from_dict()` turn into a plain dict and
      back. Still to do: a `PyTorchModelHubMixin` wrapper whose `__init__` takes
      that dict, so the mixin can serialise it to `config.json`.
- [ ] Save weights as safetensors, not `model.pt` pickles. Drop non-trainable
      constants (`mask`, `ind_i`, `ind_j`, `vertex_grid_inds*`) from the state dict
      by making them non-persistent buffers or computing them on the fly.
- [ ] Remove the import-time self-tests (`_bitchroma_test`, `embed._selftest`) and
      module-level asserts. Move them to `tests/`.
- [ ] Keep `load_state_dict` renaming only for loading old checkpoints. Convert
      the published checkpoint once.
- [ ] Write a model card covering intended use, training data, resolution and
      scale (121×121 grid over 15 m), the input format (bit-packed occupancy
      grid + segments) and limitations.
- [ ] Provide a `predict(gridmap, segments) -> segments` function that hides
      tokenisation and sampling.

## Network design issues (found by reading the code)

Correctness / robustness:

- [ ] **ViT patching drops a pixel row and column.** 121×121 with `patch_size=6`
      gives 20×20 patches covering 120×120. The last row and column of the grid
      are never seen. Use Q=121 with a 1-pixel pad, or choose patch 11.
- [ ] `nn.Parameter(..., requires_grad=False)` is used for constants (masks,
      index grids, `vertex_grid_size`). Use `register_buffer`. As parameters they
      end up in the optimizer param list and in checkpoints.
- [ ] `RZTXDecoderLayer._target_cache` is a plain tensor attribute sized
      `(batch_size, max_seq_len, d_model)` from the *training* batch size. That
      allocates memory on every layer, does not follow `.to(device)`, and caps
      inference batch size. Replace it with a per-call KV cache passed in and
      out, or use `torch.nn.functional.scaled_dot_product_attention`.
- [ ] The cache stores the *normed input* and recomputes K/V projections over the
      whole prefix each step. That is a hidden-state cache, not a KV cache, so
      generation is still O(n²) per step.
- [x] `logits()` reimplemented `log_softmax`; now uses `torch.log_softmax`.
- [ ] `PixelDownsamplerEncoder` calls `images.squeeze()`, which breaks at batch size 1.
- [ ] `ImageEmbedding` and `MLPMixerEncoder(coord_embed=...)` contain `0/0` and
      dead paths. Remove unused encoders, or test them.

Modelling:

- [ ] **Vertex vocabulary is a flat Q² = 14 641-token embedding.** The tables
      take about 22 M of the 77 M parameters. `model.vertex_embedding` now offers
      `structured` and `fourier` alternatives; see `RESEARCH.md` for the analysis
      and the planned A/B.
- [ ] Context segments get a learned `seg_num_embed`, so the context is
      order-dependent even though segments are a set. Consider dropping it for
      the context embedding.
- [ ] There is no modality/type embedding separating image tokens from
      context-segment tokens in the cross-attention memory. They are only
      distinguished by their separate embedding tables.
- [ ] Positional information for the target sequence only comes through the
      segment index + vertex-within-segment embeddings (`position_embed` is
      commented out). That is fine, but document it.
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
