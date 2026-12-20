# Release TODO

This branch was extracted from the `traj` research branch. It contains only the
code that the Floorist model, its data generation and its evaluation import.

## Replication status

- The pretrained `base_model` (July 2023) was trained at tag
  `runs/exp_1a_121/20230629_130929` (`1b7332d`) on `dataset_15x15_121x121_andy`,
  which is lost. `make_dataset.sh` regenerates the dataset from the KTH XMLs.
- After the fixes in this branch, `annotate_ms` reproduces the output of the
  `1b7332d` code exactly (checked on 128 items of `tiny_dataset`).
- **But `andy` was not made by any committed version.** Its `predict_segments`
  match `1b7332d` exactly. Its `input_segments` do not: there are ~2.8× fewer,
  they are longer, and they contain diagonals, so they were made with
  uncommitted marching-squares/merging code. Every committed `annotate_ms`
  from June to November 2023 gives the same 32407 (with dilation) or 15259
  (without) input segments on that subset, against 11445 in `andy`. Decide:
  - retrain on the regenerated data and report those numbers, or
  - reconstruct the merging step (diagonal-aware polyline simplification of the
    marching squares output) so that the inputs match `tiny_dataset`.
- `lisa` uses unseeded `random`, so regenerated paths differ from the
  original run (3986 vs 3882 samples for A0043022/50052753). Add a seed.
- **Possible test leakage.** `base_model` was trained on all 166 plan dirs,
  including every plan in `test_dirpaths.txt`. The validation split is per
  sample, not per plan. Check how the paper's evaluation set was chosen before
  publishing numbers. For the release, hold out test plans in the training spec.

## Before publishing on GitHub

- [ ] Pick a license. `pyproject.toml` currently says "Ask me and I'll tell you".
      MIT or Apache-2.0 for the code, and say separately what applies to weights.
- [ ] Fix `pyproject.toml`: the homepage URL, the authors, `packages = ["floorist"]`
      (this misses the subpackages, so use `find`), and add `numba` and `matplotlib`.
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

What the mixin requires of the code:

- [ ] **The model must be constructible from plain kwargs.** Today every
      `*_from_config()` does `from config import ...` from a global module that
      `figcon` installs in `sys.modules`. Refactor into a `FlooristConfig`
      dataclass that is passed to `__init__`. The mixin serialises the init
      kwargs to `config.json`.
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
- [ ] `logits()` reimplements `log_softmax`. Use `torch.log_softmax`.
- [ ] `PixelDownsamplerEncoder` calls `images.squeeze()`, which breaks at batch size 1.
- [ ] `ImageEmbedding` and `MLPMixerEncoder(coord_embed=...)` contain `0/0` and
      dead paths. Remove unused encoders, or test them.

Modelling:

- [ ] **Vertex vocabulary is a flat Q² = 14 641-token embedding.** Neighbouring
      vertices have no shared structure, and the embedding/projection tables
      take about 22 M of the 77 M parameters. Consider factorised x/y tokens
      (2×121), or Fourier/coordinate embeddings with a factorised output head.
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
- [ ] Per-sample Python loops (`torch.stack([emb(seq) for seq in seqs])`) in
      embedding and loss. Batch these with padding. They are probably the
      training-throughput bottleneck.
- [ ] The `matching` option ('optimal'/'diagonal', costmap + scipy LSAP) is dead
      code. `loss()` always calls `_loss_seqs`, never `_item_loss`. Remove it
      along with `make_costmap`.
- [ ] Training in float32 only. Try bf16 autocast plus SDPA/flash attention
      (also noted in `floorist.md`: "just use flash attention").
