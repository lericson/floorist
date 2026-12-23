---
pretty_name: Floorist KTH floor plans and test paths
license: other
tags:
- robotics
- floor-plans
- exploration
- occupancy-grid
size_categories:
- n<1K
---

# Floorist KTH floor plans and test paths

The floor plans and the test split used by
[Floorist](https://github.com/lericson/floorist), from the paper *Beyond the
Frontier: Predicting Unseen Walls from Occupancy Grids by Learning from Floor
Plans* (Ericson and Jensfelt).

This repository does not hold training data. Floorist's training samples
(occupancy grids, visible wall segments and the walls to predict) are
generated from the floor plans by simulating a robot with a LIDAR, with
`make_dataset.sh` in the code repository. What is here is what makes that
reproducible: the floor plans, the train/test split, and the exact robot paths
of the test set, so that results on the test set are comparable across code
versions.

## Contents

- `floorplans/<building>/<plan>.xml`: 165 floor plans from 39 buildings on
  KTH's campus, from the KTH floor plan dataset (Aydemir et al., 2012).
- `splits/train.txt`, `splits/test.txt`: the split by building. Test: the 9
  plans of buildings A0043001 and A0043002. Train: the other 156 plans. Paths
  are relative to `floorplans/`.
- `splits/test_paths/<building>_<plan>.json`: 50 robot paths for each test
  plan, sampled with seed 0.

A paths file is JSON:

```json
{"format": "floorist-paths", "version": 1, "plan": "A0043002_50057024",
 "paths": [[[x, y], [x, y], ...], ...]}
```

Each path is a list of robot positions in metres, in the floor plan's
coordinate frame as loaded by `floorist.floorplans_kth`, spaced at most 0.8 m
apart. The simulated robot takes one LIDAR scan (720 rays, 4.5 m range) at each
position, and each position gives one sample. The 450 test paths give 15,873
samples.

## Making the test set

```sh
git clone https://github.com/lericson/floorist && cd floorist
pip install -e .
./make_dataset.sh FLOORPLANS_DIR ds/test --plans=splits/test.txt --paths=splits/test_paths
```

with `FLOORPLANS_DIR` the `floorplans/` directory of this repository. The
code repository's `splits/` is the same as this one's.

## Baseline

Pretrained [Floorist](https://huggingface.co/lericson/floorist) models on the
full test set (`python -m floorist.g2.evaluate`):

| Model | Loss (bits/token) | Accuracy (%) |
|---|---|---|
| Floorist 15×15 m | 1.116 | 82.1 |
| Floorist without window labels | 1.123 | 81.9 |

Loss is the negative log-likelihood per token of the target wall sequence in
bits, and accuracy is the share of tokens where the most likely token is the
true one.

## Citation

```bibtex
@article{ericson2024floorist,
  title   = {Beyond the Frontier: Predicting Unseen Walls from Occupancy Grids by Learning from Floor Plans},
  author  = {Ericson, Ludvig and Jensfelt, Patric},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {9},
  number  = {8},
  pages   = {6832--6839},
  year    = {2024},
  doi     = {10.1109/LRA.2024.3410164},
}

@inproceedings{aydemir2012rooms,
  title     = {What can we learn from 38,000 rooms? Reasoning about unexplored space in indoor environments},
  author    = {Aydemir, Alper and Jensfelt, Patric and Folkesson, John},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2012},
}
```
