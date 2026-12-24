---
license: mit
library_name: pytorch
tags:
- robotics
- floor-plans
- exploration
- occupancy-grid
- autoregressive
datasets:
- lericson/kth-floorplans
---

# Floorist

Floorist predicts the walls a robot has not seen yet. Its input is the
occupancy grid a robot has built from LIDAR scans along its path, centred on
the robot, and the wall segments already visible in that grid. Its output is
the unseen walls, as a set of 2D line segments, generated one vertex at a
time by an autoregressive transformer.

Code: [github.com/lericson/floorist](https://github.com/lericson/floorist) ·
paper: [Beyond the Frontier: Predicting Unseen Walls from Occupancy Grids by
Learning from Floor Plans](https://lericson.se/papers/Ericson_2024_Floorist.pdf) ·
[online demo](https://lericson.se/floorist/demo/)

## Models

| Folder | Config | Description |
|---|---|---|
| `/` | `floorist` | The paper's main model: 15×15 m grids, 77 M parameters |
| `nowindow/` | `floorist_nowindow` | The same, trained without window labels |
| `onnx/` | `floorist` | The main model as ONNX for the [in-browser demo](https://lericson.se/floorist/demo/): an encoder and a one-step decoder with a key/value cache, int8 weights (74 MB) |

The model folders hold `config.json` (the full resolved config) and
`model.safetensors`. With the code installed (`pip install
'floorist[hub] @ git+https://github.com/lericson/floorist'`):

```python
from floorist.hub import from_pretrained
model, cfg = from_pretrained('lericson/floorist')                         # or subfolder='nowindow'
```

## Input and output

- **Occupancy grid**: 121×121 cells covering 15×15 m around the robot. Cells
  are unknown, free, occupied (wall) or window.
- **Context segments**: the wall segments visible in the grid, found with
  marching squares. The code computes them from the grid.
- **Output**: wall segments in the grid's 15×15 m square. Vertices lie on a
  121×121 lattice, and each segment stays inside one 6×6-cell tile of it
  (longer walls are split at tile edges). Segments are generated nearest
  the robot first, until a stop token.

Sampling uses nucleus (top-p) sampling; the paper used top-p 0.8.

## Training

Trained on occupancy grids from a simulated robot with a 360° LIDAR (720
rays, 4.5 m range) driving shortest paths between random waypoints in 156
floor plans of the KTH campus floor plan dataset. The 9 plans of 2 held-out
buildings are the test set. AdamW, learning rate 1e-4, batch 6, dropout 0.1,
random rotations and flips by the 8 symmetries of the square, about 800,000
steps.

## Evaluation

Test loss per target token on the
[released test set](https://huggingface.co/datasets/lericson/kth-floorplans)
(9 plans, 450 paths, 15,873 samples):

| Model | Loss (bits/token) | Accuracy (%) |
|---|---|---|
| `floorist` | 1.116 | 82.1 |
| `floorist_nowindow` | 1.123 | 81.9 |

In the paper, predictions improve the estimate of information gain at
exploration frontiers over non-predictive and dense (U-Net) baselines.

## Limitations

- Trained only on office and university buildings from one campus, mostly
  rectilinear. Expect worse predictions elsewhere.
- Inputs must match the training distribution: the same grid resolution and
  extent, and the same sensor range. A grid from a real robot works (see the
  paper's real-world example), but differs from the simulated grids.
- Predictions are samples from a distribution of plausible layouts, not
  measurements. Do not use them where an unseen wall matters for safety.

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
```
