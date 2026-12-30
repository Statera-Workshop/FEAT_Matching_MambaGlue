# FEAT_Matching_MambaGlue

**PAI-SG Phase 11 `MambaGlue` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| MambaGlue | `representation.local_feature_matching` | supervised (synthetic homographies) | from_scratch, S budget | pass | 0.780 | 5 / 5 |

## Method

Self attention mixed with a state-space branch. The state-space layer here is a gated diagonal SSM evaluated by FFT, not the selective scan of Mamba. Reference: mutual nearest neighbours of the same OpenCV SIFT descriptors; minimum = reference.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Ryoo et al., MambaGlue: Fast and robust local feature matching with Mamba, ICRA 2025

## Results

Data: KITTI Object images (grey, 128x416, frames 0-2999, every 5th frame is test) and random homographies of them with exact ground truth; 300 test pairs.

Value: F1 of the matches (3 px) on up to 256 SIFT points per image.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `fm_mambaglue` | 0.780 | 0.729 | 0.729 | 0.747 -> 0.337 | pass |
| 778 | `fm_mambaglue_s778` | 0.779 | 0.729 | 0.729 | 0.823 -> 0.376 | pass |
| 779 | `fm_mambaglue_s779` | 0.782 | 0.729 | 0.729 | 0.775 -> 0.360 | pass |
| 780 | `fm_mambaglue_s780` | 0.780 | 0.729 | 0.729 | 0.737 -> 0.331 | pass |
| 781 | `fm_mambaglue_s781` | 0.779 | 0.729 | 0.729 | 0.750 -> 0.331 | pass |

All 5 finished seeds: mean 0.780, range 0.779 - 0.782 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 1727169 |
| bs | 32 |
| precision | 0.9559 |
| mutual_nn_precision | 0.8882 |
| gt_matches | 228.0033 |
| simple_reference | 0.7288 |
| train_min | 8.9 |
| peak_vram_gb | 1.99 |

</details>

Planar synthetic motion only: this says nothing about real viewpoint change, day/night or indoor benchmarks.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `fm_mambaglue_model.pth` (6.9 MB), SHA-256 `05db7885460456026683bafdeae351e25dc32928177d3a79f8279ae7db272489`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_match.py --model mambaglue --name fm_mambaglue
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
