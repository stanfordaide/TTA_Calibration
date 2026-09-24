# Improving Calibration of Black-Box Radiology AI Using Test-Time Augmentation

Code for the UNSURE workshop paper at MICCAI 2026.
[[arXiv:2609.29931](https://arxiv.org/abs/2609.29931)]

Nathan Le\*, Magdalini Paschali\*, Arogya Koirala, Andrew Johnston, Zhongnan Fang,
David B. Larson, Akshay S. Chaudhari, Camila Gonzalez
<br>\*These authors contributed equally.

## Overview

We propose a model-agnostic framework that improves model calibration without
requiring access to model weights or training data. First, we apply clinically
reviewed geometric and physics-inspired 3D CT perturbations at three severity levels
to both the validation and test scans. Then we use the black-box AI classifier to get
predictions on the baseline and augmented volumes. Finally, we learn how to combine
those probabilities on the validation set, and apply the learned aggregation to the
test set to produce better-calibrated outputs.

On pulmonary embolism (PE) and intracranial hemorrhage (ICH) detection, DualTTA
gives the strongest calibration among the compared TTA methods, reducing Expected Calibration
Error by 54% (0.239 → 0.109) on PE and 43% (0.051 → 0.029) on ICH.

## Scope of this repository

The framework operates on pre-computed prediction CSVs. First, run a classifier over original and augmented volumes, save
the probabilities to a CSV, and use this repository to learn aggregation weights and evaluate calibration.

The prediction CSVs that reproduce the results in the paper are included in `data/`.

The volumes used for TTA were generated using this
[Augmentation library](#augmentation-library) created by Arogya Koirala.

## Aggregation methods

Let `p_m(x)` be the probability vector for augmentation `m`, with `m = 0` the
unaugmented input, `M` augmentations, and `normalize(z) = z / ||z||_1`.

| Method | Description |
|--------|-------------|
| **No TTA** | Baseline: the unaugmented output `p_0(x)` |
| **Equal** | Average over all `M+1` predictions |
| **Max** | Element-wise maximum across augmentations, per class |
| **GPS** | Greedy Policy Search: greedily selects up to 3 augmentations minimising validation NLL, then averages them |
| **V-ATTA** | One weight `θ_t` per augmentation *type*, shared across its 3 severity levels; blended with the baseline through a learned `ω`, reduced per case so the baseline argmax is preserved |
| **AugTTA** | One non-negative weight `θ_m` per *individual* augmentation, including the original at `m = 0`; no grouping, no blending |
| **DualTTA** | Per-augmentation weights (as in AugTTA) **and** `ω`-blending (as in V-ATTA). The baseline enters only through the blend. Training always preserves the baseline argmax; at inference the full `ω` is used without reduction when the aggregated prediction is more confident than the baseline by more than `τ = 0.10`, which lets it correct overconfident baseline errors |

## Repository structure

| File | Description |
|------|-------------|
| `train_tta_weights.py` | Trains and evaluates every aggregation method. Loads prediction CSVs, fits weights on validation, evaluates on test, writes per-method predictions and statistical comparisons. |
| `calibration_plots.py` | **Produces Table 1 and Figure 2.** Computes ECE/Brier/AUC/NLL per model seed and writes `plots/{pe,ich}_intermodel_metrics.csv`, plus reliability diagrams with adaptive (quantile) binning and inter-seed bands. |
| `collect_ablation_results.py` | **Produces Figure 3.** Collects the per-type and per-severity DualTTA ablation runs and draws the bar plots. |
| `run_paper_results.sh` | Reproduces Table 1 and Figure 2 (all methods, 18 augmentations, both tasks, 3 seeds). |
| `run_ablation_dual.sh` | Reproduces Figure 3 (DualTTA on restricted augmentation sets). |
| `data/{pe,ich}/` | Probability outputs of the frozen black-box classifiers for the original and all 18 augmented inputs, for 3 model seeds on the validation and test splits. |

## Installation

```bash
pip install -r requirements.txt
```

`wandb` is optional and only used with `--use_wandb`.

## Data format

One CSV per augmentation per model seed:

```
image_id,augmentation_type,level,probability,label
scan_001,original,0,0.7321,1
scan_002,original,0,0.1184,0
```

`probability` is the positive-class probability and `label` the binary ground truth.
Only those three columns are read — **which augmentation a file holds is taken from
its filename**, not from the `augmentation_type` / `level` columns, which are
informational. Rows without a label are ignored.

Directory layout, one directory per model seed — this is what `data/` contains:

```
data/ich/
    validation_inference_csvs_model_0/   # validation, seed 0
        val_predictions_original.csv
        val_predictions_rotation_level_1.csv
        ...
    test_inference_csvs_model_0/         # test, seed 0
        test_predictions_original.csv
        test_predictions_rotation_level_1.csv
        ...
    validation_inference_csvs_model_{1,2}/ and test_inference_csvs_model_{1,2}/
data/pe/
    ... same layout
```

Augmentation files are named `{prefix}_{type}_level_{severity}.csv`, with type one of
`motion`, `noise`, `rotation`, `scaling`, `shearing`, `undersampling`, and severity
`1`, `2` or `3`. Six types × three levels = the 18 augmentations used in the paper.

### Provenance of the shipped predictions

`data/` holds **model outputs only** — one probability and one binary label per scan.

To regenerate these files for a different model, score the original and augmented
volumes with your own classifier and write the CSVs in the layout above.

## Reproducing the paper

The scripts read `data/` by default.

```bash
# Table 1 + Figure 2
DATASET=ich ./run_paper_results.sh
DATASET=pe  ./run_paper_results.sh
python calibration_plots.py

# Figure 3
sbatch --array=0-17 run_ablation_dual.sh     # or DATASET/CONFIG_IDX one at a time
python collect_ablation_results.py
```

To run against your own predictions instead, set `ICH_CSV_ROOT` / `PE_CSV_ROOT` to
directories laid out like `data/pe`: `validation_inference_csvs_model_{0,1,2}` for validation and
`test_inference_csvs_model_{0,1,2}` for test. Only the root for the task you are
running needs to be set.

Both shell scripts additionally read `OUTPUT_ROOT`, `REPO_DIR` and optionally
`CONDA_SH`/`CONDA_ENV`, and run either directly or as SLURM array jobs.
`calibration_plots.py` and `collect_ablation_results.py` default to `final_results/`,
`ablation_outputs/` and `plots/` next to the repository, overridable with
`OUTPUT_ROOT` and `PLOTS_DIR`.

Calling the training script directly:

```bash
python train_tta_weights.py \
    --val_csv_dir  /path/to/validation_inference_csvs_model_ \
    --test_csv_dir /path/to/test_inference_csvs_model_ \
    --output_dir   /path/to/output \
    --augmentations "motion:1,2,3;noise:1,2,3;rotation:1,2,3;scaling:1,2,3;shearing:1,2,3;undersampling:1,2,3" \
    --methods all \
    --use_multiple_seeds --model_indices 0,1,2 \
    --epochs 50 --lr 0.01 --batch_size 500
```

The model index is appended to `--val_csv_dir` / `--test_csv_dir`, so
`.../validation_inference_csvs_model_` reads `validation_inference_csvs_model_0`,
`_1` and `_2`.
Weights are optimised with SGD (momentum 0.9, weight decay 1e-4) minimising NLL, as
in the paper.

## Augmentation library

The augmented volumes were generated with the lab's CT artifact simulation tools,
[`stanfordaide/noise-sim`](https://github.com/stanfordaide/noise-sim), which implement
the physics-based perturbations (motion, noise and low-dose/undersampling) on top of
the ASTRA Toolbox. Geometric perturbations use MONAI's `Affine`.

Severity levels were reviewed by a board-eligible radiologist for clinical
plausibility. The two tasks use the following parameters:

| Type | Parameter | PE: L1 / L2 / L3 | ICH: L1 / L2 / L3 |
|------|-----------|------------------|-------------------|
| Motion | amplitude x / y | 1/0, 3/1, 6/2 | 3.00/0.84, 6.00/2.11, 8.00/2.95 |
| Noise | Gaussian σ | 0.00685, 0.01463, 0.02500 | 0.00889, 0.01084, 0.01553 |
| Undersampling | retained dose | 0.815, 0.500, 0.410 | 0.905, 0.816, 0.637 |
| Rotation | radians | 0.105, 0.209, 0.314 | 0.000, 0.331, 0.992 |
| Scaling | scale factor | 0.889, 0.853, 0.705 | 0.963, 0.890, 0.853 |
| Shearing | shear coefficient | 0.0158, 0.0474, 0.0632 | 0.000, 0.0316, 0.0947 |

## Acknowledgements

This implementation builds directly on the reference code released with the methods
we extend, and we thank their authors:

- **[M/V-ATTA](https://github.com/pedrormconde/MV-ATTA)** — Conde et al., *Approaching
  Test Time Augmentation in the Context of Uncertainty Calibration for Deep Neural
  Networks* ([arXiv:2304.05104](https://arxiv.org/abs/2304.05104)). Our `V_ATTA`, the
  omega-blending inside `DualTTA`, the `Calibration` training loop and the calibration
  metrics are derived from their implementation, adapted from logits to probabilities.
- **[Greedy Policy Search](https://github.com/alexlyzhov/gps-augment-uai-reupload)** —
  Lyzhov et al., UAI 2020. Our GPS baseline is derived from their selection procedure
  and is used under the BSD 2-Clause License.
- **[Better Aggregation in TTA](https://github.com/divyashan/test-time-augmentation)** —
  Shanmugam et al., ICCV 2021, the source of the AugTTA method our baseline implements.
- **[noise-sim](https://github.com/stanfordaide/noise-sim)** — the CT artifact
  simulation tools used to generate the augmented volumes.

See [NOTICE](NOTICE) for the full attribution and the licenses that apply to the
derived portions.

## Citation

```bibtex
@inproceedings{le2026calibration,
    title     = {Improving Calibration of Black-Box Radiology AI Using Test-Time Augmentation},
    author    = {Le, Nathan and Paschali, Magdalini and Koirala, Arogya and
                 Johnston, Andrew and Fang, Zhongnan and Larson, David B. and
                 Chaudhari, Akshay S. and Gonzalez, Camila},
    booktitle = {Uncertainty for Safe Utilization of Machine Learning in Medical Imaging (UNSURE),
                 MICCAI Workshop},
    year      = {2026},
    eprint    = {2609.29931},
    archivePrefix = {arXiv},
    primaryClass  = {cs.LG}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE). Portions of
`train_tta_weights.py` derive from other projects and remain under their authors'
copyright — see [NOTICE](NOTICE). The predictions in `data/`
are derived from the RSNA 2019 Brain CT Hemorrhage Challenge (ICH) and INSPECT (PE);
use of the underlying imaging remains subject to the terms of those datasets.
