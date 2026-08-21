# EVICAL-Net

**Calibrated Evidential Deep Learning for Reliable Malaria Diagnosis under Cross-Dataset Domain Shift**

EVICAL-Net is an evidential-calibration network for malaria microscopy. It couples a
convolutional backbone with evidential deep learning for single-pass uncertainty,
test-time augmentation, a shift-aware reliability signal, and evidential-reasoning-rule
fusion. This repository contains the complete, reproducible pipeline behind the study:
data harmonisation, leakage-safe splitting, training, and the calibration,
out-of-distribution-detection, and defer-to-expert analyses.

The central finding is that the benefit of evidential modelling **scales with the
severity of domain shift**: under a severe cross-dataset shift EVICAL-Net stays
accurate and calibrated while standard and fusion baselines become overconfident,
whereas under a mild cross-species shift the methods converge.

## Method at a glance

For each cell, EVICAL-Net forms a calibrated, reliability-aware prediction in three stages:

1. **Evidential head** — a shared CNN backbone maps to a Dirichlet distribution, giving
   a class probability and a single-pass *vacuity* (absence of evidence).
2. **Shift-aware reliability** — a Mahalanobis distance on early features yields a
   *typicality* that decays outside the training support; reliability is `r = (1 − u)·τ`.
3. **Evidential fusion** — six label-preserving test-time views are combined by the
   reliability-weighted evidential reasoning rule; the fused uncertainty drives referral
   of the least-certain cells to an expert.

## Datasets

| Key | Role | Level | Species | Smear / device | Site | License |
|-----|------|-------|---------|----------------|------|---------|
| `nih` | train / in-domain | cell | P. falciparum | thin / brightfield | Bangladesh | NLM open-access |
| `bbbc041` | external (severe shift) | field (+cell) | P. vivax | thin / brightfield | Brazil + Thailand | CC BY-NC-SA 3.0 |
| `mpidb` | external (cross-species) | field | 4 species | thin / brightfield | Italy | MIT |
| `makerere` | external (device probe) | field | P. falciparum | thick + thin / **smartphone** | Uganda | Dataverse (verify) |

All datasets are public and used as secondary analysis. See [`DATA_CARD.md`](DATA_CARD.md)
for full provenance, integrity checks, and the **non-commercial caveat on BBBC041**.

> **Note.** Raw images, cached patches, and trained checkpoints are large and/or
> licensed and are **not** committed (see `.gitignore`). The pipeline regenerates all
> processed arrays and results from the public sources.

## Environments

* **Data / analysis:** Python 3.11–3.13. `pip install -r requirements.txt`
* **Training / evaluation:** adds `torch` + `torchvision`. `pip install -r requirements-train.txt`
  (use a Python 3.11/3.12/3.13 venv — no torchvision wheels for 3.14 as of 2026-08).

## Reproduce

```bash
# 1. Acquire + checksum + unzip the public datasets (enable each in configs/data.yaml)
python scripts/run_download.py --only nih

# 2. Build the unified manifest and leakage-safe, patient-grouped splits
python scripts/run_manifest.py
python scripts/run_splits.py

# 3. Harmonise extraction across datasets (identical cell-isolation transform)
python scripts/run_harmonize.py

# 4. Train the shared backbone: softmax/MC-dropout baseline and the evidential model
python scripts/run_train_baseline.py
python scripts/run_train_edl.py

# 5. Leave-One-Dataset-Out external evaluation (calibration + discrimination)
python scripts/run_lodo_eval.py

# 6. Reliability analyses: OOD detection, selective prediction, statistics, figures
python scripts/run_ood.py
python scripts/run_selective.py
python scripts/run_stats.py
python scripts/run_figures.py
```

`configs/data.yaml` is the single source of truth for paths, enabled datasets, and the
split policy; `configs/train.yaml` holds the model and training hyper-parameters.

## Repository layout

```
configs/     data.yaml (paths, datasets, splits) · train.yaml (model/training)
src/muq/     backbone & EDL head, ER fusion, typicality, metrics, OOD, selective, stats
scripts/     run_* stages: download · manifest · splits · harmonize · train · lodo · analyses
DATA_CARD.md provenance, licensing, and integrity checks for every dataset
```

## Citation

If you use this code, please cite:

> Egwu SO. EVICAL-Net: Calibrated Evidential Deep Learning for Reliable Malaria
> Diagnosis under Cross-Dataset Domain Shift. 2026.

## License

Source code is released under the [MIT License](LICENSE). Dataset licenses are
independent and are listed in [`DATA_CARD.md`](DATA_CARD.md); the BBBC041 cohort is
**non-commercial (CC BY-NC-SA 3.0)**.
