# Single-night wrist-actigraphy prediction intervals for PSG TST and WASO (MESA Sleep)

Analysis code for a held-out evaluation of calibrated 90% prediction intervals for single-night polysomnographic total sleep time (TST) and wake after sleep onset (WASO) estimated from wrist actigraphy in the MESA Sleep cohort.

**Author:** Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan.
**Analysis plan, development log and frozen pipeline:** retrospective OSF registration, https://osf.io/jt25f

## Data

The analysis uses MESA Sleep exam 5 data from the National Sleep Research Resource (NSRR), dataset version 0.8.0 (https://sleepdata.org/datasets/mesa). Access requires an NSRR data use agreement, which does not permit redistribution of participant-level data. This repository therefore contains no participant-level data or outputs: no actigraphy caches, no per-night predictions, no per-participant audit tables and no partition file. The partition file (`splits/route2_split_v1.csv`, SHA-256 in `FREEZE.md`) can be shared with researchers who hold NSRR approval for MESA.

Set the MESA root (the folder containing `actigraphy/`, `polysomnography/`, `overlap/` and `datasets/`) with `--mesa <path>` or the `MESA_ROOT` environment variable. `03_audit_mesa.py` takes explicit file paths (see its header).

## Environment

Python 3.11; numpy, pandas, scipy, scikit-learn, LightGBM and tqdm (`requirements.txt`). PyTorch is needed only for the CNN–BiLSTM sensitivity analysis in `11_posthoc_sensitivity.py`. The versions in `requirements.txt` are those of the reproducibility rerun; versions at the time of the primary run were not recorded separately.

## Run order

| Step | Script | Purpose | Test set |
|---|---|---|---|
| 1 | `03_audit_mesa.py`, `04_mesa_window_check.py` | Eligibility audit and window checks | – |
| 2 | `05_make_split.py`, `06_verify_split.py` | Stratified subject-level split and hash check | – |
| 3 | `07_prep_mesa.py` | Per-night actigraphy windows and PSG epoch labels | – |
| 4 | `08_route2_models.py --mode dev` | Development on the training set | not used |
| 5 | `08_route2_models.py --mode test --confirm-final --beta 0.1` | Frozen primary evaluation (refuses to rerun) | once |
| 6 | `08_route2_models.py --mode test --confirm-final --beta 0.1 --light` | Planned light-channel ablation | yes |
| 7 | `09_posthoc.py`, `10_descriptives.py` | Post-hoc references and descriptive tables | yes (post hoc) |
| 8 | `11_posthoc_sensitivity.py --confirm-posthoc` | Location correction, Cole–Kripke/Sadeh, CNN–BiLSTM, BMI check | yes (declared post hoc) |
| 9 | `12_train_checks.py` | Training-set checks and seed stability | not used |
| 10 | `13_window_audit.py` | Rest-segment audit | descriptive |
| 11 | `14_posthoc_window.py --confirm-posthoc` | Merged window (D1), within-window target (D2), epoch confusion matrix | yes (declared post hoc) |
| 12 | `15_supplement_stats.py`, `16_supplement_addendum.py` | Agreement, calibration, selection and subgroup summaries from existing outputs | reads outputs |
| 13 | `17_b0_coefficients_train.py` | Vendor recalibration coefficients | not used |

Scripts that use the test set refuse to run again if their outputs exist; the post-hoc scripts also require their section in `POSTHOC_LOG.md`.

## Verifying the declared hashes

Each script carries a three-line author header added for this release. `python verify_declared_hashes.py` removes the header and checks the remaining code against the SHA-256 hashes declared before each analysis was run (`FREEZE.md`, `POSTHOC_LOG.md`). `SHA256SUMS.txt` lists both hashes for every script.

## Contents

- `*.py`: analysis scripts (numbered in run order).
- `PREREGISTRATION_route2_v1.md`, `DEV_LOG.md`, `FREEZE.md`: analysis plan, development log and freeze record.
- `POSTHOC_LOG.md`, `POSTHOC_RESULTS.md`: post-hoc declarations (written before each run) and their results.
- `TEST_RESULTS.md`: summary written after the primary evaluation, kept as archived; later corrections are listed in `POSTHOC_RESULTS.md`.
- `OSF_REGISTRATION.md`: text of the retrospective OSF registration.
- `results/`: aggregate outputs only (metrics, summary tables, bootstrap summaries).

## Licence

To be chosen by the author before the repository is made public.
