# Preregistration — Route 2 (MESA)
## Joint night-level uncertainty for wrist-actigraphy total sleep time and wake after sleep onset in community-dwelling older adults

**Version:** 1.0 (draft for locking) · **Date:** 2026-12-01 · **Author:** Hoang Nhut Huynh
**Target journal:** IEEE Journal of Biomedical and Health Informatics (secondary: International Journal of Medical Informatics)
**Working folder:** `E:\Hoang\pilot_route2`
**Status:** No model has been trained on MESA for this study. The test partition has not been opened.

---

## 1. Background and question

Wrist actigraphy is used to estimate total sleep time (TST) and wake after sleep onset (WASO) for individual patients, but validation studies report population-level agreement (bias, limits of agreement) rather than calibrated uncertainty for one person's night. In a pilot on DREAMT (100 sleep-clinic patients, Empatica E4), 90% prediction intervals for TST were 163–185 min wide versus 231 min without any model (`PILOT_REPORT.md`).

**Primary question.** On one held-out night, can a wrist-actigraphy model give a joint predictive distribution for (TST, WASO) that is better calibrated and sharper than (a) the device vendor's sleep/wake output, (b) independent per-epoch sampling, and (c) conformal regions built on night-level point predictions?

**Secondary question.** Are the resulting intervals narrow enough to be used for individual decisions, and is calibration maintained across AHI strata and racial/ethnic groups?

## 2. Data

**Source.** MESA Sleep exam 5 (NSRR), dataset release 0.8.0; actigraphy epoch files (Actiwatch Spectrum, 30-s epochs); NSRR actigraphy–PSG overlap file; PSG hypnograms from `annotations-events-nsrr` XML.

**Inclusion (applied in `03_audit_mesa.py`, `04_mesa_window_check.py`, `05_make_split.py`):**
1. Actigraphy file exists and has a row in the NSRR overlap file (1,835).
2. Off-wrist ≤ 5% of epochs inside the PSG window. The window starts at the overlap line and lasts `time_bed5` minutes; if `time_bed5` is missing, 8 h is used (2 participants). Result: 1,773.
3. `slpprdp5` (TST) and `waso5` (WASO) are non-missing (1,771).
4. An Actiware REST/REST-S segment intersects the PSG window (1,762).
5. An NSRR XML hypnogram is available (1,761).

**Final cohort: n = 1,761.**

**Variables not used as endpoints.**
- **SOL (`slp_lat5`):** available for only 846/1,771 participants. Where it is missing, TIB − TST − WASO ≈ 0 (median 0), meaning lights-out was not recorded and the in-bed period starts at sleep onset. Missingness differs by group (Black participants 308/503 missing vs White participants 299/632). SOL is therefore excluded from all confirmatory analyses.
- **SE (`slp_eff5`):** excluded for the same reason (its denominator is undefined without lights-out).

## 3. Prior use of MESA by the same author (disclosure)

| Project | What was accessed | Overlap with this cohort |
|---|---|---|
| PRISM-O2 | Locked dev/test split of 2,054 participants (oximetry and hypoxic-burden outcomes); dev partition analysed | All participants are assigned to PRISM-O2 dev or test |
| LACE-Sleep | ECG-derived heart-rate cache for 1,970 participants; draft model runs | 1,691/1,771 |

Pre-agreed rule: if removing previously used IDs would leave fewer than 500 test participants, IDs are not removed. Instead the study (i) trains every model from scratch, (ii) reuses no weights, features, hyperparameters or code paths from PRISM-O2 or LACE-Sleep, and (iii) uses a new partition locked by SHA-256 before any modelling. Removing previously used IDs leaves 27 participants, so the second branch applies.

This study uses a different modality (wrist actigraphy) and different outcomes (TST, WASO) from both earlier projects.

## 4. Analyses run before locking (disclosure)

The following were computed on the full cohort, including the future test participants, before the partition was created. All are descriptive and involve no fitted model.
- Prevalence of candidate outcome thresholds: WASO > 30 min 89.0%, > 45 min 76.1%, > 60 min 63.8%, > 90 min 43.0%; TST < 300 min 20.8%, < 330 min 31.4%, < 360 min 45.3%, < 390 min 63.0%.
- Agreement of the vendor (Actiware) sleep/wake output summed within the REST segment with PSG TST: bias +44.8 min, SD 100.3 min, MAE 81.3 min, r = 0.51.
- Position of the REST segment relative to the PSG window: the REST segment starts a median 78 min after the PSG recording starts; a median 82% of the PSG window falls inside REST.

## 5. Partition (locked)

- Script: `05_make_split.py`; seed 20261201.
- Stratified by race/ethnicity (`nsrr_race`) × AHI stratum (`ahi_a0h3`: < 5, 5–15, 15–30, ≥ 30).
- **Train 883 · Calibration 350 · Test 528.**
- `splits/route2_split_v1.csv` SHA-256: `afb33f8c86bfc3c19c03457f47559c21244816305db74b7d9106bead92bdbfe0`
- `splits/route2_test_ids_v1.txt` SHA-256: `ec37f6b39d228ef2ccd893c4c61f2c7bfe400a1c95afc3b9c46c4691aaea183a`
- Test composition: Asian 60, Black 150, Hispanic 129, White 189; AHI < 5: 106, 5–15: 165, 15–30: 134, ≥ 30: 123.

**Rules**
- All model selection, hyperparameter tuning and early stopping use 5-fold subject-level CV inside Train only.
- Calibration (temperature, HMM transition matrix and conformal quantiles) uses Calibration only.
- Test is evaluated exactly once, after the full pipeline is frozen and its code hash is recorded in `FREEZE.md`.
- Any fitted normalisation (scalers, quantile maps) is fitted on Train only.

## 6. Inputs and analysis window

- **Primary input:** wrist activity counts (`activity`, 30-s epochs) from the Actiwatch.
- **Secondary input (ablation):** the device's ambient light channels (`whitelight`, `redlight`, `greenlight`, `bluelight`).
- **Not used as model input:** PSG signals, PSG lights-out or PSG recording start, the vendor `wake` column (used only as baseline B0), finger PPG, oximetry.
- **Analysis window:** the single Actiware REST/REST-S segment with the largest overlap with the PSG window. The PSG window is used only to identify which night is the study night, never to set the segment boundaries.
- **Accepted limitation:** PSG sleep outside the REST segment counts as error. Its size is reported, using the XML hypnogram, as the share of PSG sleep that falls outside REST.

## 7. Targets

- **Night level:** PSG TST (`slpprdp5`) and WASO (`waso5`), in minutes.
- **Epoch level (for training the epoch model only):** sleep/wake from the NSRR XML hypnogram, aligned to actigraphy epochs via the overlap line.
- **Binary clinical thresholds:**
  - Short sleep: TST < 360 min (prevalence 45.3%).
  - Fragmented sleep: WASO > 60 min (prevalence 63.8%).
  - WASO > 30 min is reported descriptively only. Its 89% prevalence falls outside the pre-agreed 15–85% range for a calibration endpoint.

## 8. Methods compared

All methods use the same inputs, the same Train/Calibration data and the same frozen epoch model where applicable.

| ID | Method | Output |
|---|---|---|
| B0 | Vendor: Actiware sleep/wake summed in the REST segment, then a linear recalibration and split-conformal interval fitted on Calibration | Marginal intervals; joint region as the product of the two |
| B1 | Calibrated epoch model with independent per-epoch Bernoulli sampling (2,000 hypnograms per night) | Joint sample of (TST, WASO) |
| B2 | Univariate night-level conformalized quantile regression (LightGBM on night summaries), one model per target | Marginal intervals |
| B3 | Multivariate conformal region on night-level point predictions (max of standardised absolute residuals) | Joint rectangle |
| B4 (proposed) | Same calibrated epoch model as B1, decoded with a two-state HMM (transition matrix fitted on Calibration). Posterior hypnograms are drawn by forward-filtering backward-sampling (2,000 per night), and night-level conformal adjustment of the joint sample is fitted on Calibration | Joint sample of (TST, WASO) |
| C0 | No-wearable reference: night-level model with age, sex, BMI and REST-segment duration only, plus CQR | Marginal intervals |

- **Epoch model:** LightGBM on rolling summaries of the inputs (window lengths fixed in `FREEZE.md` after Train-CV). Probabilities are temperature-scaled on Calibration.
- **Threshold probabilities:** for B1 and B4, read from the joint sample; for B2, B3 and C0, from a direct logistic model on the same night features, fitted on Train and Platt-calibrated on Calibration.

## 9. Hypotheses and endpoints (Test, n = 528)

**H1 — joint distribution (primary).**
- B4 has a lower mean Energy Score than B1 and than B3.
- B4 has a lower mean Variogram Score (p = 0.5) than B1 and than B3.
- Scores are computed on (TST, WASO), each divided by its Train SD.
- Inference: paired subject-level bootstrap (2,000 resamples) of the mean difference, Holm correction across the four comparisons (two scores × two comparators).
- H1 is supported if both comparisons against B1 are significant for at least one score, and B4 is not significantly worse than B3 on either score.

**H2 — coverage (co-primary, non-comparative).**
- Marginal 90% intervals of B4 have coverage within [0.87, 0.93] for TST and for WASO.
- Coverage is ≥ 0.85 in each AHI stratum and each race/ethnicity group. With 60–189 per group this is descriptive; groups are reported with Wilson 95% CIs, and no superiority claims are made.

**H3 — usefulness (descriptive, pre-committed thresholds).**
- An interval is called clinically usable if the median 90% interval width is ≤ 90 min for TST and ≤ 60 min for WASO.
- Widths are reported for all methods.
- Failing these thresholds is a reportable primary finding, not a reason to change the analysis.

**H4 — threshold calibration (secondary).**
- For TST < 360 and WASO > 60: calibration intercept and slope, Brier score, ECE (15 equal-mass bins) and AUROC.
- B4 is compared with the direct logistic model by paired bootstrap of the Brier score difference.

**Other secondary analyses**
- Univariate interval score (Winkler) per target for all methods.
- Bland–Altman bias and limits of agreement of point estimates.
- Share of PSG sleep outside the REST segment.
- Ablation: B4 without HMM; B4 without night-level conformal; activity only vs activity plus light.

## 10. Pre-committed decision rules

1. If B4 ties or is worse than B2 on the TST Winkler score (paired CI includes 0, or |Δ| < 2 min), the paper states that night-level CQR is sufficient for single-metric intervals, and B4's claim is limited to the joint distribution (H1).
2. If B4 does not beat B1 under H1, the paper reports that temporal structure adds no value for night-level uncertainty in this cohort. No architecture change is made after Test is opened.
3. If the no-wearable reference C0 has a Winkler score within 5% of B4 for TST, this is reported as the main limitation of wrist actigraphy for individual TST estimation.

## 11. Sample size

- Test n = 528 gives a Wilson 95% half-width of about ±0.026 for a coverage of 0.90.
- AHI strata (106–165) give about ±0.045–0.057.
- Race/ethnicity groups (60–189) give about ±0.043–0.076; groups are descriptive only.

## 12. Deviations from the earlier draft plan (recorded before locking)

- Endpoints reduced from (TST, SOL, WASO, SE) to (TST, WASO), because SOL and SE are missing in a way that depends on race/ethnicity.
- The WASO threshold was changed from 30 to 60 min because of its 89% prevalence.
- DREAMT, Walch and BIDSleep are not part of this study. DREAMT pilot results belong to the separate controlled-evaluation manuscript.
- The finger-PPG arm is dropped from the confirmatory analysis, because EDFs are available for only 811/1,761 participants. It may be added as an exploratory analysis, labelled as such.

## 13. Software and reporting

- Python; LightGBM; code released openly (MESA data are not redistributed, per the NSRR data use agreement).
- Reporting follows TRIPOD+AI and the consumer sleep-technology validation framework (Menghini et al., 2021).

## 14. Files

| File | Purpose |
|---|---|
| `03_audit_mesa.py` → `results/mesa_audit.csv` | Inclusion steps 1–3 |
| `04_mesa_window_check.py` → `results/mesa_window_check.csv` | REST segment, vendor baseline descriptives |
| `05_make_split.py` → `splits/route2_split_v1.csv`, `.json`, `route2_test_ids_v1.txt` | Locked partition |
| `MESA_AUDIT.md` | Audit summary |
| `FREEZE.md` (to be written) | Final pipeline hash before Test |
