#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - thong ke mo ta (hau kiem, research_mode=required, 01/12/2026).
T1: dac diem nguoi tham gia theo Train/Cal/Test (Table 1).
S8: coverage va do rong khoang tren Test theo gioi tinh (bien nsrr_sex cua MESA; SAGER).
Ket qua: results/route2_descriptives/ (table1.csv, sex_subgroups.csv). Khong ve hinh, khong kiem dinh."""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MESA = os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")
out = os.path.join(HERE, "results", "route2_descriptives"); os.makedirs(out, exist_ok=True)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv"))[["mesaid", "TST", "WASO", "ahi_a0h3"]]
H = pd.read_csv(os.path.join(MESA, "datasets", "mesa-sleep-harmonized-dataset-0.8.0.csv"), low_memory=False)
H.columns = [c.lower() for c in H.columns]; H = H.rename(columns={"nsrrid": "mesaid"})[["mesaid", "nsrr_age", "nsrr_sex", "nsrr_bmi"]]
I = pd.read_csv(os.path.join(HERE, "cache_mesa", "index.csv"))[["mesaid", "rest_min", "frac_psg_sleep_outside_rest"]]
D = sp.merge(au, on="mesaid").merge(H, on="mesaid", how="left").merge(I, on="mesaid", how="left")

rows = []
def med_iqr(x):
    x = pd.to_numeric(x, errors="coerce").dropna(); q = x.quantile([0.25, 0.5, 0.75])
    return f"{q[0.5]:.1f} ({q[0.25]:.1f}–{q[0.75]:.1f})"
def n_pct(mask):
    return f"{int(mask.sum())} ({100 * mask.mean():.1f})"
groups = [("All", D)] + [(s, D[D.split == s]) for s in ("train", "cal", "test")]
spec = [("n", lambda g: str(len(g))),
        ("Age, years, median (IQR)", lambda g: med_iqr(g.nsrr_age)),
        ("Female, n (%)", lambda g: n_pct(g.nsrr_sex.astype(str).str.lower() == "female")),
        ("BMI, kg/m2, median (IQR)", lambda g: med_iqr(g.nsrr_bmi)),
        ("BMI missing, n", lambda g: str(int(g.nsrr_bmi.isna().sum())))]
for r in ["white", "black or african american", "hispanic", "asian"]:
    spec.append((f"Race/ethnicity: {r}, n (%)", lambda g, r=r: n_pct(g.nsrr_race == r)))
for lab in ["<5", "5-15", "15-30", ">=30"]:
    spec.append((f"AHI (3%) {lab}/h, n (%)", lambda g, lab=lab: n_pct(g.ahi_stratum == lab)))
spec += [("AHI (3%), events/h, median (IQR)", lambda g: med_iqr(g.ahi_a0h3)),
         ("PSG TST, min, median (IQR)", lambda g: med_iqr(g.TST)),
         ("PSG WASO, min, median (IQR)", lambda g: med_iqr(g.WASO)),
         ("TST < 360 min, n (%)", lambda g: n_pct(g.TST < 360)),
         ("WASO > 60 min, n (%)", lambda g: n_pct(g.WASO > 60)),
         ("Actigraphy rest interval, min, median (IQR)", lambda g: med_iqr(g.rest_min)),
         ("PSG sleep outside rest interval >= 10%, n (%)", lambda g: n_pct(g.frac_psg_sleep_outside_rest >= 0.10))]
T1 = pd.DataFrame({name: {lab: f(g) for lab, f in spec} for name, g in groups})
T1.to_csv(os.path.join(out, "table1.csv"))
print(T1.to_string())

# S8: theo gioi tinh tren Test
P = pd.read_csv(os.path.join(HERE, "results", "route2_posthoc", "per_night_posthoc.csv"), index_col=0)
sex = D.set_index("mesaid").loc[P.index, "nsrr_sex"].astype(str).str.lower()
rows = []
for B in ["B0", "B2", "B3", "B4", "C0", "C0_demo", "C0_self"]:
    for t in ["TST", "WASO"]:
        for s in ["female", "male"]:
            m = (sex == s).to_numpy(); y = P[t].to_numpy()[m]
            lo, hi = P[f"{B}_{t}_lo"].to_numpy()[m], P[f"{B}_{t}_hi"].to_numpy()[m]
            cv = (y >= lo) & (y <= hi); a, b = wilson(cv.sum(), m.sum())
            rows.append(dict(method=B, target=t, sex=s, n=int(m.sum()), coverage=round(cv.mean(), 3), ci_low=round(a, 3), ci_high=round(b, 3),
                             width_median=round(float(np.median(hi - lo)), 1)))
S8 = pd.DataFrame(rows); S8.to_csv(os.path.join(out, "sex_subgroups.csv"), index=False)
print(S8.to_string(index=False))
