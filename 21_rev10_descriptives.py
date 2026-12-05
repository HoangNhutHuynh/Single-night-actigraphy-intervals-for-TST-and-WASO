#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - mo ta bo sung cho rev10 (POSTHOC_LOG muc 21). Chi doc output da luu; khong fit mo hinh, khong ve hinh.
  E1 D3: hieu nang theo ti le ban ghi PSG nam trong cua so D3 (< 0.5 vs >= 0.5): coverage, MAE, median width, Winkler (6 phuong phap).
  E2 D3: ES/VS ghep cap B4 - B3 va B4 - B1 (bootstrap theo nguoi, 2000 lan), nhu cac cau hinh khac.
  E3 Kiem tra khoang rong (lo > hi) trong moi per_night da luu (chinh, D1, D2, D3, tai lap, sensitivity).
  E4 Khoang hep nhat sau khi cat can duoi tai 0, xet ca 6 phuong phap (phan tich chinh).
Chay: python 21_rev10_descriptives.py      Ket qua: results/route2_review/rev10_descriptives.json
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RS = os.path.join(HERE, "results")
M6 = ["B0", "B1", "B2", "B3", "B4", "C0"]; T = ["TST", "WASO"]; N_BOOT = 2000


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def boot(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def main():
    rng = np.random.default_rng(21); R = {}
    P3 = pd.read_csv(os.path.join(RS, "route2_posthoc_review", "d3_per_night.csv"), index_col=0)
    W3 = pd.read_csv(os.path.join(RS, "route2_posthoc_review", "d3_windows.csv")).set_index("mesaid").loc[P3.index]
    grp = np.where(W3.frac_psg_covered < 0.5, "lt50", "ge50")
    E1 = {}
    for g in ("lt50", "ge50"):
        S = P3[grp == g]
        for B in M6:
            for t in T:
                y, lo, hi, pt = S[t], S[f"{B}_{t}_lo"], S[f"{B}_{t}_hi"], S[f"{B}_{t}_pt"]; cov = (y >= lo) & (y <= hi)
                E1[f"{g}|{B}|{t}"] = dict(n=int(len(S)), coverage=float(cov.mean()), ci=wilson(int(cov.sum()), len(S)), mae=float((pt - y).abs().mean()),
                                         width_median=float((hi - lo).median()), winkler=float(S[f"{B}_{t}_winkler"].mean()))
    R["E1_D3_by_psg_coverage"] = E1
    R["E2_D3_joint_scores"] = {f"{s}_B4_minus_{o}": boot(P3[f"B4_{s}"] - P3[f"{o}_{s}"], rng) for s in ("ES", "VS") for o in ("B3", "B1")}
    R["E2_D3_joint_scores"]["means"] = {f"{B}_{s}": float(P3[f"{B}_{s}"].mean()) for B in ("B0", "B1", "B3", "B4") for s in ("ES", "VS")}
    files = {"primary": ("route2_test_beta0.1", "per_night.csv"), "D1": ("route2_posthoc_window", "D1_merged", "per_night.csv"),
             "D2": ("route2_posthoc_window", "D2_within", "per_night.csv"), "D3": ("route2_posthoc_review", "d3_per_night.csv"),
             "reproduced": ("route2_posthoc_review", "reproduced_per_night.csv"), "sensitivity": ("route2_posthoc_sensitivity", "per_night.csv")}
    E3 = {}
    for k, f in files.items():
        P = pd.read_csv(os.path.join(RS, *f), index_col=0); los = [c for c in P.columns if c.endswith("_lo")]
        E3[k] = dict(n_interval_columns=len(los), n_empty=int(sum((P[c] > P[c[:-3] + "_hi"]).sum() for c in los)),
                     min_width=float(min((P[c[:-3] + "_hi"] - P[c]).min() for c in los)))
    R["E3_empty_intervals"] = E3
    P0 = pd.read_csv(os.path.join(RS, "route2_test_beta0.1", "per_night.csv"), index_col=0)
    R["E4_narrowest_clipped"] = {t: min(((P0[f"{B}_{t}_hi"] - P0[f"{B}_{t}_lo"].clip(lower=0)).min(), B) for B in M6) for t in T}
    json.dump(R, open(os.path.join(RS, "route2_review", "rev10_descriptives.json"), "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("E2_D3_joint_scores", "E3_empty_intervals", "E4_narrowest_clipped")}, indent=1, default=str))
    for k, v in E1.items():
        if "|B2|" in k or "|C0|" in k: print(k, v)


if __name__ == "__main__":
    main()
