#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - bo sung mo ta cho Supplement sau phan bien vong 2 (POSTHOC_LOG muc 16). Khong fit mo hinh.

Chi doc ket qua da co:
  A1 Bland-Altman cho B1, B4 (bo sung vao S5; cung ham voi 15).
  A2 Dem khoang so voi nguong cho ca 6 phuong phap chinh, quy tac dau mut tuong minh:
     TST < 360: 'duoi' neu hi < 360, 'tren' neu lo >= 360, con lai 'vat qua'.
     WASO > 60: 'tren' neu lo > 60, 'duoi' neu hi <= 60, con lai 'vat qua'. Kem ty le dung phia.
  A3 Bang nhom con day du: n, k, coverage, Wilson CI, do rong trung vi; 6 phuong phap x AHI, chung toc, gioi.
  A4 Tom tat D1 (cua so gop): bias, ES, VS theo phuong phap; so sanh H1 va B2-C0 lay tu metrics.json D1.
Chay:  python 16_supplement_addendum.py --mesa E:\\Hoang\\mesa      Ket qua: results/route2_supplement/addendum.json
"""
import argparse, json, os, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s15", os.path.join(HERE, "15_supplement_stats.py")); s15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s15)
M6 = ["B0", "B1", "B2", "B3", "B4", "C0"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")); a = ap.parse_args()
    out = os.path.join(HERE, "results", "route2_supplement"); rng = np.random.default_rng(16); R = {}
    per = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0)

    R["bland_altman_B1_B4"] = {f"{B}_{t}": s15.bland_altman(per[f"{B}_{t}_pt"].to_numpy(float), per[t].to_numpy(float), rng)
                               for B in ("B1", "B4") for t in ("TST", "WASO")}

    cr = {}
    for B in M6:
        lo, hi, y = per[f"{B}_TST_lo"], per[f"{B}_TST_hi"], per.TST
        below, above = hi < 360, lo >= 360
        cr[f"{B}_TST"] = dict(span=int((~below & ~above).sum()), below=int(below.sum()), above=int(above.sum()),
                              below_correct=int((below & (y < 360)).sum()), above_correct=int((above & (y >= 360)).sum()))
        lo, hi, y = per[f"{B}_WASO_lo"], per[f"{B}_WASO_hi"], per.WASO
        above, below = lo > 60, hi <= 60
        cr[f"{B}_WASO"] = dict(span=int((~below & ~above).sum()), below=int(below.sum()), above=int(above.sum()),
                               below_correct=int((below & (y <= 60)).sum()), above_correct=int((above & (y > 60)).sum()))
    R["threshold_crossing"] = cr

    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv")).set_index("mesaid")
    H = pd.read_csv(os.path.join(a.mesa, "datasets", "mesa-sleep-harmonized-dataset-0.8.0.csv"), low_memory=False)
    H.columns = [c.lower() for c in H.columns]; H = H.set_index("nsrrid")
    G = pd.DataFrame(index=per.index); G["ahi"] = sp.loc[per.index, "ahi_stratum"]; G["race"] = sp.loc[per.index, "nsrr_race"]
    G["sex"] = H.reindex(per.index)["nsrr_sex"].astype(str).str.lower()
    rows = []
    for col in ("ahi", "race", "sex"):
        for g, idx in G.groupby(col).groups.items():
            for B in M6:
                for t in ("TST", "WASO"):
                    y = per.loc[idx, t]; lo = per.loc[idx, f"{B}_{t}_lo"]; hi = per.loc[idx, f"{B}_{t}_hi"]
                    k = int(((y >= lo) & (y <= hi)).sum()); n = len(idx); ci = wilson(k, n)
                    rows.append(dict(factor=col, group=g, method=B, target=t, n=n, k=k, coverage=k / n, ci_lo=ci[0], ci_hi=ci[1],
                                     width_median=float((hi - lo).median())))
    S = pd.DataFrame(rows); S.round(3).to_csv(os.path.join(out, "TableS_subgroups_full.csv"), index=False)
    m30 = S[(S.factor == "ahi") & (S.group == ">=30")]
    R["ahi30_coverage"] = {f"{r.method}_{r.target}": round(r.coverage, 3) for r in m30.itertuples()}
    R["min_cell"] = S.loc[S.coverage.idxmin()].to_dict()

    M = json.load(open(os.path.join(HERE, "results", "route2_posthoc_window", "D1_merged", "metrics.json")))
    R["D1_methods"] = {B: dict(bias_TST=v["TST"]["bias"], bias_WASO=v["WASO"]["bias"], ES=v.get("energy_score"), VS=v.get("variogram_score"))
                       for B, v in M["methods"].items()}
    R["D1_comparisons"] = M["comparisons"]
    json.dump(R, open(os.path.join(out, "addendum.json"), "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("threshold_crossing", "ahi30_coverage", "min_cell")}, indent=0, default=str))


if __name__ == "__main__":
    main()
