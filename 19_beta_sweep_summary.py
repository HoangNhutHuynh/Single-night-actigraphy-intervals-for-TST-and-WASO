#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - tong hop quet beta cua B4 (chi Train, che do dev cua 08). Khong dung Cal/Test.
Doc results/route2_dev*/summary.csv (bo light/quick/seed), lay B4 va B2 tham chieu; ghi results/route2_review/beta_sweep_train.csv.
Chay sau cac lenh: python 08_route2_models.py --mode dev --beta X
"""
import os, re, glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for d in sorted(glob.glob(os.path.join(HERE, "results", "route2_dev*"))):
    m = re.fullmatch(r"route2_dev(?:_beta([0-9.e-]+))?", os.path.basename(d))
    if not m or not os.path.exists(os.path.join(d, "summary.csv")):
        continue
    s = pd.read_csv(os.path.join(d, "summary.csv"))
    s = s[s.method.isin(["B4", "B2"])].assign(beta=float(m.group(1)) if m.group(1) else 1.0)
    rows.append(s)
S = pd.concat(rows).sort_values(["method", "target", "beta"])
B2 = S[S.method == "B2"].drop_duplicates(["target"])  # B2 khong phu thuoc beta
S = pd.concat([S[S.method == "B4"], B2.assign(beta=float("nan"))])
assert not S[S.method == "B4"].duplicated(["target", "beta"]).any()
os.makedirs(os.path.join(HERE, "results", "route2_review"), exist_ok=True)
S.to_csv(os.path.join(HERE, "results", "route2_review", "beta_sweep_train.csv"), index=False)
print(S[["method", "target", "beta", "coverage", "width_median", "winkler", "mae", "bias", "ES", "joint_cov"]].to_string(index=False))
