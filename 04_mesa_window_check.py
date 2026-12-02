#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Kiem tra cua so nam giuong tu actigraphy (REST/REST-S cua Actiware) so voi dem PSG, cho nhom 1.771 nguoi.
Chi doc actigraphy + bang bien; khong doc EDF. Ghi results/mesa_window_check.csv."""
import os, sys, numpy as np, pandas as pd
from tqdm import tqdm
M = os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")
A = pd.read_csv("results/mesa_audit.csv"); C = A[A.psg_night_ok & A.TST.notna() & A.WASO.notna()]
ov = pd.read_csv(os.path.join(M, "overlap", "mesa-actigraphy-psg-overlap.csv")); start = dict(zip(ov.mesaid, ov.line))
rows = []
for mid, tib in tqdm(list(zip(C.mesaid, C.TIB)), file=sys.stdout):
    x = pd.read_csv(os.path.join(M, "actigraphy", f"mesa-sleep-{mid:04d}.csv"), usecols=["line", "interval", "wake", "offwrist"])
    s0 = start[mid]; n = int(np.ceil(tib * 2)); psg = (x.line >= s0) & (x.line < s0 + n)
    rest = x.interval.astype(str).str.upper().str.startswith("REST").to_numpy()
    # doan REST lien tuc co giao voi dem PSG
    lab = np.cumsum(np.r_[1, np.diff(rest.astype(int)) != 0]); seg = pd.Series(lab)[rest & psg.to_numpy()]
    r = dict(mesaid=mid, tib_psg=tib)
    if len(seg):
        k = seg.value_counts().idxmax(); w = lab == k
        r.update(rest_min=w.sum() / 2, rest_start_off=(x.line[w].min() - s0) / 2, rest_end_off=(x.line[w].max() - (s0 + n - 1)) / 2,
                 psg_in_rest=(w & psg.to_numpy()).sum() / psg.sum(),
                 act_tst_rest=float((x.wake[w] == 0).sum() / 2), wake_missing=float(x.wake[w].isna().mean()))
    rows.append(r)
R = pd.DataFrame(rows).merge(C[["mesaid", "TST", "WASO", "SOL"]], on="mesaid")
R.to_csv("results/mesa_window_check.csv", index=False)
print(R.describe().round(2).T[["count", "mean", "50%", "min", "max"]].to_string())
ok = R.rest_min.notna()
print("co doan REST giao dem PSG:", ok.sum(), "/", len(R))
print("PSG nam >=90% trong REST:", (R.psg_in_rest >= 0.9).sum())
e = R.act_tst_rest - R.TST; print("Actiware TST (trong REST) - PSG TST: bias %.1f, SD %.1f, MAE %.1f, r %.2f" % (e.mean(), e.std(), e.abs().mean(), R[["act_tst_rest", "TST"]].corr().iloc[0, 1]))
for t in (30, 45, 60, 90): print(f"WASO > {t}: {(R.WASO > t).mean():.1%}")
for t in (300, 330, 360, 390): print(f"TST < {t}: {(R.TST < t).mean():.1%}")
