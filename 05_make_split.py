#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Tao va khoa phan vung train/cal/test (50/20/30) cho Lo trinh 2 tren MESA.
Phan tang theo chung toc (nsrr_race) x 4 tang AHI (ahi_a0h3). Chay MOT lan; neu file da ton tai thi chi kiem tra hash."""
import glob, hashlib, json, os, re, sys
import numpy as np, pandas as pd
M = os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"); SEED = 20261201; OUT = "splits/route2_split_v1.csv"
if os.path.exists(OUT):
    print("da ton tai, SHA-256:", hashlib.sha256(open(OUT, "rb").read()).hexdigest()); sys.exit(0)
A = pd.read_csv("results/mesa_audit.csv"); W = pd.read_csv("results/mesa_window_check.csv")
xml = {int(re.findall(r"\d+", os.path.basename(f))[-1]) for f in glob.glob(os.path.join(M, "polysomnography", "annotations-events-nsrr", "*.xml"))}
C = A[A.psg_night_ok & A.TST.notna() & A.WASO.notna()][["mesaid", "ahi_a0h3"]]
C = C[C.mesaid.isin(W.loc[W.rest_min.notna(), "mesaid"]) & C.mesaid.isin(xml)]
H = pd.read_csv(os.path.join(M, "datasets", "mesa-sleep-harmonized-dataset-0.8.0.csv"), low_memory=False)
H.columns = [c.lower() for c in H.columns]; H = H.rename(columns={"nsrrid": "mesaid"})[["mesaid", "nsrr_race"]]
C = C.merge(H, on="mesaid", how="left")
C["ahi_stratum"] = pd.cut(C.ahi_a0h3, [-1, 4.999, 14.999, 29.999, 9999], labels=["<5", "5-15", "15-30", ">=30"]).astype(str)
C["stratum"] = C.nsrr_race.fillna("unknown") + "|" + C.ahi_stratum
rng = np.random.default_rng(SEED); C["split"] = ""
for _, g in C.groupby("stratum"):
    idx = rng.permutation(g.index.to_numpy()); n = len(idx); a = int(round(0.5 * n)); b = a + int(round(0.2 * n))
    C.loc[idx[:a], "split"] = "train"; C.loc[idx[a:b], "split"] = "cal"; C.loc[idx[b:], "split"] = "test"
C = C.sort_values("mesaid")[["mesaid", "split", "nsrr_race", "ahi_stratum"]]
os.makedirs("splits", exist_ok=True); C.to_csv(OUT, index=False, lineterminator="\n")
h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
test_ids = "\n".join(str(i) for i in C.loc[C.split == "test", "mesaid"]) + "\n"
open("splits/route2_test_ids_v1.txt", "w", newline="\n").write(test_ids)
ht = hashlib.sha256(test_ids.encode()).hexdigest()
info = dict(seed=SEED, n=len(C), counts=C.split.value_counts().to_dict(), sha256_split=h, sha256_test_ids=ht,
            by_split_race=C.groupby(["split", "nsrr_race"]).size().unstack(fill_value=0).to_dict(),
            by_split_ahi=C.groupby(["split", "ahi_stratum"]).size().unstack(fill_value=0).to_dict())
json.dump(info, open("splits/route2_split_v1.json", "w"), indent=1, default=int)
print(json.dumps(info, indent=1, default=int))
