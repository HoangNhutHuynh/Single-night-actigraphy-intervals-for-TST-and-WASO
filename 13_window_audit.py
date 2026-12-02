#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - kiem toan cua so nghi (tra loi phan bien vong 1, F2/M3). Mo ta, khong fit mo hinh.

Voi moi nguoi trong phan vung: cac doan lien tuc co interval bat dau bang REST (REST hoac REST-S) giao voi cua so PSG
(dong overlap + time_bed5, nhu 07_prep_mesa.py). Bao cao: so doan ung vien, thanh phan REST/REST-S cua doan da chon,
ty le chong lan voi cua so PSG, va so doan REST* co cung daybynoon voi doan da chon (chon theo ngay lich, khong dung PSG).
Chay theo khoi:  python 13_window_audit.py --mesa E:\\Hoang\\mesa --part 0 --nparts 3   (roi --merge)
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "route2_window_audit")


def one(m, mesa, ov, tib):
    x = pd.read_csv(os.path.join(mesa, "actigraphy", f"mesa-sleep-{m:04d}.csv"), usecols=["line", "interval", "daybynoon"], low_memory=False)
    s0 = int(ov.loc[m, "line"]); n_psg = int(np.ceil((tib.get(m, np.nan) if np.isfinite(tib.get(m, np.nan)) else 480.0) * 2))
    psg = ((x.line >= s0) & (x.line < s0 + n_psg)).to_numpy()
    iv = x.interval.astype(str).str.upper(); rest = iv.str.startswith("REST").to_numpy()
    lab = np.cumsum(np.r_[1, np.diff(rest.astype(int)) != 0])
    ov_counts = pd.Series(lab[rest & psg]).value_counts()
    if ov_counts.empty:
        return dict(mesaid=m, status="no_rest")
    best = ov_counts.idxmax(); w = lab == best; seg = iv[w]
    day = x.daybynoon[w].mode().iloc[0]
    same_day = len(set(lab[rest & (x.daybynoon.to_numpy() == day)]))
    return dict(mesaid=m, status="ok", n_candidates=int(len(ov_counts)), n_epochs=int(w.sum()),
                n_rest=int((seg == "REST").sum()), n_rest_s=int((seg == "REST-S").sum()),
                starts_rest=bool(seg.iloc[0] == "REST"), ends_rest=bool(seg.iloc[-1] == "REST"),
                frac_psg_window_covered=float((w & psg).sum() / max(psg.sum(), 1)),
                frac_segment_in_psg=float((w & psg).sum() / w.sum()),
                second_overlap_epochs=int(ov_counts.iloc[1]) if len(ov_counts) > 1 else 0,
                n_rest_segments_same_daybynoon=int(same_day))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mesa", default=r"E:\Hoang\mesa")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
    if a.merge:
        D = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT)) if f.startswith("part")]).merge(sp[["mesaid", "split"]], on="mesaid")
        D.to_csv(os.path.join(OUT, "window_audit.csv"), index=False); ok = D[D.status == "ok"]
        def summ(d):
            return dict(n=int(len(d)), multiple_candidates=int((d.n_candidates > 1).sum()),
                        n_rest_s_zero=int((d.n_rest_s == 0).sum()), median_frac_rest_s=float((d.n_rest_s / d.n_epochs).median()),
                        frac_starts_with_rest=float(d.starts_rest.mean()), frac_ends_with_rest=float(d.ends_rest.mean()),
                        median_psg_window_covered=float(d.frac_psg_window_covered.median()),
                        median_segment_in_psg=float(d.frac_segment_in_psg.median()),
                        single_rest_segment_same_day=int((d.n_rest_segments_same_daybynoon == 1).sum()))
        res = dict(all=summ(ok), test=summ(ok[ok.split == "test"]), status=D.status.value_counts().to_dict())
        json.dump(res, open(os.path.join(OUT, "window_audit.json"), "w"), indent=1); print(json.dumps(res, indent=1)); return
    ov = pd.read_csv(os.path.join(a.mesa, "overlap", "mesa-actigraphy-psg-overlap.csv")).set_index("mesaid")
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv")); tib = dict(zip(au.mesaid, au.TIB))
    ids = sp.mesaid.tolist()[a.part::a.nparts]
    rows = [one(m, a.mesa, ov, tib) for m in tqdm(ids, file=sys.stdout, mininterval=10)]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"part{a.part}_of{a.nparts}.csv"), index=False)


if __name__ == "__main__":
    main()
