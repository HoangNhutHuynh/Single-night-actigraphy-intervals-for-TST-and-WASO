#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Kiem toan MESA cho Lo trinh 2 (chay tren may luu MESA). CHUA duoc chay thu tren du lieu that:
ten cot duoc do theo danh sach ung vien, script in ra cot nao da khop - hay doc dong do truoc khi tin ket qua.

Vi du:
  python 03_audit_mesa.py --dataset E:/Hoang/mesa/datasets/mesa-sleep-dataset-0.7.0.csv ^
      --act-dir E:/Hoang/mesa/actigraphy --overlap E:/Hoang/mesa/overlap/mesa-actigraphy-psg-overlap.csv ^
      --blacklist blacklist_mesaid.txt --out mesa_audit.csv
"""
import argparse, glob, hashlib, os, re, sys
import numpy as np
import pandas as pd
from tqdm import tqdm

CAND = {  # ung vien ten cot (chu thuong); cot dau tien tim thay se duoc dung
    "TST": ["slpprdp5", "nsrr_tst_f1", "slpprdp"],
    "SE": ["slp_eff5", "nsrr_ttleffsp_f1", "slpeffp5", "slp_eff"],
    "SOL": ["slp_lat5", "nsrr_ttllatsp_f1", "slplatp5", "slp_lat"],
    "WASO": ["waso5", "nsrr_waso_f1", "waso"],
    "TIB": ["time_bed5", "nsrr_ttldursp_f1", "timebedp5"],
    "REC": ["rcrdtime5", "nsrr_ttldurrp_f1", "rcrdtime"],   # tong thoi luong ghi PSG (phut), neu co
}
AHI_RULES = ["ahi_a0h3", "ahi_a0h3a", "ahi_a0h4", "ahi_a0h4a", "nsrr_ahi_hp3u", "nsrr_ahi_hp3r_aasm15", "nsrr_ahi_hp4u_aasm15"]


def pick(cols, key):
    for c in CAND[key]:
        if c in cols:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--act-dir", required=True)
    ap.add_argument("--overlap", required=True); ap.add_argument("--blacklist"); ap.add_argument("--out", default="mesa_audit.csv")
    ap.add_argument("--max-offwrist", type=float, default=0.05)
    a = ap.parse_args()

    black = set()
    if a.blacklist and os.path.exists(a.blacklist):
        raw = open(a.blacklist, "rb").read()
        black = {int(x) for x in re.findall(r"\d+", raw.decode(errors="ignore"))}
        print(f"[blacklist] {len(black)} ID | SHA-256 {hashlib.sha256(raw).hexdigest()}")

    df = pd.read_csv(a.dataset, low_memory=False); df.columns = [c.lower() for c in df.columns]
    df["mesaid"] = pd.to_numeric(df["mesaid"], errors="coerce"); df = df.dropna(subset=["mesaid"]); df["mesaid"] = df["mesaid"].astype(int)
    var = {k: pick(set(df.columns), k) for k in CAND}
    print("[cot da khop]", var)
    for k, v in var.items():
        if v is None:
            hint = [c for c in df.columns if re.search({"TST": "slpprd|tst", "SE": "eff", "SOL": "lat", "WASO": "waso", "TIB": "bed|dursp", "REC": "rcrd|durrp"}[k], c)][:12]
            print(f"  !! khong tim thay cot cho {k}; cac cot gan giong: {hint}")

    ov = pd.read_csv(a.overlap); ov.columns = [c.lower() for c in ov.columns]
    print("[overlap] cot:", list(ov.columns), "| so nguoi:", ov["mesaid"].nunique())
    start = dict(zip(ov["mesaid"].astype(int), pd.to_numeric(ov["line"], errors="coerce")))
    dur_col = var["REC"] or var["TIB"]          # uu tien tong thoi luong ghi PSG; neu khong co thi dung thoi gian nam giuong
    print(f"[cua so PSG] do dai lay tu cot: {dur_col} (None = gan 8 gio cho moi nguoi)")
    tib = dict(zip(df["mesaid"], pd.to_numeric(df[dur_col], errors="coerce"))) if dur_col else {}
    ahi_cols = [c for c in AHI_RULES if c in df.columns]
    print("[AHI] cac bien co san:", ahi_cols)

    rows = []
    files = sorted(glob.glob(os.path.join(a.act_dir, "*.csv")))
    for fp in tqdm(files, desc="actigraphy", file=sys.stdout):
        m = re.findall(r"(\d+)", os.path.basename(fp))
        if not m:
            continue
        mid = int(m[-1])
        try:
            x = pd.read_csv(fp, low_memory=False)
        except Exception as e:
            rows.append(dict(mesaid=mid, status=f"read_error:{e}")); continue
        x.columns = [c.lower() for c in x.columns]
        if "activity" not in x.columns or "line" not in x.columns:
            rows.append(dict(mesaid=mid, status="missing_columns")); continue
        off = pd.to_numeric(x.get("offwrist", 0), errors="coerce").fillna(1).to_numpy() if "offwrist" in x.columns else np.zeros(len(x))
        worn = (off == 0) & x["activity"].notna().to_numpy()
        # so dem hop le: >= 4 gio (480 epoch 30 s) REST/REST-S co deo, gom theo ngay tinh tu giua trua
        n_nights = np.nan
        if "interval" in x.columns and "daybynoon" in x.columns:
            rest = x["interval"].astype(str).str.upper().str.startswith("REST").to_numpy() & worn
            n_nights = int((pd.Series(rest).groupby(x["daybynoon"].to_numpy()).sum() >= 480).sum())
        r = dict(mesaid=mid, status="ok", n_valid_rest_nights=n_nights, has_overlap=mid in start and np.isfinite(start.get(mid, np.nan)))
        if r["has_overlap"]:
            known = np.isfinite(tib.get(mid, np.nan))
            n_ep = int(np.ceil((tib[mid] if known else 480.0) * 2))   # phut -> epoch 30 s; khop theo gia tri cot `line`, khong theo vi tri mang
            r["psg_window_fallback_8h"] = not known
            w = (x["line"] >= start[mid]) & (x["line"] < start[mid] + n_ep)
            r["psg_epochs_expected"] = n_ep; r["psg_epochs_found"] = int(w.sum())
            r["psg_offwrist_frac"] = float(1 - worn[w.to_numpy()].mean()) if w.any() else 1.0
        rows.append(r)
    A = pd.DataFrame(rows)
    A["psg_night_ok"] = (A.get("has_overlap", False) == True) & (A["psg_epochs_found"] >= 0.9 * A["psg_epochs_expected"]) & (A["psg_offwrist_frac"] <= a.max_offwrist)
    A["blacklisted"] = A["mesaid"].isin(black)
    keep = [v for v in var.values() if v]
    A = A.merge(df[["mesaid"] + keep + ahi_cols].rename(columns={v: k for k, v in var.items() if v}), on="mesaid", how="left")
    A.to_csv(a.out, index=False)

    print(f"\nfile actigraphy: {len(A)} | co dong overlap: {int(A.has_overlap.sum())} | dem PSG deo du (off-wrist <= {a.max_offwrist:.0%}): {int(A.psg_night_ok.sum())}")
    if "psg_window_fallback_8h" in A.columns:
        print(f"so nguoi phai dung cua so mac dinh 8 gio: {int((A.psg_window_fallback_8h == True).sum())}")
    C = A[A.psg_night_ok & ~A.blacklisted]
    print(f"sau khi tru blacklist: {len(C)} | co >= 5 dem REST hop le: {int((C.n_valid_rest_nights >= 5).sum())}")
    need = ["TST", "SE", "SOL", "WASO"]
    if all(k in C.columns for k in need):
        S = C.dropna(subset=need)
        print(f"du 4 chi so PSG: {len(S)}")
        for name, mask in [("TST < 360", S.TST < 360), ("SE < 85", S.SE < 85), ("SOL > 30", S.SOL > 30), ("WASO > 30", S.WASO > 30)]:
            print(f"  {name:10s}: {int(mask.sum())} ({mask.mean():.1%})")
        sh, wh = S.SOL > 30, S.WASO > 30
        print("  o kieu hinh | khong:", int((~sh & ~wh).sum()), "| dau giac don thuan:", int((sh & ~wh).sum()),
              "| duy tri don thuan:", int((~sh & wh).sum()), "| hon hop:", int((sh & wh).sum()))
        print(S[need].describe().round(1).to_string())
        for c in ahi_cols:
            v = pd.to_numeric(S[c], errors="coerce")
            print(f"  {c:22s}:", pd.cut(v, [-1, 4.999, 14.999, 29.999, 9999], labels=["<5", "5-15", "15-30", ">=30"]).value_counts().sort_index().to_dict())
    else:
        print("!! thieu cot chi so PSG - xem dong '[cot da khop]' o tren va sua CAND")


if __name__ == "__main__":
    main()
