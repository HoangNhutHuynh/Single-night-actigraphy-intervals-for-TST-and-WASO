# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Tinh lai he so hieu chinh tuyen tinh B0 tu tap Train (n = 883), cung lenh polyfit trong fit_all cua 08.
Khong doc Cal/Test. Ket qua: results/route2_supplement/b0_coefficients_train.json
Chay: python 17_b0_coefficients_train.py --mesa E:\\Hoang\\mesa"""
import argparse, importlib.util, json, os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(H, "08_route2_models.py")); r2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r2)
ap = argparse.ArgumentParser(); ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")); a = ap.parse_args()
D, nights = r2.load(a.mesa)
tr = D.index[D.split == "train"].tolist()  # chi Train
V = np.array([r2.vendor_stats(nights[m]) for m in tr])
out = {t: dict(zip(("slope", "intercept"), map(float, np.polyfit(V[:, j], D.loc[tr, t].to_numpy(), 1)))) for j, t in enumerate(r2.TARGETS)}
out["note"] = f"B0 linear recalibration refitted from training set only (n={len(tr)}), same call as fit_all in 08"
os.makedirs(os.path.join(H, "results", "route2_supplement"), exist_ok=True)
json.dump(out, open(os.path.join(H, "results", "route2_supplement", "b0_coefficients_train.json"), "w"), indent=1); print(out)
