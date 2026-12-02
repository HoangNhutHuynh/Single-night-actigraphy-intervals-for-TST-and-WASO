#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - kiem tra nhom B (CHI dung Train 883; khong doc Cal/Test).

B1. K8: dinh nghia waso5 cua MESA so voi hai cach tinh tu hypnogram XML:
      WASO_offset = thuc giua epoch ngu dau va epoch ngu cuoi (cach B1/B4 tinh tren mau hypnogram)
      WASO_end    = thuc tu epoch ngu dau den het hypnogram da cham
    va WASO PSG chi trong doan REST (do anh huong cua cua so len WASO).
B2. Ty le cac nguong WASO/TST tren Train (kiem tra quyet doi WASO 30 -> 60 phut khong phu thuoc nguoi Test).
B3. Do on dinh cua B2 (CQR cap dem) qua nhieu seed, bang cross-fit trong Train (nhu che do dev cua 08):
      'full'  : seed doi ca mo hinh epoch (fold OOF, LightGBM) lan buoc cap dem
      'night' : giu xac suat epoch cua seed 0, chi doi chia fold/nua calibrate/seed LightGBM cap dem

Ket qua: results/route2_train_checks/ (train_checks.json, waso_definition.csv, seed_stability.csv).
Chay:  python 12_train_checks.py --mesa E:\\Hoang\\mesa            (mac dinh 10 seed)
       python 12_train_checks.py --mesa ... --skip-k8 --seeds 3 --quick 150   (chi de thu code)
"""
import argparse, json, os, sys, time
import importlib.util
import numpy as np, pandas as pd
from scipy.special import expit, logit
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn)); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


r2 = _imp("r2", "08_route2_models.py")
prep = _imp("prep", "07_prep_mesa.py")
TARGETS = r2.TARGETS
SLEEP = {"1", "2", "3", "4", "5"}


def waso_from_xml(path):
    ev = sorted(prep.hypnogram(path))
    if not ev:
        return np.nan, np.nan, np.nan
    t0 = ev[0][0]; end = max(a + d for a, d, c in ev); n = int(round((end - t0) / 30)); s = np.zeros(n, bool)
    for a, d, c in ev:
        if c in SLEEP:
            s[int(round((a - t0) / 30)): int(round((a + d - t0) / 30))] = True
    if not s.any():
        return 0.0, 0.0, 0.0
    i0 = np.argmax(s); i1 = n - 1 - np.argmax(s[::-1])
    tst = s.sum() / 2
    return tst, ((i1 - i0 + 1) - s.sum()) / 2, ((n - i0) - s.sum()) / 2


def waso_in_rest(label):
    s = label == 1
    if not s.any():
        return 0.0
    i0 = np.argmax(s); i1 = len(s) - 1 - np.argmax(s[::-1])
    return ((i1 - i0 + 1) - s.sum()) / 2


def agree(a, b):
    d = (a - b).dropna()
    return dict(n=int(len(d)), mean_diff=float(d.mean()), sd_diff=float(d.std()), mad=float(d.abs().mean()),
                frac_within_1min=float((d.abs() <= 1).mean()), frac_within_5min=float((d.abs() <= 5).mean()))


def b2_crossfit(train, D, nights, EF, P, seed, folds):
    """B2 (CQR cap dem) theo cross-fit cua che do dev: nua Train-ngoai-fold fit, nua kia calibrate, fold k danh gia."""
    NF = pd.DataFrame([r2.night_features(nights[m], P[m]) for m in train], index=train)
    Y = D.loc[train, TARGETS]; lo, hi, ids = [], [], []
    for k in range(r2.N_FOLDS):
        tr = [m for m in train if folds[m] != k]; te = [m for m in train if folds[m] == k]
        rr = np.random.default_rng(seed + k); perm = [int(x) for x in rr.permutation(tr)]; h = len(perm) // 2
        A, B = perm[:h], perm[h:]; L, H = np.zeros((len(te), 2)), np.zeros((len(te), 2))
        for j, t in enumerate(TARGETS):
            q = {al: r2.lgb_reg("quantile", al, seed).fit(NF.loc[A], Y.loc[A, t]) for al in (0.05, 0.95)}
            a, b = q[0.05].predict(NF.loc[B]), q[0.95].predict(NF.loc[B]); a, b = np.minimum(a, b), np.maximum(a, b)
            qq = r2.conf_q(np.maximum(a - Y.loc[B, t], Y.loc[B, t] - b))
            a, b = q[0.05].predict(NF.loc[te]), q[0.95].predict(NF.loc[te]); a, b = np.minimum(a, b), np.maximum(a, b)
            L[:, j], H[:, j] = a - qq, b + qq
        lo.append(L); hi.append(H); ids += te
    lo, hi = np.vstack(lo), np.vstack(hi); y = D.loc[ids, TARGETS].to_numpy(); out = {}
    for j, t in enumerate(TARGETS):
        cov = (y[:, j] >= lo[:, j]) & (y[:, j] <= hi[:, j]); w = hi[:, j] - lo[:, j]
        out[f"{t}_coverage"] = float(cov.mean()); out[f"{t}_width_median"] = float(np.median(w))
        out[f"{t}_winkler"] = float(r2.winkler(y[:, j], lo[:, j], hi[:, j]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", type=int, default=0, help="chi thu code: N nguoi Train dau tien")
    ap.add_argument("--skip-k8", action="store_true"); ap.add_argument("--skip-seeds", action="store_true")
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "results", "route2_train_checks" + (f"_quick{a.quick}" if a.quick else "")); os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    D, nights = r2.load(a.mesa)
    train = D.index[D.split == "train"].tolist()
    if a.quick:
        train = train[: a.quick]
    res = dict(note="Chi dung Train; khong doc Cal/Test.", n_train=len(train))

    # B2. nguong
    Y = D.loc[train, TARGETS]
    res["prevalence_train"] = {**{f"WASO_gt_{v}": float((Y.WASO > v).mean()) for v in (30, 45, 60, 90)},
                               **{f"TST_lt_{v}": float((Y.TST < v).mean()) for v in (300, 330, 360, 390)}}
    print("ty le nguong (Train):", json.dumps(res["prevalence_train"], indent=1), flush=True)

    # B1. K8
    if not a.skip_k8:
        rows = []
        for m in tqdm(train, desc="K8 doc XML (Train)", file=sys.stdout):
            p = os.path.join(a.mesa, "polysomnography", "annotations-events-nsrr", f"mesa-sleep-{m:04d}-nsrr.xml")
            tst, w_off, w_end = waso_from_xml(p)
            rows.append(dict(mesaid=m, TST_xml=tst, WASO_offset=w_off, WASO_end=w_end, WASO_in_rest=waso_in_rest(nights[m]["label"])))
        K = pd.DataFrame(rows).set_index("mesaid").join(D[["TST", "WASO"]])
        K.to_csv(os.path.join(out_dir, "waso_definition.csv"))
        res["K8"] = {"TST_xml_vs_slpprdp5": agree(K.TST_xml, K.TST), "WASO_offset_vs_waso5": agree(K.WASO_offset, K.WASO),
                     "WASO_end_vs_waso5": agree(K.WASO_end, K.WASO), "WASO_in_rest_vs_waso5": agree(K.WASO_in_rest, K.WASO)}
        print("K8:", json.dumps(res["K8"], indent=1), flush=True)

    # B3. do on dinh theo seed
    if not a.skip_seeds:
        EF = {m: r2.epoch_features(nights[m], False) for m in tqdm(train, desc="dac trung epoch", file=sys.stdout)}
        rows, P0 = [], None
        for s in range(a.seeds):
            folds = r2.assign_folds(train, s)
            P = r2.epoch_oof(train, EF, nights, folds, s); T = r2.fit_temperature(P, train, nights)
            P = {m: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / T) for m, p in P.items()}
            if s == 0:
                P0 = P
            ep = r2.epoch_report(P, train, nights)
            rows.append(dict(mode="full", seed=s, kappa=ep["kappa"], auroc=ep["auroc"], T=T, **b2_crossfit(train, D, nights, EF, P, s, folds)))
            if s > 0:
                rows.append(dict(mode="night", seed=s, **b2_crossfit(train, D, nights, EF, P0, s, folds)))
            print(rows[-1], flush=True)
        S = pd.DataFrame(rows); S.to_csv(os.path.join(out_dir, "seed_stability.csv"), index=False)
        summ = {}
        for mode, g in S.groupby("mode"):
            summ[mode] = {c: dict(mean=float(g[c].mean()), sd=float(g[c].std()), min=float(g[c].min()), max=float(g[c].max()))
                          for c in g.columns if c not in ("mode", "seed")}
        res["seed_stability"] = summ
        print(S.round(3).to_string(index=False))
    res["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(out_dir, "train_checks.json"), "w"), indent=1)
    print("xong ->", out_dir, res["runtime_min"], "phut")


if __name__ == "__main__":
    main()
