#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - phan tich HAU KIEM (sau khi da mo Test; khong thuoc ke hoach khoa trong FREEZE.md).

Khong sua 08_route2_models.py (da khoa hash); chi import ham tu file do.
Phan A (nhanh, khong can mo hinh epoch):
  A1. C0 thuc su khong dung thiet bi: C0_demo (tuoi, gioi, BMI) va C0_self (+ gio di ngu/thuc day va thoi luong ngu
      ngay thuong tu bang hoi MESA). CQR fit tren Train, conformal tren Cal, danh gia Test - y het C0 goc.
  A2. CI bootstrap theo nguoi cho do rong trung vi cua moi phuong phap.
  A3. So ghep cap Winkler/do rong: B2, B0, C0 goc so voi C0_demo va C0_self.
  A4. AUROC ghep cap (bootstrap) cho xac suat nguong: B2, C0 so voi nhau.
  A5. Sai so do cua so nghi: coverage va sai so tuyet doi cua B2 theo ty le giac ngu PSG nam ngoai doan REST.
Phan B (--with-b4raw, ~2-3 phut): ablation da khai trong prereg - B4 khong co buoc conformal
  (khoang 5-95% cua mau FFBS tho, beta = 0,1), so voi B4 co conformal.
Ablation anh sang chay rieng: python 08_route2_models.py --mode test --confirm-final --beta 0.1 --light

Ket qua: results/route2_posthoc/ (posthoc.json, cac bang .csv). Khong ve hinh.
"""
import argparse, json, os, sys
import importlib.util
import numpy as np, pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "08_route2_models.py"))
r2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r2)
TARGETS = r2.TARGETS
N_BOOT = 2000


def hhmm_to_min(s):
    try:
        h, m, *_ = str(s).split(":"); return int(h) * 60 + int(m)
    except Exception:
        return np.nan


def self_report(mesa):
    cols = ["mesaid", "bedtmwkday5c", "waketmwkday5c", "wkdaysleepdur5t"]
    d = pd.read_csv(os.path.join(mesa, "datasets", "mesa-sleep-dataset-0.8.0.csv"), usecols=lambda c: c.lower() in cols, low_memory=False)
    d.columns = [c.lower() for c in d.columns]
    bed = d.bedtmwkday5c.map(hhmm_to_min); wake = d.waketmwkday5c.map(hhmm_to_min)
    d["self_bed_min_after_18h"] = (bed - 18 * 60) % (24 * 60)
    d["self_tib_min"] = (wake - bed) % (24 * 60)
    d["self_sleep_min"] = pd.to_numeric(d.wkdaysleepdur5t, errors="coerce") * 60
    return d.set_index("mesaid")[["self_bed_min_after_18h", "self_tib_min", "self_sleep_min"]]


def cqr(Xtr, Ytr, Xcal, Ycal, Xte, seed=0):
    lo, hi = {}, {}
    for k, t in enumerate(TARGETS):
        m05 = r2.lgb_reg("quantile", 0.05, seed).fit(Xtr, Ytr[:, k]); m95 = r2.lgb_reg("quantile", 0.95, seed).fit(Xtr, Ytr[:, k])
        a, b = m05.predict(Xcal), m95.predict(Xcal); a, b = np.minimum(a, b), np.maximum(a, b)
        q = r2.conf_q(np.maximum(a - Ycal[:, k], Ycal[:, k] - b))
        a, b = m05.predict(Xte), m95.predict(Xte); a, b = np.minimum(a, b), np.maximum(a, b)
        lo[t], hi[t] = a - q, b + q
    return lo, hi


def boot_mean(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                p=float(max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / N_BOOT)))


def boot_median_ci(w, rng):
    w = np.asarray(w, float); b = np.array([np.median(w[rng.integers(0, len(w), len(w))]) for _ in range(N_BOOT)])
    return dict(median=float(np.median(w)), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--with-b4raw", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(HERE, "results", "route2_test_beta0.1", "metrics.json")):
        sys.exit("Chua co ket qua Test chinh - phan tich hau kiem chi chay sau Test.")
    out = os.path.join(HERE, "results", "route2_posthoc"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    D, nights = r2.load(a.mesa); r2.NIGHTS = nights
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv")).set_index("mesaid")
    D["ahi_stratum"] = sp.loc[D.index, "ahi_stratum"]; D["nsrr_race"] = sp.loc[D.index, "nsrr_race"]
    S = self_report(a.mesa).reindex(D.index)
    train = D.index[D.split == "train"].tolist(); cal = D.index[D.split == "cal"].tolist(); test = D.index[D.split == "test"].tolist()
    res = dict(note="Phan tich hau kiem, sau khi Test da duoc danh gia; khong thuoc ke hoach khoa.",
               self_report_missing={k: int(S.loc[test, k].isna().sum()) for k in S.columns})
    per = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0).loc[test]
    Y = {s: D.loc[ids, TARGETS].to_numpy() for s, ids in (("train", train), ("cal", cal), ("test", test))}

    # ---- A1: C0 khong thiet bi
    base = D[["nsrr_age", "male", "nsrr_bmi"]]
    variants = {"C0_demo": base, "C0_self": base.join(S)}
    for name, X in variants.items():
        X = X.fillna(X.loc[train].median())
        lo, hi = cqr(X.loc[train], Y["train"], X.loc[cal], Y["cal"], X.loc[test])
        for k, t in enumerate(TARGETS):
            per[f"{name}_{t}_lo"], per[f"{name}_{t}_hi"] = lo[t], hi[t]
            per[f"{name}_{t}_winkler"] = r2.winkler(Y["test"][:, k], lo[t], hi[t])
    rows = []
    methods = ["B0", "B1", "B2", "B3", "B4", "C0", "C0_demo", "C0_self"]
    for B in methods:
        for k, t in enumerate(TARGETS):
            y = Y["test"][:, k]; lo, hi = per[f"{B}_{t}_lo"].to_numpy(), per[f"{B}_{t}_hi"].to_numpy()
            cov = (y >= lo) & (y <= hi); wci = boot_median_ci(hi - lo, rng)
            rows.append(dict(method=B, target=t, coverage=round(cov.mean(), 3), cov_ci=[round(x, 3) for x in r2.wilson(cov.sum(), len(cov))],
                             width_median=round(wci["median"], 1), width_ci=[round(x, 1) for x in wci["ci"]],
                             winkler=round(per[f"{B}_{t}_winkler"].mean(), 1)))
    T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(out, "intervals_with_width_ci.csv"), index=False); res["intervals"] = rows

    # ---- A3: so ghep cap voi C0 khong thiet bi
    comp = {}
    for ref in ("C0_demo", "C0_self"):
        for B in ("B2", "B0", "C0"):
            for t in TARGETS:
                comp[f"{t}_winkler_{B}_minus_{ref}"] = boot_mean(per[f"{B}_{t}_winkler"] - per[f"{ref}_{t}_winkler"], rng)
                comp[f"{t}_width_{B}_minus_{ref}"] = boot_mean((per[f"{B}_{t}_hi"] - per[f"{B}_{t}_lo"]) - (per[f"{ref}_{t}_hi"] - per[f"{ref}_{t}_lo"]), rng)
    res["paired_vs_no_device"] = comp

    # ---- A4: AUROC ghep cap
    au = {}
    for name, (t, op, v) in r2.THRESH.items():
        k = TARGETS.index(t); yb = ((Y["test"][:, k] < v) if op == "lt" else (Y["test"][:, k] > v)).astype(int)
        p2, p0 = per[f"B2_p_{name}"].to_numpy(), per[f"C0_p_{name}"].to_numpy(); n = len(yb); b = []
        for _ in range(N_BOOT):
            i = rng.integers(0, n, n)
            if 0 < yb[i].mean() < 1:
                b.append(roc_auc_score(yb[i], p2[i]) - roc_auc_score(yb[i], p0[i]))
        au[name] = dict(auroc_B2=float(roc_auc_score(yb, p2)), auroc_C0=float(roc_auc_score(yb, p0)),
                        diff_B2_minus_C0=float(roc_auc_score(yb, p2) - roc_auc_score(yb, p0)),
                        ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
    res["auroc_paired"] = au

    # ---- A5: sai so cua so nghi
    I = pd.read_csv(os.path.join(HERE, "cache_mesa", "index.csv")).set_index("mesaid").loc[test]
    f = I.frac_psg_sleep_outside_rest.to_numpy(); grp = np.where(f >= 0.10, ">=10%", "<10%")
    w = {}
    for g in ("<10%", ">=10%"):
        m = grp == g; y = Y["test"][m, 0]; lo, hi = per.B2_TST_lo.to_numpy()[m], per.B2_TST_hi.to_numpy()[m]
        e = np.abs(per.B2_TST_pt.to_numpy()[m] - y); cv = (y >= lo) & (y <= hi)
        w[g] = dict(n=int(m.sum()), B2_TST_coverage=float(cv.mean()), coverage_ci=list(r2.wilson(cv.sum(), m.sum())),
                    B2_TST_mae=float(e.mean()), B2_TST_bias=float((per.B2_TST_pt.to_numpy()[m] - y).mean()))
    res["rest_window_error"] = w

    # ---- B: B4 khong co buoc conformal
    if a.with_b4raw:
        EF = {m: r2.epoch_features(nights[m], False) for m in tqdm(train + test, desc="dac trung epoch", file=sys.stdout)}
        folds = r2.assign_folds(train, 0)
        P = r2.epoch_oof(train, EF, nights, folds, 0); T = r2.fit_temperature(P, train, nights)
        final = r2.fit_epoch(train, EF, nights, 0)
        Pt = {m: expit(logit(np.clip(final.predict_proba(EF[m])[:, 1], 1e-6, 1 - 1e-6)) / T) for m in test}
        A, init, prior = r2.transition_from_labels(train, nights)
        SAMP = r2.make_samples(test, Pt, A, init, prior, rng, 0.1)
        rr = {}
        for k, t in enumerate(TARGETS):
            lo = np.array([np.percentile(SAMP[m][1][:, k], 5) for m in test]); hi = np.array([np.percentile(SAMP[m][1][:, k], 95) for m in test])
            y = Y["test"][:, k]; cv = (y >= lo) & (y <= hi)
            rr[t] = dict(coverage=float(cv.mean()), coverage_ci=list(r2.wilson(cv.sum(), len(cv))), width_median=float(np.median(hi - lo)),
                         winkler=float(r2.winkler(y, lo, hi).mean()))
        res["B4_without_conformal"] = rr
    json.dump(res, open(os.path.join(out, "posthoc.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    per.to_csv(os.path.join(out, "per_night_posthoc.csv"))
    print(T1.to_string(index=False))
    print(json.dumps({k: v for k, v in res.items() if k != "intervals"}, indent=1, default=str))


if __name__ == "__main__":
    main()
