#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - buoc 2: mo hinh va danh gia theo PREREGISTRATION_route2_v1.md.

Che do:
  --mode dev   : chi dung Train (883). Du doan out-of-fold 5 fold; moi buoc "calibration" (conformal, Platt)
                 duoc tinh cheo (fold k dung cac fold con lai). Dung de phat trien va chot pipeline.
  --mode test  : fit tren Train, calibrate tren Cal (350), danh gia Test (528) DUNG MOT LAN.
                 Can them --confirm-final; tu choi chay neu ket qua test da ton tai.

Vi du (PowerShell, trong E:\\Hoang\\pilot_route2):
  python 08_route2_models.py --mode dev
  python 08_route2_models.py --mode dev --light          # ablation co anh sang
  python 08_route2_models.py --mode test --confirm-final # CHI chay sau khi viet FREEZE.md

Ket qua: results/route2_<mode>[_light]/ (metrics.json, per_night.csv, bang tom tat). Khong ve hinh.
LightGBM chay tren CPU; script khong dung GPU.
"""
import argparse, json, os, subprocess, sys, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from tqdm import tqdm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.10
N_SAMPLES = 2000
N_FOLDS = 5
TARGETS = ["TST", "WASO"]
THRESH = {"TST_lt_360": ("TST", "lt", 360.0), "WASO_gt_60": ("WASO", "gt", 60.0)}
LIGHT = ["whitelight", "redlight", "greenlight", "bluelight"]


# ----------------------------------------------------------------------------- du lieu
def load(mesa_root):
    if subprocess.call([sys.executable, os.path.join(HERE, "06_verify_split.py")]) != 0:
        sys.exit("Phan vung khong khop hash - dung lai.")
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv"))[["mesaid", "TST", "WASO", "ahi_a0h3"]]
    H = pd.read_csv(os.path.join(mesa_root, "datasets", "mesa-sleep-harmonized-dataset-0.8.0.csv"), low_memory=False)
    H.columns = [c.lower() for c in H.columns]
    H = H.rename(columns={"nsrrid": "mesaid"})[["mesaid", "nsrr_age", "nsrr_sex", "nsrr_bmi"]]
    D = sp.merge(au, on="mesaid").merge(H, on="mesaid", how="left")
    D["male"] = (D.nsrr_sex.astype(str).str.lower() == "male").astype(float)
    nights = {}
    for m in tqdm(D.mesaid, desc="doc cache", file=sys.stdout):
        z = np.load(os.path.join(HERE, "cache_mesa", f"{m}.npz"), allow_pickle=True)
        nights[m] = dict(activity=z["activity"], light=z["light"], wake_vendor=z["wake_vendor"], label=z["label"])
    return D.set_index("mesaid"), nights


def roll(a, w, f):
    return getattr(pd.Series(a).rolling(w, center=True, min_periods=1), f)().to_numpy()


def epoch_features(n, use_light):
    a = np.log1p(np.nan_to_num(n["activity"], nan=0.0).astype(np.float64))
    T = len(a); F = {"a": a, "a_missing": np.isnan(n["activity"]).astype(float)}
    for w in (3, 5, 11, 21, 41):
        F[f"mean{w}"] = roll(a, w, "mean"); F[f"std{w}"] = roll(a, w, "std")
    for w in (5, 21):
        F[f"max{w}"] = roll(a, w, "max")
    z = (a == 0).astype(float)
    for w in (11, 41):
        F[f"zero{w}"] = roll(z, w, "mean")
    s = pd.Series(a)
    F["past10"] = s.rolling(10, min_periods=1).mean().to_numpy()
    F["fut10"] = s[::-1].rolling(10, min_periods=1).mean().to_numpy()[::-1]
    med, q1, q3 = np.median(a), np.percentile(a, 25), np.percentile(a, 75)
    F["a_rel"] = (a - med) / (q3 - q1 + 1.0); F["mean11_rel"] = (F["mean11"] - med) / (q3 - q1 + 1.0)
    t = np.arange(T)
    F["t_min"] = t * 0.5; F["t_frac"] = t / max(T - 1, 1); F["t_left_min"] = (T - 1 - t) * 0.5; F["rest_min"] = np.full(T, T * 0.5)
    if use_light:
        L = np.log1p(np.nan_to_num(n["light"], nan=0.0).astype(np.float64))
        for j, c in enumerate(LIGHT):
            F[c] = L[:, j]; F[c + "_m11"] = roll(L[:, j], 11, "mean")
    return pd.DataFrame(F)


def assign_folds(ids, seed=0):
    rng = np.random.default_rng(seed); p = rng.permutation(len(ids))
    f = np.empty(len(ids), int); f[p] = np.arange(len(ids)) % N_FOLDS
    return dict(zip(ids, f))


def lgb_clf(seed):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, random_state=seed, verbose=-1)


def fit_epoch(ids, EF, nights, seed):
    X = pd.concat([EF[m] for m in ids]); y = np.concatenate([nights[m]["label"] for m in ids]); k = y >= 0
    return lgb_clf(seed).fit(X[k], y[k].astype(int))


# ----------------------------------------------------------------------------- HMM + lay mau
def transition_from_labels(ids, nights):
    C = np.ones((2, 2)); init = np.ones(2); prior = np.zeros(2)
    for m in ids:
        y = nights[m]["label"]; v = y[y >= 0]
        if len(v) == 0:
            continue
        init[v[0]] += 1; prior += np.bincount(v, minlength=2)
        ok = (y[:-1] >= 0) & (y[1:] >= 0)
        np.add.at(C, (y[:-1][ok], y[1:][ok]), 1)
    return C / C.sum(1, keepdims=True), init / init.sum(), prior / prior.sum()


def ffbs(p_sleep, A, init, prior, S, rng, beta=1.0):
    """Lay mau S hypnogram tu HMM 2 trang thai; xac suat phat = (p(s|x)/prior(s))^beta (scaled likelihood, co the ha nhiet)."""
    T = len(p_sleep); e = (np.c_[1 - p_sleep, p_sleep] / prior) ** beta
    al = np.empty((T, 2)); a = init * e[0]; al[0] = a / a.sum()
    for t in range(1, T):
        a = (al[t - 1] @ A) * e[t]; al[t] = a / a.sum()
    out = np.empty((S, T), bool); u = rng.random((S, T))
    s = u[:, -1] < al[-1, 1]; out[:, -1] = s
    for t in range(T - 2, -1, -1):
        w0 = al[t, 0] * A[0, s.astype(int)]; w1 = al[t, 1] * A[1, s.astype(int)]
        s = u[:, t] < w1 / (w0 + w1); out[:, t] = s
    return out


def night_stats(sl):
    """sl: (S, T) bool ngu -> mang (S, 2) [TST, WASO] phut."""
    S, T = sl.shape; tst = sl.sum(1) * 0.5; has = sl.any(1)
    first = np.argmax(sl, 1); last = T - 1 - np.argmax(sl[:, ::-1], 1)
    waso = np.where(has, (last - first + 1) * 0.5 - tst, 0.0)
    return np.c_[tst, waso]


def stats_point(sl):
    return night_stats(sl[None, :])[0]


# ----------------------------------------------------------------------------- dac trung cap dem
def night_features(n, p):
    a = np.nan_to_num(n["activity"], nan=0.0); la = np.log1p(a); T = len(a)
    imm = a <= 2
    d = np.diff(np.r_[0, imm.astype(int), 0]); runs = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) if imm.any() else np.array([0])
    hard = p >= 0.5
    pt = stats_point(hard)
    ent = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    return dict(rest_min=T * 0.5, la_mean=la.mean(), la_sd=la.std(), la_p10=np.percentile(la, 10), la_p50=np.percentile(la, 50),
                la_p90=np.percentile(la, 90), frac_zero=(a == 0).mean(), frac_imm=imm.mean(), imm_longest=runs.max() * 0.5,
                imm_nbouts=len(runs), mob_bouts_per_h=(len(runs) / (T * 0.5 / 60)), exp_tst=p.sum() * 0.5,
                hard_tst=pt[0], hard_waso=pt[1], mean_entropy=ent.mean())


def lgb_reg(obj="regression", alpha=None, seed=0):
    kw = dict(objective=obj, n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, random_state=seed, verbose=-1)
    if alpha is not None:
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(**kw)


def conf_q(scores, alpha=ALPHA):
    s = np.sort(np.asarray(scores)); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return s[min(k, n) - 1] if k <= n else np.inf


# ----------------------------------------------------------------------------- tinh diem
def energy_score(X, y, rng, nmax=1000):
    if len(X) > nmax:
        X = X[rng.choice(len(X), nmax, replace=False)]
    t1 = np.linalg.norm(X - y, axis=1).mean()
    t2 = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2).mean()
    return t1 - 0.5 * t2


def variogram_score(X, y, p=0.5):
    ex = (np.abs(X[:, 0] - X[:, 1]) ** p).mean()
    return 2.0 * (np.abs(y[0] - y[1]) ** p - ex) ** 2


def winkler(y, lo, hi, alpha=ALPHA):
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def calib_metrics(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4); out = dict(prevalence=float(y.mean()), brier=float(((p - y) ** 2).mean()))
    out["auroc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y); out["cal_slope"] = float(lr.coef_[0, 0])
    out["cal_in_the_large"] = float(np.log(y.mean() / (1 - y.mean())) - np.log(p.mean() / (1 - p.mean())))
    order = np.argsort(p); bins = np.array_split(order, 15)
    out["ece"] = float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins) / len(p))
    return out


# ----------------------------------------------------------------------------- mot "vong" fit -> du doan
class Fitted:
    pass


def fit_all(tr_ids, D, nights, EF, P_tr, seed):
    """Fit moi thanh phan tren tap tr_ids. P_tr: xac suat epoch (da calibrate) out-of-fold cho tr_ids."""
    f = Fitted()
    f.A, f.init, f.prior = transition_from_labels(tr_ids, nights)
    NF = pd.DataFrame([night_features(nights[m], P_tr[m]) for m in tr_ids], index=tr_ids)
    Y = D.loc[tr_ids, TARGETS]
    f.sd = Y.std().to_numpy()
    f.nf_cols = list(NF.columns)
    f.q_models = {t: {al: lgb_reg("quantile", al, seed).fit(NF, Y[t]) for al in (0.05, 0.95)} for t in TARGETS}
    f.pt_models = {t: lgb_reg("regression", None, seed).fit(NF, Y[t]) for t in TARGETS}
    COV = covariates(D, tr_ids)
    f.c0_models = {t: {al: lgb_reg("quantile", al, seed).fit(COV, Y[t]) for al in (0.05, 0.95)} for t in TARGETS}
    # vendor: hieu chinh tuyen tinh
    V = np.array([vendor_stats(nights[m]) for m in tr_ids])
    f.vend = {t: np.polyfit(V[:, j], Y[t].to_numpy(), 1) for j, t in enumerate(TARGETS)}
    # logistic truc tiep cho nguong
    mu, sg = NF.mean(), NF.std().replace(0, 1); f.nf_norm = (mu, sg)
    cmu, csg = COV.mean(), COV.std().replace(0, 1); f.cov_norm = (cmu, csg)
    f.logit_nf, f.logit_cov = {}, {}
    for name, (t, op, v) in THRESH.items():
        yb = (Y[t] < v) if op == "lt" else (Y[t] > v)
        f.logit_nf[name] = LogisticRegression(C=1.0, max_iter=2000).fit((NF - mu) / sg, yb.astype(int))
        f.logit_cov[name] = LogisticRegression(C=1.0, max_iter=2000).fit((COV - cmu) / csg, yb.astype(int))
    return f


def covariates(D, ids):
    C = D.loc[ids, ["nsrr_age", "male", "nsrr_bmi"]].copy()
    C["rest_min"] = [len(NIGHTS[m]["activity"]) * 0.5 for m in ids]
    return C.fillna(C.median())


def vendor_stats(n):
    w = n["wake_vendor"]; sl = np.nan_to_num(w, nan=1.0) == 0
    return stats_point(sl)


def make_samples(ids, P, A, init, prior, rng, beta=1.0):
    """Mau (TST, WASO) cho tung dem: B1 = Bernoulli doc lap tung epoch, B4 = FFBS tren HMM."""
    out = {}
    for m in tqdm(ids, desc="lay mau hypnogram", file=sys.stdout):
        p = P[m]
        out[m] = (night_stats(rng.random((N_SAMPLES, len(p))) < p).astype(np.float32),
                  night_stats(ffbs(p, A, init, prior, N_SAMPLES, rng, beta)).astype(np.float32))
    return out


def predict_raw(f, ids, D, nights, P, SAMP):
    """Du doan 'tho' (chua conformal) cho tung dem."""
    NF = pd.DataFrame([night_features(nights[m], P[m]) for m in ids], index=ids)[f.nf_cols]
    COV = covariates(D, ids)
    R = {}
    R["NF"] = NF
    R["B2_lo"] = np.c_[[f.q_models[t][0.05].predict(NF) for t in TARGETS]].T
    R["B2_hi"] = np.c_[[f.q_models[t][0.95].predict(NF) for t in TARGETS]].T
    R["C0_lo"] = np.c_[[f.c0_models[t][0.05].predict(COV) for t in TARGETS]].T
    R["C0_hi"] = np.c_[[f.c0_models[t][0.95].predict(COV) for t in TARGETS]].T
    R["B3_pt"] = np.c_[[f.pt_models[t].predict(NF) for t in TARGETS]].T
    V = np.array([vendor_stats(nights[m]) for m in ids])
    R["B0_pt"] = np.c_[[np.polyval(f.vend[t], V[:, j]) for j, t in enumerate(TARGETS)]].T
    R["B0_raw"] = V
    R["logit_nf"] = {k: m.predict_proba((NF - f.nf_norm[0]) / f.nf_norm[1])[:, 1] for k, m in f.logit_nf.items()}
    R["logit_cov"] = {k: m.predict_proba((COV - f.cov_norm[0]) / f.cov_norm[1])[:, 1] for k, m in f.logit_cov.items()}
    R["B1_s"] = [SAMP[m][0] for m in ids]; R["B4_s"] = [SAMP[m][1] for m in ids]
    return R


def sample_summary(S):
    m = np.array([np.median(s, 0) for s in S]); sd = np.array([s.std(0) for s in S])
    h = np.array([0.5 * (np.percentile(s, 95, 0) - np.percentile(s, 5, 0)) for s in S])
    return m, sd, h


# ----------------------------------------------------------------------------- calibration (conformal, Platt)
def calibrate(R_cal, y_cal, smin):
    """Tinh moi lượng tu conformal / tham so Platt tu tap calibration. Tra ve dict tham so."""
    c = {"smin": smin}
    for B in ("B1", "B4"):
        m, sd, _ = sample_summary(R_cal[B + "_s"]); s = np.maximum(sd, smin)
        r = np.abs(y_cal - m) / s
        c[B + "_q"] = conf_q(r.max(1)); c[B + "_qk"] = np.array([conf_q(r[:, k]) for k in range(2)])
    for B in ("B2", "C0"):
        lo, hi = R_cal[B + "_lo"], R_cal[B + "_hi"]
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        E = np.maximum(lo - y_cal, y_cal - hi); c[B + "_qk"] = np.array([conf_q(E[:, k]) for k in range(2)])
    for B in ("B3", "B0"):
        res = y_cal - R_cal[B + "_pt"]; c[B + "_res"] = res
        c[B + "_qk"] = np.array([conf_q(np.abs(res[:, k])) for k in range(2)])
        c[B + "_q"] = conf_q((np.abs(res) / R_cal["sd"]).max(1))
    # Platt cho xac suat nguong
    c["platt"] = {}
    for name, (t, op, v) in THRESH.items():
        k = TARGETS.index(t); yb = (y_cal[:, k] < v) if op == "lt" else (y_cal[:, k] > v)
        for src in ("logit_nf", "logit_cov"):
            p = np.clip(R_cal[src][name], 1e-4, 1 - 1e-4)
            c["platt"][(src, name)] = LogisticRegression(C=1e6).fit(logit(p)[:, None], yb.astype(int))
    return c


def apply(R, c, sd_train):
    """Tao khoang, mau du bao va xac suat nguong da calibrate cho tung phuong phap."""
    O = {}
    for B in ("B1", "B4"):
        m, sd, h = sample_summary(R[B + "_s"]); s = np.maximum(sd, c["smin"])
        O[B] = dict(pt=m, lo=m - c[B + "_qk"] * s, hi=m + c[B + "_qk"] * s,
                    jlo=m - c[B + "_q"] * s, jhi=m + c[B + "_q"] * s)
        fac = c[B + "_q"] * s / np.maximum(h, 0.5)
        O[B]["samples"] = [np.maximum(mm + (S - mm) * ff, 0.0) for S, mm, ff in zip(R[B + "_s"], m, fac)]
    for B in ("B2", "C0"):
        lo, hi = np.minimum(R[B + "_lo"], R[B + "_hi"]), np.maximum(R[B + "_lo"], R[B + "_hi"])
        O[B] = dict(pt=0.5 * (lo + hi), lo=lo - c[B + "_qk"], hi=hi + c[B + "_qk"])
    for B in ("B3", "B0"):
        pt = R[B + "_pt"]
        O[B] = dict(pt=pt, lo=pt - c[B + "_qk"], hi=pt + c[B + "_qk"], jlo=pt - c[B + "_q"] * sd_train, jhi=pt + c[B + "_q"] * sd_train,
                    samples=[np.maximum(p + c[B + "_res"], 0.0) for p in pt])
    for B in ("B1", "B4"):
        O[B]["prob"] = {name: np.array([((S[:, TARGETS.index(t)] < v) if op == "lt" else (S[:, TARGETS.index(t)] > v)).mean()
                                        for S in O[B]["samples"]]) for name, (t, op, v) in THRESH.items()}
    for B, src in (("B2", "logit_nf"), ("B3", "logit_nf"), ("C0", "logit_cov")):
        O[B]["prob"] = {name: c["platt"][(src, name)].predict_proba(logit(np.clip(R[src][name], 1e-4, 1 - 1e-4))[:, None])[:, 1]
                        for name in THRESH}
    return O


# ----------------------------------------------------------------------------- danh gia
def evaluate(O, y, ids, D, sd_train, rng, n_boot=2000):
    out = {"n": int(len(y)), "methods": {}}
    per = pd.DataFrame(index=ids); per["TST"] = y[:, 0]; per["WASO"] = y[:, 1]
    ys = y / sd_train
    for B, o in O.items():
        r = {}
        for k, t in enumerate(TARGETS):
            cov = (y[:, k] >= o["lo"][:, k]) & (y[:, k] <= o["hi"][:, k]); w = o["hi"][:, k] - o["lo"][:, k]
            wk = winkler(y[:, k], o["lo"][:, k], o["hi"][:, k]); e = o["pt"][:, k] - y[:, k]
            r[t] = dict(coverage=float(cov.mean()), coverage_ci=wilson(cov.sum(), len(cov)), width_median=float(np.median(w)),
                        width_mean=float(w.mean()), winkler_mean=float(wk.mean()), bias=float(e.mean()), mae=float(np.abs(e).mean()),
                        loa=(float(e.mean() - 1.96 * e.std()), float(e.mean() + 1.96 * e.std())), r=float(np.corrcoef(o["pt"][:, k], y[:, k])[0, 1]))
            per[f"{B}_{t}_lo"] = o["lo"][:, k]; per[f"{B}_{t}_hi"] = o["hi"][:, k]; per[f"{B}_{t}_pt"] = o["pt"][:, k]
            per[f"{B}_{t}_winkler"] = wk
        if "jlo" in o:
            r["joint_coverage"] = float(((y >= o["jlo"]) & (y <= o["jhi"])).all(1).mean())
        if "samples" in o:
            es = np.array([energy_score(S / sd_train, yy, rng) for S, yy in zip(o["samples"], ys)])
            vs = np.array([variogram_score(S / sd_train, yy) for S, yy in zip(o["samples"], ys)])
            per[f"{B}_ES"] = es; per[f"{B}_VS"] = vs; r["energy_score"] = float(es.mean()); r["variogram_score"] = float(vs.mean())
        if "prob" in o:
            r["thresholds"] = {}
            for name, (t, op, v) in THRESH.items():
                k = TARGETS.index(t); yb = ((y[:, k] < v) if op == "lt" else (y[:, k] > v)).astype(int)
                r["thresholds"][name] = calib_metrics(o["prob"][name], yb); per[f"{B}_p_{name}"] = o["prob"][name]
        # nhom con (mo ta)
        sub = {}
        for col in ("ahi_stratum", "nsrr_race"):
            for g, idx in pd.Series(np.arange(len(ids)), index=ids).groupby(D.loc[ids, col].values):
                for k, t in enumerate(TARGETS):
                    cv = ((y[idx, k] >= o["lo"][idx, k]) & (y[idx, k] <= o["hi"][idx, k]))
                    sub[f"{col}={g}|{t}"] = dict(n=int(len(idx)), coverage=float(cv.mean()), ci=wilson(cv.sum(), len(cv)),
                                                 width_median=float(np.median(o["hi"][idx, k] - o["lo"][idx, k])))
        r["subgroups"] = sub
        out["methods"][B] = r
    # so sanh ghep cap (bootstrap theo nguoi)
    comp = {}
    def boot(d):
        d = np.asarray(d); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        p = 2 * min((b <= 0).mean(), (b >= 0).mean()); return dict(mean=float(d.mean()), ci=(float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))), p=float(max(p, 1 / n_boot)))
    for other in ("B1", "B3"):
        for sc in ("ES", "VS"):
            comp[f"H1_{sc}_B4_minus_{other}"] = boot(per[f"B4_{sc}"] - per[f"{other}_{sc}"])
    ps = sorted([(v["p"], k) for k, v in comp.items() if k.startswith("H1")]); m = len(ps)
    for i, (p, k) in enumerate(ps):
        comp[k]["p_holm"] = float(min(1.0, max(pp * (m - j) for j, (pp, kk) in enumerate(ps[: i + 1]))))
    comp["TST_winkler_B4_minus_B2"] = boot(per["B4_TST_winkler"] - per["B2_TST_winkler"])
    comp["TST_winkler_B4_minus_C0"] = boot(per["B4_TST_winkler"] - per["C0_TST_winkler"])
    comp["WASO_winkler_B4_minus_B2"] = boot(per["B4_WASO_winkler"] - per["B2_WASO_winkler"])
    # gia tri gia tang cua thiet bi deo so voi mo hinh khong thiet bi (C0)
    for B in ("B2", "B0"):
        for t in TARGETS:
            comp[f"{t}_winkler_{B}_minus_C0"] = boot(per[f"{B}_{t}_winkler"] - per[f"C0_{t}_winkler"])
            comp[f"{t}_width_{B}_minus_C0"] = boot((per[f"{B}_{t}_hi"] - per[f"{B}_{t}_lo"]) - (per[f"C0_{t}_hi"] - per[f"C0_{t}_lo"]))
    for name in THRESH:
        yb = per.eval(name.replace("_lt_", " < ").replace("_gt_", " > ")).astype(int).to_numpy()
        comp[f"brier_{name}_B4_minus_B2"] = boot((per[f"B4_p_{name}"] - yb) ** 2 - (per[f"B2_p_{name}"] - yb) ** 2)
    out["comparisons"] = comp
    b4, b2, c0 = out["methods"]["B4"], out["methods"]["B2"], out["methods"]["C0"]
    out["decision_rules"] = {
        "rule1_B4_not_better_than_B2_on_TST_winkler": bool(comp["TST_winkler_B4_minus_B2"]["ci"][1] >= 0 or abs(comp["TST_winkler_B4_minus_B2"]["mean"]) < 2),
        "rule3_C0_within_5pct_of_B4_TST_winkler": bool(c0["TST"]["winkler_mean"] <= 1.05 * b4["TST"]["winkler_mean"]),
        "H3_usable_TST_width_le_90": bool(b4["TST"]["width_median"] <= 90), "H3_usable_WASO_width_le_60": bool(b4["WASO"]["width_median"] <= 60)}
    return out, per


def summary_table(res):
    rows = []
    for B, r in res["methods"].items():
        for t in TARGETS:
            rows.append(dict(method=B, target=t, coverage=r[t]["coverage"], width_median=r[t]["width_median"], winkler=r[t]["winkler_mean"],
                             mae=r[t]["mae"], bias=r[t]["bias"], r=r[t]["r"], ES=r.get("energy_score"), VS=r.get("variogram_score"),
                             joint_cov=r.get("joint_coverage")))
    return pd.DataFrame(rows).round(3)


# ----------------------------------------------------------------------------- chuong trinh chinh
def epoch_oof(train_ids, EF, nights, folds, seed):
    P = {}
    for k in tqdm(range(N_FOLDS), desc="epoch model OOF (Train)", file=sys.stdout):
        tr = [m for m in train_ids if folds[m] != k]; te = [m for m in train_ids if folds[m] == k]
        mdl = fit_epoch(tr, EF, nights, seed)
        for m in te:
            P[m] = mdl.predict_proba(EF[m])[:, 1]
    return P


def fit_temperature(P, ids, nights):
    lg = np.concatenate([logit(np.clip(P[m], 1e-6, 1 - 1e-6)) for m in ids]); y = np.concatenate([nights[m]["label"] for m in ids])
    k = y >= 0; lg, y = lg[k], y[k]
    nll = lambda T: -np.mean(y * np.log(expit(lg / T) + 1e-12) + (1 - y) * np.log(1 - expit(lg / T) + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x)


def epoch_report(P, ids, nights):
    y = np.concatenate([nights[m]["label"] for m in ids]); p = np.concatenate([P[m] for m in ids]); k = y >= 0
    return dict(kappa=float(cohen_kappa_score(y[k], p[k] >= 0.5)), auroc=float(roc_auc_score(y[k], p[k])), wake_prev=float(1 - y[k].mean()), n_epochs=int(k.sum()))


def main():
    global NIGHTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "test"], required=True)
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--light", action="store_true", help="ablation: them kenh anh sang")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0, help="so mu ha nhiet phat xa HMM cua B4 (1 = khong ha)")
    ap.add_argument("--quick", type=int, default=0, help="chi de kiem tra code: dung N nguoi Train dau tien (chi che do dev)")
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    a = ap.parse_args()
    tag = f"route2_{a.mode}" + ("_light" if a.light else "") + (f"_s{a.seed}" if a.seed else "") + (f"_beta{a.beta:g}" if a.beta != 1.0 else "")
    out_dir = os.path.join(HERE, "results", tag)
    if a.mode == "test":
        if not a.confirm_final:
            sys.exit("Che do test chi chay voi --confirm-final (danh gia Test dung mot lan).")
        if not os.path.exists(os.path.join(HERE, "FREEZE.md")):
            sys.exit("Chua co FREEZE.md - chot pipeline truoc khi mo Test.")
        if os.path.exists(os.path.join(out_dir, "metrics.json")):
            sys.exit(f"Ket qua Test da ton tai o {out_dir} - khong chay lai.")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    D, nights = load(a.mesa); NIGHTS = nights
    D["ahi_stratum"] = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv")).set_index("mesaid").loc[D.index, "ahi_stratum"]
    D["nsrr_race"] = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv")).set_index("mesaid").loc[D.index, "nsrr_race"]
    train = D.index[D.split == "train"].tolist(); cal = D.index[D.split == "cal"].tolist(); test = D.index[D.split == "test"].tolist()
    if a.quick and a.mode == "dev":
        train = train[: a.quick]; tag += f"_quick{a.quick}"; out_dir = os.path.join(HERE, "results", tag); os.makedirs(out_dir, exist_ok=True)
    use = train if a.mode == "dev" else train + cal + test
    EF = {m: epoch_features(nights[m], a.light) for m in tqdm(use, desc="dac trung epoch", file=sys.stdout)}
    folds = assign_folds(train, a.seed)
    P = epoch_oof(train, EF, nights, folds, a.seed)
    T = fit_temperature(P, train, nights)
    P = {m: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / T) for m, p in P.items()}
    info = dict(mode=a.mode, light=a.light, seed=a.seed, beta=a.beta, temperature=T, epoch_oof_train=epoch_report(P, train, nights))
    print("epoch OOF (Train):", info["epoch_oof_train"], "| T =", round(T, 3), flush=True)

    if a.mode == "dev":
        # cross-fit: fold k la "danh gia", cac fold con lai vua la "train" vua cung cap "calibration" (cross-conformal)
        Ofold, Yfold, Ifold = [], [], []
        A, init, prior = transition_from_labels(train, nights)
        SAMP = make_samples(train, P, A, init, prior, rng, a.beta)
        for k in tqdm(range(N_FOLDS), desc="dev cross-fit", file=sys.stdout):
            tr = [m for m in train if folds[m] != k]; te = [m for m in train if folds[m] == k]
            # nua A cua Train-ngoai-fold de fit, nua B de calibrate (split conformal), fold k de danh gia
            rr = np.random.default_rng(a.seed + k); perm = [int(x) for x in rr.permutation(tr)]; half = len(perm) // 2
            fA = fit_all(perm[:half], D, nights, EF, P, a.seed)
            smin = np.percentile(np.array([SAMP[m][1].std(0) for m in perm[:half]]), 5, axis=0)
            RB = predict_raw(fA, perm[half:], D, nights, P, SAMP); RB["sd"] = fA.sd
            c = calibrate(RB, D.loc[perm[half:], TARGETS].to_numpy(), smin)
            Rte = predict_raw(fA, te, D, nights, P, SAMP); Rte["sd"] = fA.sd
            Ofold.append(apply(Rte, c, fA.sd)); Yfold.append(D.loc[te, TARGETS].to_numpy()); Ifold += te
        O = {B: {key: (np.concatenate([o[B][key] for o in Ofold]) if key not in ("samples", "prob") else
                       (sum([o[B][key] for o in Ofold], []) if key == "samples" else {n: np.concatenate([o[B][key][n] for o in Ofold]) for n in THRESH}))
                 for key in Ofold[0][B]} for B in Ofold[0]}
        y = np.concatenate(Yfold); sd_train = D.loc[train, TARGETS].std().to_numpy()
        info["note"] = ("dev: trong moi fold, nua Train-ngoai-fold fit, nua kia calibrate, fold k danh gia. Xac suat epoch la OOF 5 fold "
                        "va ma tran HMM uoc luong tren toan Train (ro ri bac hai nho, chi dung de phat trien; che do test khong co).")
        res, per = evaluate(O, y, Ifold, D, sd_train, rng)
    else:
        f = fit_all(train, D, nights, EF, P, a.seed)
        final = fit_epoch(train, EF, nights, a.seed)
        for m in cal + test:
            P[m] = expit(logit(np.clip(final.predict_proba(EF[m])[:, 1], 1e-6, 1 - 1e-6)) / T)
        SAMP = make_samples(train + cal + test, P, f.A, f.init, f.prior, rng, a.beta)
        smin = np.percentile(np.array([SAMP[m][1].std(0) for m in train]), 5, axis=0)
        Rc = predict_raw(f, cal, D, nights, P, SAMP); Rc["sd"] = f.sd
        c = calibrate(Rc, D.loc[cal, TARGETS].to_numpy(), smin)
        Rt = predict_raw(f, test, D, nights, P, SAMP); Rt["sd"] = f.sd
        O = apply(Rt, c, f.sd)
        info["epoch_test"] = epoch_report(P, test, nights)
        res, per = evaluate(O, D.loc[test, TARGETS].to_numpy(), test, D, f.sd, rng)
    res["info"] = info; res["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    per.to_csv(os.path.join(out_dir, "per_night.csv"))
    tab = summary_table(res); tab.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(tab.to_string(index=False)); print(json.dumps({k: v for k, v in res["comparisons"].items()}, indent=1, default=str))
    print("decision rules:", res["decision_rules"]); print("xong sau", res["runtime_min"], "phut ->", out_dir)


NIGHTS = {}
if __name__ == "__main__":
    main()
