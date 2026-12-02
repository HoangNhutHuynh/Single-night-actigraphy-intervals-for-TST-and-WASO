#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - PHAN TICH DO NHAY HAU KIEM (post-hoc sensitivity analyses), sau khi Test da duoc danh gia.

Khong sua 08_route2_models.py (da khoa hash); chi import ham tu file do. Mot lan chay, ghi vao mot thu muc ket qua.
Phan vung giu nguyen: Train 883 / Cal 350 / Test 528. Khong ket qua nao o day duoc dung de sua pipeline chinh.

  R.  Tai tao pipeline chinh (beta = 0,1) va doi chieu voi results/route2_test_beta0.1/per_night.csv.
  C1. B1/B4 co dich vi tri (location shift) uoc luong tren Train (xac suat epoch OOF), Cal chi dung cho conformal.
      C1a: dich vi tri, giu san s_min cua ban goc (lay tu B4) cho ca B1 va B4.
      C1b: dich vi tri, B1 dung san s_min cua chinh no (sua K3).
  BMI. C0 voi gia tri thieu dien bang trung vi Train (ban khoa dien bang trung vi cua chinh tap du doan).
  C2. Thuat toan co dien tren epoch 30 s nhu Palotti et al. 2019 ap dung cho MESA: Cole-Kripke (Cole 1992, he so
      404/598/326/441/1408/508/350, P = 1e-5, ngu neu D < 1) va Sadeh (1994, he so goc 0,703 cho ln(x+1); ngu neu PS > 0).
      TST/WASO trong doan REST -> CQR cap dem tren [TST_thuat_toan, WASO_thuat_toan, do dai REST].
  C3. Mo hinh chuoi sau (1D-CNN gian no + BiLSTM) tren toan doan REST: 5 fold trong Train (OOF cho Train),
      dung som tren 15% nguoi cua phan train trong fold; Cal/Test = trung binh 5 mo hinh fold. Nhiet do tren Train OOF.
      Tong hop cap dem nhu B2 -> CQR (B2_DL). Sieu tham so co dinh truoc, khong tinh chinh.

Chay (Windows, 2 GPU):
  python 11_posthoc_sensitivity.py --confirm-posthoc --gpus 0,1
Thu code, khong cham Cal/Test (chia gia tren mot phan Train):
  python 11_posthoc_sensitivity.py --smoke 150 [--skip-dl] [--dl-max-epochs 2]
Ket qua: results/route2_posthoc_sensitivity/ (metrics.json, summary.csv, per_night.csv, dl_log.csv).
"""
import argparse, copy, json, os, platform, sys, time
import importlib.util
import numpy as np, pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "08_route2_models.py"))
r2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r2)
TARGETS = r2.TARGETS
BETA = 0.1
N_BOOT = 2000
DL_CFG = dict(channels=64, kernel=7, dilations=(1, 2, 4, 8), hidden=64, dropout=0.2, lr=1e-3, weight_decay=1e-4,
              batch=16, max_epochs=40, patience=6, inner_val=0.15, seed=0)


# ============================================================================= tien ich
def versions():
    v = dict(python=sys.version.split()[0], platform=platform.platform())
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "torch"):
        try:
            m = __import__(mod); v[mod] = m.__version__
        except Exception as e:  # noqa
            v[mod] = f"khong co ({type(e).__name__})"
    try:
        import torch
        v["cuda"] = torch.version.cuda; v["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return v


def boot(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                p=float(max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / N_BOOT)))


def cqr(Xtr, Ytr, Xcal, Ycal, Xte, seed=0):
    lo, hi = np.zeros((len(Xte), 2)), np.zeros((len(Xte), 2))
    for k, t in enumerate(TARGETS):
        m05 = r2.lgb_reg("quantile", 0.05, seed).fit(Xtr, Ytr[:, k]); m95 = r2.lgb_reg("quantile", 0.95, seed).fit(Xtr, Ytr[:, k])
        a, b = m05.predict(Xcal), m95.predict(Xcal); a, b = np.minimum(a, b), np.maximum(a, b)
        q = r2.conf_q(np.maximum(a - Ycal[:, k], Ycal[:, k] - b))
        a, b = m05.predict(Xte), m95.predict(Xte); a, b = np.minimum(a, b), np.maximum(a, b)
        lo[:, k], hi[:, k] = a - q, b + q
    return lo, hi


def interval_block(lo, hi):
    return dict(pt=0.5 * (lo + hi), lo=lo, hi=hi)


# ============================================================================= C1: B1/B4 co dich vi tri
def cal_samples(S_cal, y_cal, smin):
    m, sd, _ = r2.sample_summary(S_cal); s = np.maximum(sd, smin); r = np.abs(y_cal - m) / s
    return r2.conf_q(r.max(1)), np.array([r2.conf_q(r[:, k]) for k in range(2)])


def apply_samples(S, q, qk, smin):
    m, sd, h = r2.sample_summary(S); s = np.maximum(sd, smin)
    o = dict(pt=m, lo=m - qk * s, hi=m + qk * s, jlo=m - q * s, jhi=m + q * s)
    fac = q * s / np.maximum(h, 0.5)
    o["samples"] = [np.maximum(mm + (X - mm) * ff, 0.0) for X, mm, ff in zip(S, m, fac)]
    o["prob"] = {name: np.array([((X[:, TARGETS.index(t)] < v) if op == "lt" else (X[:, TARGETS.index(t)] > v)).mean()
                                 for X in o["samples"]]) for name, (t, op, v) in r2.THRESH.items()}
    return o


# ============================================================================= C2: thuat toan co dien
def cole_kripke(a):
    s = pd.Series(a); w = {-4: 404, -3: 598, -2: 326, -1: 441, 0: 1408, 1: 508, 2: 350}
    d = 1e-5 * sum(c * s.shift(-k).fillna(0.0) for k, c in w.items())
    return (d < 1.0).to_numpy()


def sadeh(a):
    s = pd.Series(a)
    mean = s.rolling(11, center=True, min_periods=1).mean()
    sd = s.rolling(6, min_periods=1).std().fillna(0.0)
    nat = ((s >= 50) & (s < 100)).astype(float).rolling(11, center=True, min_periods=1).sum()
    ps = 7.601 - 0.065 * mean - 1.08 * nat - 0.056 * sd - 0.703 * np.log(s + 1.0)
    return (ps > 0).to_numpy()


def kappa_report(pred, ids, nights):
    y = np.concatenate([nights[m]["label"] for m in ids]); p = np.concatenate([pred[m] for m in ids]); k = y >= 0
    return dict(kappa=float(cohen_kappa_score(y[k], p[k].astype(int))), accuracy=float((y[k] == p[k]).mean()),
                sensitivity_sleep=float(p[k][y[k] == 1].mean()), specificity_wake=float(1 - p[k][y[k] == 0].mean()))


# ============================================================================= C3: mo hinh chuoi sau
_GPU = {"id": None}


def _init_gpu(q):
    _GPU["id"] = q.get()


def dl_inputs(nights, ids, mu, sd):
    X, Y = {}, {}
    for m in ids:
        a = nights[m]["activity"]; miss = np.isnan(a).astype(np.float32)
        z = ((np.log1p(np.nan_to_num(a, nan=0.0)) - mu) / sd).astype(np.float32)
        T = len(a); tf = (np.arange(T) / max(T - 1, 1)).astype(np.float32)
        X[m] = np.stack([z, miss, tf]); Y[m] = nights[m]["label"].astype(np.int8)
    return X, Y


def _dl_job(job):
    import torch, torch.nn as nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    k, X, Y, tr, va, oof, pred, cfg, n_threads = job
    gid = _GPU["id"]
    dev = torch.device(f"cuda:{gid}" if gid is not None and torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(n_threads)
    torch.manual_seed(cfg["seed"] + k); rng = np.random.default_rng(cfg["seed"] + k)

    class Net(nn.Module):
        def __init__(s):
            super().__init__(); c = cfg["channels"]; layers = []; cin = 3
            for d in cfg["dilations"]:
                layers += [nn.Conv1d(cin, c, cfg["kernel"], padding=d * (cfg["kernel"] // 2), dilation=d), nn.GELU()]; cin = c
            s.conv = nn.Sequential(*layers); s.drop = nn.Dropout(cfg["dropout"])
            s.lstm = nn.LSTM(c, cfg["hidden"], batch_first=True, bidirectional=True); s.head = nn.Linear(2 * cfg["hidden"], 1)

        def forward(s, x, L):
            h = s.drop(s.conv(x)).transpose(1, 2)
            p = pack_padded_sequence(h, L.cpu(), batch_first=True, enforce_sorted=False)
            o, _ = s.lstm(p); o, _ = pad_packed_sequence(o, batch_first=True, total_length=x.shape[-1])
            return s.head(s.drop(o)).squeeze(-1)

    def batch(ids):
        L = np.array([X[m].shape[1] for m in ids]); T = L.max()
        x = np.zeros((len(ids), 3, T), np.float32); y = np.full((len(ids), T), -1, np.int64)
        for i, m in enumerate(ids):
            x[i, :, : L[i]] = X[m]; y[i, : L[i]] = Y[m]
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev), torch.from_numpy(L)

    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bce = nn.BCEWithLogitsLoss()

    def val_loss():
        net.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va), cfg["batch"]):
                x, y, L = batch(va[i: i + cfg["batch"]]); lg = net(x, L); mk = y >= 0
                tot += float(bce(lg[mk], y[mk].float())) * int(mk.sum()); n += int(mk.sum())
        return tot / max(n, 1)

    best, best_state, bad, best_ep, hist = np.inf, None, 0, -1, []
    pos = (gid or 0) if gid is not None else 0
    bar = tqdm(range(cfg["max_epochs"]), desc=f"DL fold {k} ({dev})", position=pos, leave=True, file=sys.stdout)
    for ep in bar:
        net.train(); order = rng.permutation(len(tr)); tl = []
        for i in range(0, len(order), cfg["batch"]):
            x, y, L = batch([tr[j] for j in order[i: i + cfg["batch"]]]); lg = net(x, L); mk = y >= 0
            loss = bce(lg[mk], y[mk].float()); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl.append(float(loss))
        vl = val_loss(); hist.append((ep, float(np.mean(tl)), vl)); bar.set_postfix(train=f"{np.mean(tl):.4f}", val=f"{vl:.4f}")
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep, 0; best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    bar.close()
    net.load_state_dict(best_state); net.eval(); out = {}
    with torch.no_grad():
        ids = oof + pred
        for i in range(0, len(ids), cfg["batch"]):
            b = ids[i: i + cfg["batch"]]; x, _, L = batch(b); pr = torch.sigmoid(net(x, L)).cpu().numpy()
            for j, m in enumerate(b):
                out[m] = pr[j, : L[j]].astype(np.float64)
    return dict(fold=k, best_epoch=best_ep, best_val=best, hist=hist, oof={m: out[m] for m in oof}, pred={m: out[m] for m in pred})


def run_dl(nights, tr, pred_ids, folds, gpus, cfg):
    a = np.concatenate([np.log1p(np.nan_to_num(nights[m]["activity"], nan=0.0)) for m in tr])
    mu, sd = float(a.mean()), float(a.std() + 1e-6)
    X, Y = dl_inputs(nights, tr + pred_ids, mu, sd)
    jobs = []
    for k in range(r2.N_FOLDS):
        ftr = [m for m in tr if folds[m] != k]; oof = [m for m in tr if folds[m] == k]
        rr = np.random.default_rng(cfg["seed"] + 100 + k); perm = [ftr[i] for i in rr.permutation(len(ftr))]
        nv = max(1, int(round(cfg["inner_val"] * len(perm))))
        jobs.append((k, X, Y, perm[nv:], perm[:nv], oof, pred_ids, cfg, max(1, os.cpu_count() // 2)))
    import torch
    if gpus and torch.cuda.is_available():
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        ctx = mp.get_context("spawn"); man = ctx.Manager(); q = man.Queue()
        for g in gpus:
            q.put(g)
        with ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx, initializer=_init_gpu, initargs=(q,)) as ex:
            res = list(ex.map(_dl_job, jobs))
    else:
        print("Khong co GPU: chay DL tren CPU (chi phu hop de thu code).", flush=True)
        res = [_dl_job(j) for j in jobs]
    P = {}
    for r in res:
        P.update(r["oof"])
    for m in pred_ids:
        P[m] = np.mean([r["pred"][m] for r in res], axis=0)
    log = [dict(fold=r["fold"], epoch=e, train_loss=tl, val_loss=vl, best_epoch=r["best_epoch"]) for r in res for (e, tl, vl) in r["hist"]]
    return P, pd.DataFrame(log), dict(mu=mu, sd=sd)


# ============================================================================= chuong trinh chinh
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--confirm-posthoc", action="store_true", help="bat buoc khi chay tren Cal/Test that")
    ap.add_argument("--smoke", type=int, default=0, help="thu code: chi dung N nguoi Train, chia gia train/cal/test")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--dl-max-epochs", type=int, default=DL_CFG["max_epochs"])
    a = ap.parse_args()
    cfg = dict(DL_CFG, max_epochs=a.dl_max_epochs)
    tag = "route2_posthoc_sensitivity" + (f"_smoke{a.smoke}" if a.smoke else "")
    out_dir = os.path.join(HERE, "results", tag)
    if not a.smoke:
        if not a.confirm_posthoc:
            sys.exit("Chay tren Test chi voi --confirm-posthoc.")
        if not os.path.exists(os.path.join(HERE, "POSTHOC_LOG.md")):
            sys.exit("Chua co POSTHOC_LOG.md (khai bao phan tich truoc khi chay).")
        if os.path.exists(os.path.join(out_dir, "metrics.json")):
            sys.exit(f"Ket qua da ton tai o {out_dir} - khong chay lai.")
        if a.skip_dl or a.dl_max_epochs != DL_CFG["max_epochs"]:
            sys.exit("Lan chay chinh thuc phai gom C3 voi cau hinh khai bao truoc.")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time(); V = versions(); print("phien ban:", json.dumps(V), flush=True)
    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]

    D, nights = r2.load(a.mesa); r2.NIGHTS = nights
    train = D.index[D.split == "train"].tolist(); cal = D.index[D.split == "cal"].tolist(); test = D.index[D.split == "test"].tolist()
    if a.smoke:
        ids = train[: a.smoke]; n1, n2 = int(0.6 * len(ids)), int(0.8 * len(ids))
        train, cal, test = ids[:n1], ids[n1:n2], ids[n2:]
        print(f"SMOKE: chia gia tu Train -> {len(train)}/{len(cal)}/{len(test)}; Cal/Test that khong duoc doc.", flush=True)
    Ytr, Yca, Yte = (D.loc[x, TARGETS].to_numpy() for x in (train, cal, test))
    res = dict(note="Phan tich do nhay hau kiem (post-hoc), sau khi Test da duoc danh gia; khong thuoc ke hoach khoa.",
               versions=V, n=dict(train=len(train), cal=len(cal), test=len(test)), dl_cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()})

    # ---------------- R: tai tao pipeline chinh
    EF = {m: r2.epoch_features(nights[m], False) for m in tqdm(train + cal + test, desc="dac trung epoch", file=sys.stdout)}
    folds = r2.assign_folds(train, 0)
    P = r2.epoch_oof(train, EF, nights, folds, 0); T = r2.fit_temperature(P, train, nights)
    P = {m: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / T) for m, p in P.items()}
    f = r2.fit_all(train, D, nights, EF, P, 0)
    final = r2.fit_epoch(train, EF, nights, 0)
    for m in cal + test:
        P[m] = expit(logit(np.clip(final.predict_proba(EF[m])[:, 1], 1e-6, 1 - 1e-6)) / T)
    SAMP = r2.make_samples(train + cal + test, P, f.A, f.init, f.prior, np.random.default_rng(0), BETA)
    smin4 = np.percentile(np.array([SAMP[m][1].std(0) for m in train]), 5, axis=0)
    Rc = r2.predict_raw(f, cal, D, nights, P, SAMP); Rc["sd"] = f.sd
    c = r2.calibrate(Rc, Yca, smin4)
    Rt = r2.predict_raw(f, test, D, nights, P, SAMP); Rt["sd"] = f.sd
    O = r2.apply(Rt, c, f.sd)
    res["epoch_lgbm"] = dict(train_oof=r2.epoch_report(P, train, nights), test=r2.epoch_report(P, test, nights), temperature=T)
    if not a.smoke:
        ref = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0).loc[test]
        rep = {}
        for B in ("B0", "B1", "B2", "B3", "B4", "C0"):
            for k, t in enumerate(TARGETS):
                rep[f"{B}_{t}"] = float(max(np.abs(O[B]["lo"][:, k] - ref[f"{B}_{t}_lo"]).max(), np.abs(O[B]["hi"][:, k] - ref[f"{B}_{t}_hi"]).max()))
        res["reproduction_max_abs_diff_min"] = rep
        print("tai tao (sai lech tuyet doi lon nhat, phut):", json.dumps(rep), flush=True)

    rng = np.random.default_rng(1)

    # ---------------- C1: dich vi tri tren Train OOF
    c1 = {}
    for i, B in ((0, "B1"), (1, "B4")):
        med = np.array([np.median(SAMP[m][i], 0) for m in train]); c1[f"{B}_shift"] = (Ytr - med).mean(0).tolist()
        c1[f"{B}_smin_own"] = np.percentile(np.array([SAMP[m][i].std(0) for m in train]), 5, axis=0).tolist()
    c1["smin_original_from_B4"] = smin4.tolist()
    shifted = {B: {m: np.maximum(SAMP[m][i] + np.array(c1[f"{B}_shift"]), 0.0) for m in cal + test} for i, B in ((0, "B1"), (1, "B4"))}
    variants = {"C1a_shift": {"B1": smin4, "B4": smin4}, "C1b_shift_ownfloor": {"B1": np.array(c1["B1_smin_own"]), "B4": smin4}}
    for vname, floors in variants.items():
        Ov = dict(O)
        for B in ("B1", "B4"):
            q, qk = cal_samples([shifted[B][m] for m in cal], Yca, floors[B])
            Ov[B] = apply_samples([shifted[B][m] for m in test], q, qk, floors[B])
        ev, _ = r2.evaluate(Ov, Yte, test, D, f.sd, rng)
        c1[vname] = dict(methods={B: {k: v for k, v in ev["methods"][B].items() if k != "subgroups"} for B in ("B1", "B4")},
                         subgroups={B: ev["methods"][B]["subgroups"] for B in ("B1", "B4")},
                         comparisons={k: v for k, v in ev["comparisons"].items() if k.startswith("H1") or "B4_minus" in k})
        print(vname, json.dumps({B: {t: round(c1[vname]["methods"][B][t]["width_median"], 1) for t in TARGETS} for B in ("B1", "B4")}),
              json.dumps({k: [round(v["mean"], 3), [round(x, 3) for x in v["ci"]], v.get("p_holm")] for k, v in c1[vname]["comparisons"].items() if k.startswith("H1")}), flush=True)
    res["C1"] = c1

    # ---------------- BMI: dien trung vi Train cho C0
    cols = ["nsrr_age", "male", "nsrr_bmi"]; med_tr = D.loc[train, cols].median()

    def cov_tf(ids):
        C = D.loc[ids, cols].copy(); C["rest_min"] = [len(nights[m]["activity"]) * 0.5 for m in ids]; return C.fillna(med_tr)
    Xc, Xt = cov_tf(cal), cov_tf(test); lo, hi = np.zeros((len(test), 2)), np.zeros((len(test), 2))
    for k, t in enumerate(TARGETS):
        a_, b_ = f.c0_models[t][0.05].predict(Xc), f.c0_models[t][0.95].predict(Xc); a_, b_ = np.minimum(a_, b_), np.maximum(a_, b_)
        q = r2.conf_q(np.maximum(a_ - Yca[:, k], Yca[:, k] - b_))
        a_, b_ = f.c0_models[t][0.05].predict(Xt), f.c0_models[t][0.95].predict(Xt); a_, b_ = np.minimum(a_, b_), np.maximum(a_, b_)
        lo[:, k], hi[:, k] = a_ - q, b_ + q
    bmi = dict(n_missing_cal=int(D.loc[cal, cols].isna().any(axis=1).sum()), n_missing_test=int(D.loc[test, cols].isna().any(axis=1).sum()))
    for k, t in enumerate(TARGETS):
        for lab, (L, H) in (("locked", (O["C0"]["lo"][:, k], O["C0"]["hi"][:, k])), ("train_median", (lo[:, k], hi[:, k]))):
            cov = (Yte[:, k] >= L) & (Yte[:, k] <= H)
            bmi[f"{t}_{lab}"] = dict(coverage=float(cov.mean()), width_median=float(np.median(H - L)), winkler=float(r2.winkler(Yte[:, k], L, H).mean()))
        bmi[f"{t}_max_abs_diff_bounds"] = float(max(np.abs(lo[:, k] - O["C0"]["lo"][:, k]).max(), np.abs(hi[:, k] - O["C0"]["hi"][:, k]).max()))
    res["BMI_imputation_check"] = bmi; print("BMI:", json.dumps(bmi), flush=True)

    # ---------------- C2: Cole-Kripke, Sadeh
    O2 = dict(O); res["C2"] = {}
    for name, fn in (("ColeKripke", cole_kripke), ("Sadeh", sadeh)):
        pred = {m: fn(np.nan_to_num(nights[m]["activity"], nan=0.0)) for m in train + cal + test}
        st = pd.DataFrame({m: r2.stats_point(pred[m]) for m in train + cal + test}, index=["algo_TST", "algo_WASO"]).T
        st["rest_min"] = [len(nights[m]["activity"]) * 0.5 for m in st.index]
        lo, hi = cqr(st.loc[train], Ytr, st.loc[cal], Yca, st.loc[test]); O2[name] = interval_block(lo, hi)
        e = st.loc[test, ["algo_TST", "algo_WASO"]].to_numpy() - Yte
        res["C2"][name] = dict(epoch_test=kappa_report(pred, test, nights), epoch_train=kappa_report(pred, train, nights),
                               raw_bias=e.mean(0).tolist(), raw_loa=[(float(e[:, k].mean() - 1.96 * e[:, k].std()), float(e[:, k].mean() + 1.96 * e[:, k].std())) for k in range(2)],
                               raw_mae=np.abs(e).mean(0).tolist())
        print(name, json.dumps(res["C2"][name]["epoch_test"]), flush=True)

    # ---------------- C3: 1D-CNN + BiLSTM
    if not a.skip_dl:
        Pdl, log, norm = run_dl(nights, train, cal + test, folds, gpus, cfg)
        log.to_csv(os.path.join(out_dir, "dl_log.csv"), index=False)
        Tdl = r2.fit_temperature(Pdl, train, nights)
        Pdl = {m: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / Tdl) for m, p in Pdl.items()}
        NF = pd.DataFrame([r2.night_features(nights[m], Pdl[m]) for m in train + cal + test], index=train + cal + test)
        lo, hi = cqr(NF.loc[train], Ytr, NF.loc[cal], Yca, NF.loc[test]); O2["B2_DL"] = interval_block(lo, hi)
        res["C3"] = dict(epoch_train_oof=r2.epoch_report(Pdl, train, nights), epoch_test=r2.epoch_report(Pdl, test, nights),
                         temperature=Tdl, input_norm=norm,
                         best_epochs=log.groupby("fold").best_epoch.first().astype(int).tolist())
        print("C3:", json.dumps(res["C3"]), flush=True)

    # ---------------- danh gia chung + so sanh ghep cap
    ev, per = r2.evaluate(O2, Yte, test, D, f.sd, rng)
    new = [B for B in ("ColeKripke", "Sadeh", "B2_DL") if B in O2]
    res["new_methods"] = {B: ev["methods"][B] for B in new + ["B2", "B0", "C0"]}
    comp = {}
    for B in new:
        for ref_ in ("B2", "B0", "C0"):
            for t in TARGETS:
                comp[f"{t}_winkler_{B}_minus_{ref_}"] = boot(per[f"{B}_{t}_winkler"] - per[f"{ref_}_{t}_winkler"], rng)
                comp[f"{t}_width_{B}_minus_{ref_}"] = boot((per[f"{B}_{t}_hi"] - per[f"{B}_{t}_lo"]) - (per[f"{ref_}_{t}_hi"] - per[f"{ref_}_{t}_lo"]), rng)
    res["comparisons_new"] = comp
    per.to_csv(os.path.join(out_dir, "per_night.csv"))
    rows = []
    for B, r in ev["methods"].items():
        for t in TARGETS:
            rows.append(dict(analysis="main+C2/C3", method=B, target=t, coverage=r[t]["coverage"], width_median=r[t]["width_median"],
                             winkler=r[t]["winkler_mean"], bias=r[t]["bias"], mae=r[t]["mae"]))
    for vname in variants:
        for B in ("B1", "B4"):
            for t in TARGETS:
                r = c1[vname]["methods"][B][t]
                rows.append(dict(analysis=vname, method=B, target=t, coverage=r["coverage"], width_median=r["width_median"],
                                 winkler=r["winkler_mean"], bias=r["bias"], mae=r["mae"]))
    S = pd.DataFrame(rows).round(3); S.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    res["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(S.to_string(index=False)); print("xong sau", res["runtime_min"], "phut ->", out_dir)


if __name__ == "__main__":
    main()
