#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - phan tich hau kiem theo phan bien Q1 (Major Revision). Khai bao: POSTHOC_LOG.md, muc 20. THAM DO.

Khong sua 08_route2_models.py; chi import ham. Phan vung giu nguyen (Train 883 / Cal 350 / Test 528), beta = 0,1.
  C1 Tai lap phan tich chinh (fit lai pipeline dong bang), so voi per_night da luu.
  C2 B2 va C0 o muc danh nghia 50/80/90/95%: fit lai hoi quy phan vi o (a/2, 1-a/2), conformal o muc a.
  C3 Bootstrap tap Cal (2000 lan) cho luong tu conformal cua B2/C0 (90%): phan bo q, coverage va width Test.
  C4 CQR bat doi xung (Romano 2019, luong tu rieng cho hai duoi, moi duoi a/2) cho B2/C0.
  C5 PIT cho cac phuong phap co mau du bao (B0, B1, B3, B4): bieu do 10 o, kiem dinh chi-binh-phuong.
  C6 Baseline long nhau trong cung khung CQR LightGBM-phan vi 90%: R0 hang so, R1 nhan khau, R2 thoi gian rest,
     R3 R1+R2 (dien median Train), R4 R3 + tom tat van dong, R5 R4 + tong hop xac suat epoch, R6 vendor TST/WASO + rest.
  C7 D3 quy tac cua so khong dung PSG: trong daybynoon cua dong bat dau PSG, gop cac doan REST* cach nhau <= 60 min,
     lay khoi dai nhat; dich = PSG ca dem; fit lai toan bo pipeline. Khong doan REST* -> giu cua so chinh (dem lai).
  C8 O con thieu cua thiet ke giai thua B1/B4 x dich vi tri x san: B1 dung san cua chinh no, KHONG dich vi tri
     (cac o con lai da co: chinh, C1a, C1b o 11_posthoc_sensitivity.py).
Chay chinh thuc (mot lan):  python 20_posthoc_review.py --mesa E:\\Hoang\\mesa --confirm-posthoc --workers 4
Thu code (chi Train):       python 20_posthoc_review.py --mesa ... --smoke 120
Ket qua: results/route2_posthoc_review/
"""
import argparse, json, os, sys, time
import importlib.util
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import expit, logit
from scipy.stats import chisquare, binomtest
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn)); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


r2 = _imp("r2", "08_route2_models.py")
prep = _imp("prep", "07_prep_mesa.py")
TARGETS = r2.TARGETS; BETA = 0.1; N_BOOT = 2000; G = {}
DEMO = ["nsrr_age", "male", "nsrr_bmi"]
ACT = ["la_mean", "la_sd", "la_p10", "la_p50", "la_p90", "frac_zero", "frac_imm", "imm_longest", "imm_nbouts", "mob_bouts_per_h"]
PROB = ["exp_tst", "hard_tst", "hard_waso", "mean_entropy"]


def J(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def boot(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], p=float(max(p, 1 / N_BOOT)))


def iv_metrics(y, lo, hi, a=0.10):
    cov = (y >= lo) & (y <= hi); w = hi - lo
    return dict(coverage=float(cov.mean()), coverage_ci=list(r2.wilson(int(cov.sum()), len(cov))), width_median=float(np.median(w)),
                width_mean=float(w.mean()), winkler=float(r2.winkler(y, lo, hi, a).mean()), below=int((y < lo).sum()), above=int((y > hi).sum()))


# ============================================================================= pipeline dong bang (nhu 14.run_frozen, tra them thanh phan)
def fit_frozen(D, nights, train, cal, test, rng_seed=0):
    r2.NIGHTS = nights
    EF = {m: r2.epoch_features(nights[m], False) for m in tqdm(train + cal + test, desc="dac trung epoch", file=sys.stdout)}
    folds = r2.assign_folds(train, 0)
    P = r2.epoch_oof(train, EF, nights, folds, 0); T = r2.fit_temperature(P, train, nights)
    P = {m: expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / T) for m, p in P.items()}
    f = r2.fit_all(train, D, nights, EF, P, 0)
    final = r2.fit_epoch(train, EF, nights, 0)
    for m in cal + test:
        P[m] = expit(logit(np.clip(final.predict_proba(EF[m])[:, 1], 1e-6, 1 - 1e-6)) / T)
    SAMP = r2.make_samples(train + cal + test, P, f.A, f.init, f.prior, np.random.default_rng(rng_seed), BETA)
    smin = np.percentile(np.array([SAMP[m][1].std(0) for m in train]), 5, axis=0)
    Rc = r2.predict_raw(f, cal, D, nights, P, SAMP); Rc["sd"] = f.sd
    c = r2.calibrate(Rc, D.loc[cal, TARGETS].to_numpy(), smin)
    Rt = r2.predict_raw(f, test, D, nights, P, SAMP); Rt["sd"] = f.sd
    O = r2.apply(Rt, c, f.sd)
    res, per = r2.evaluate(O, D.loc[test, TARGETS].to_numpy(), test, D, f.sd, np.random.default_rng(1))
    res["info"] = dict(temperature=T)
    NFtr = pd.DataFrame([r2.night_features(nights[m], P[m]) for m in train], index=train)[f.nf_cols]
    return dict(f=f, P=P, SAMP=SAMP, smin=smin, Rc=Rc, Rt=Rt, c=c, O=O, res=res, per=per, NFtr=NFtr)


def cqr(Xtr, Ytr, Xc, Yc, Xte, a=0.10, asym=False):
    """CQR LightGBM-phan vi (cung tham so voi 08). X None -> phan vi hang so tu Train."""
    lo = {}; hi = {}
    for k, t in enumerate(TARGETS):
        if Xtr is None:
            ql, qh = np.quantile(Ytr[:, k], [a / 2, 1 - a / 2]); lo[t] = (np.full(len(Yc), ql), np.full(len(Xte), ql)); hi[t] = (np.full(len(Yc), qh), np.full(len(Xte), qh))
        else:
            ml = r2.lgb_reg("quantile", a / 2, 0).fit(Xtr, Ytr[:, k]); mh = r2.lgb_reg("quantile", 1 - a / 2, 0).fit(Xtr, Ytr[:, k])
            lo[t] = (ml.predict(Xc), ml.predict(Xte)); hi[t] = (mh.predict(Xc), mh.predict(Xte))
    L, H = np.zeros((len(Xte), 2)), np.zeros((len(Xte), 2)); Q = {}
    for k, t in enumerate(TARGETS):
        lc, hc = np.minimum(*[lo[t][0], hi[t][0]]), np.maximum(lo[t][0], hi[t][0]); lt, ht = np.minimum(lo[t][1], hi[t][1]), np.maximum(lo[t][1], hi[t][1])
        if asym:
            ql = r2.conf_q(lc - Yc[:, k], a / 2); qh = r2.conf_q(Yc[:, k] - hc, a / 2); Q[t] = [float(ql), float(qh)]
        else:
            ql = qh = r2.conf_q(np.maximum(lc - Yc[:, k], Yc[:, k] - hc), a); Q[t] = float(ql)
        L[:, k] = lt - ql; H[:, k] = ht + qh
    return L, H, Q


def pit(S_list, y, rng):
    u = np.array([(S < yy).mean() + rng.random() * (S == yy).mean() for S, yy in zip(S_list, y)])
    h = np.histogram(u, bins=10, range=(0, 1))[0]
    return dict(counts=h.tolist(), chi2_p=float(chisquare(h).pvalue), frac_below_0_05=float((u < 0.05).mean()), frac_above_0_95=float((u > 0.95).mean()))


# ============================================================================= D3: cua so khong dung PSG
def d3_night(mid):
    M, ov = G["mesa"], G["ov"].loc[mid]
    x = pd.read_csv(os.path.join(M, "actigraphy", f"mesa-sleep-{mid:04d}.csv"),
                    usecols=["line", "offwrist", "activity", "interval", "wake", "daybynoon"] + prep.LIGHT, low_memory=False)
    x = x.sort_values("line").reset_index(drop=True)
    s0 = int(ov.line); delta = prep.secs(ov.linetime) - prep.secs(ov.starttime_psg)
    if delta < -43200: delta += 86400
    if delta > 43200: delta -= 86400
    day = x.loc[x.line == s0, "daybynoon"]
    if not len(day):
        return dict(info=dict(mesaid=mid, fallback=True, reason="no_psg_line"))
    rest = (x.interval.astype(str).str.upper().str.startswith("REST") & (x.daybynoon == day.iloc[0])).to_numpy()
    pos = np.flatnonzero(rest)
    if not len(pos):
        return dict(info=dict(mesaid=mid, fallback=True, reason="no_rest_in_day"))
    brk = np.flatnonzero(np.diff(pos) > 121)  # khoang trong > 120 epoch (60 min) thi tach khoi
    starts = np.r_[pos[0], pos[brk + 1]]; ends = np.r_[pos[brk], pos[-1]]
    j = int(np.argmax(ends - starts)); w = np.zeros(len(x), bool); w[starts[j]: ends[j] + 1] = True
    xw = x[w]
    t_mid = (xw.line.to_numpy() - s0) * 30.0 + delta + 15.0
    label = np.full(len(xw), -1, np.int8)
    st = prep.hypnogram(os.path.join(M, "polysomnography", "annotations-events-nsrr", f"mesa-sleep-{mid:04d}-nsrr.xml"))
    for a0, d, c in st:
        mm = (t_mid >= a0) & (t_mid < a0 + d)
        label[mm] = 1 if c in prep.SLEEP_CODES else (0 if c == "0" else -1)
    act = pd.to_numeric(xw.activity, errors="coerce").to_numpy(np.float32)
    act[pd.to_numeric(xw.offwrist, errors="coerce").fillna(1).to_numpy() > 0] = np.nan
    psg_len = sum(d for a0, d, c in st) / 30.0
    info = dict(mesaid=mid, fallback=False, n_blocks=int(len(starts)), n_epochs=int(w.sum()), epochs_labelled=int((label >= 0).sum()),
                psg_epochs=float(psg_len), frac_psg_covered=float((label >= 0).sum() / max(psg_len, 1)), frac_offwrist=float(np.isnan(act).mean()))
    return dict(activity=act, light=xw[prep.LIGHT].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32),
                wake_vendor=pd.to_numeric(xw.wake, errors="coerce").to_numpy(np.float32), label=label, info=info)


def _init(g):
    G.update(g)


def _job(mid):
    try:
        return mid, d3_night(mid)
    except Exception as e:  # noqa
        return mid, dict(error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--confirm-posthoc", action="store_true"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = os.path.join(HERE, "results", "route2_posthoc_review" + (f"_smoke{a.smoke}" if a.smoke else ""))
    if not a.smoke:
        if not a.confirm_posthoc:
            sys.exit("Chay tren Test chi voi --confirm-posthoc.")
        if "20_posthoc_review.py" not in open(os.path.join(HERE, "POSTHOC_LOG.md"), encoding="utf-8").read():
            sys.exit("POSTHOC_LOG.md chua khai bao muc 20.")
        if os.path.exists(os.path.join(out, "review_posthoc.json")):
            sys.exit(f"Ket qua da ton tai o {out} - khong chay lai.")
    os.makedirs(out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(20)
    D, nights = r2.load(a.mesa)
    train = D.index[D.split == "train"].tolist(); cal = D.index[D.split == "cal"].tolist(); test = D.index[D.split == "test"].tolist()
    if a.smoke:
        ids = train[: a.smoke]; n1, n2 = int(0.6 * len(ids)), int(0.8 * len(ids)); train, cal, test = ids[:n1], ids[n1:n2], ids[n2:]
        print(f"SMOKE: {len(train)}/{len(cal)}/{len(test)} tu Train; Cal/Test that khong duoc doc.", flush=True)
    use = train + cal + test; D = D.loc[use]; nights = {m: nights[m] for m in use}
    Ytr, Yc, Yt = (D.loc[s, TARGETS].to_numpy() for s in (train, cal, test))
    R = dict(note="Hau kiem theo phan bien Q1 (POSTHOC_LOG muc 20); tham do.", n=dict(train=len(train), cal=len(cal), test=len(test)))

    # ---------- C1
    F = fit_frozen(D, nights, train, cal, test); per = F["per"]; Rc, Rt = F["Rc"], F["Rt"]
    per.to_csv(os.path.join(out, "reproduced_per_night.csv"))
    if not a.smoke:
        p0 = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0).loc[test]
        R["C1_reproduction_max_abs_diff"] = {f"{B}_{t}_{e}": float((per[f"{B}_{t}_{e}"] - p0[f"{B}_{t}_{e}"]).abs().max())
                                             for B in ("B0", "B1", "B2", "B3", "B4", "C0") for t in TARGETS for e in ("lo", "hi")}

    # ---------- C2: nhieu muc danh nghia
    COVtr, COVc, COVt = (r2.covariates(D, s) for s in (train, cal, test))
    C2 = {}
    for al in (0.50, 0.20, 0.10, 0.05):
        for B, (Xtr, Xc, Xt) in (("B2", (F["NFtr"], Rc["NF"], Rt["NF"])), ("C0", (COVtr, COVc, COVt))):
            L, H, Q = cqr(Xtr, Ytr, Xc, Yc, Xt, al)
            C2[f"{B}|{int(round(100 * (1 - al)))}"] = dict(q=Q, **{t: iv_metrics(Yt[:, k], L[:, k], H[:, k], al) for k, t in enumerate(TARGETS)})
    R["C2_nominal_levels"] = C2

    # ---------- C3: bootstrap tap Cal
    C3 = {}
    for B in ("B2", "C0"):
        lc, hc = np.minimum(Rc[B + "_lo"], Rc[B + "_hi"]), np.maximum(Rc[B + "_lo"], Rc[B + "_hi"])
        lt, ht = np.minimum(Rt[B + "_lo"], Rt[B + "_hi"]), np.maximum(Rt[B + "_lo"], Rt[B + "_hi"])
        E = np.maximum(lc - Yc, Yc - hc); qs, cv, wd = [], [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(E), len(E)); q = np.array([r2.conf_q(E[i, k]) for k in range(2)])
            qs.append(q); cv.append(((Yt >= lt - q) & (Yt <= ht + q)).mean(0)); wd.append(np.median(ht - lt + 2 * q, 0))
        qs, cv, wd = map(np.array, (qs, cv, wd))
        C3[B] = {t: dict(q_p2_5_50_97_5=np.percentile(qs[:, k], [2.5, 50, 97.5]).tolist(), coverage_p2_5_50_97_5=np.percentile(cv[:, k], [2.5, 50, 97.5]).tolist(),
                         width_median_p2_5_50_97_5=np.percentile(wd[:, k], [2.5, 50, 97.5]).tolist(), frac_coverage_below_0_88=float((cv[:, k] < 0.88).mean()))
                 for k, t in enumerate(TARGETS)}
    R["C3_cal_bootstrap"] = C3

    # ---------- C4: CQR bat doi xung
    C4 = {}
    for B, (Xtr, Xc, Xt) in (("B2", (F["NFtr"], Rc["NF"], Rt["NF"])), ("C0", (COVtr, COVc, COVt))):
        L, H, Q = cqr(Xtr, Ytr, Xc, Yc, Xt, 0.10, asym=True)
        C4[B] = dict(q_lower_upper=Q, **{t: iv_metrics(Yt[:, k], L[:, k], H[:, k]) for k, t in enumerate(TARGETS)})
    R["C4_asymmetric_cqr"] = C4

    # ---------- C5: PIT
    R["C5_pit"] = {f"{B}|{t}": pit([S[:, k] for S in F["O"][B]["samples"]], Yt[:, k], rng) for B in ("B0", "B1", "B3", "B4") for k, t in enumerate(TARGETS)}

    # ---------- C6: baseline long nhau
    def frame(ids, NF):
        X = D.loc[ids, DEMO].copy(); X = X.fillna(D.loc[train, DEMO].median())  # dien median Train
        X["rest_min"] = [len(nights[m]["activity"]) * 0.5 for m in ids]
        X[ACT + PROB] = NF[ACT + PROB].to_numpy()
        V = np.array([r2.vendor_stats(nights[m]) for m in ids]); X["vend_tst"], X["vend_waso"] = V[:, 0], V[:, 1]
        return X
    Xtr, Xc, Xt = frame(train, F["NFtr"]), frame(cal, Rc["NF"]), frame(test, Rt["NF"])
    spec = dict(R0=None, R1=DEMO, R2=["rest_min"], R3=DEMO + ["rest_min"], R4=DEMO + ["rest_min"] + ACT,
                R5=DEMO + ["rest_min"] + ACT + PROB, R6=["vend_tst", "vend_waso", "rest_min"])
    C6, PN = {}, pd.DataFrame(index=test)
    for name, cols in spec.items():
        L, H, Q = cqr(None if cols is None else Xtr[cols], Ytr, None if cols is None else Xc[cols], Yc, Xt[cols] if cols else Xt[["rest_min"]], 0.10)
        C6[name] = dict(features=cols, q=Q, **{t: iv_metrics(Yt[:, k], L[:, k], H[:, k]) for k, t in enumerate(TARGETS)})
        for k, t in enumerate(TARGETS):
            PN[f"{name}_{t}_width"] = H[:, k] - L[:, k]; PN[f"{name}_{t}_winkler"] = r2.winkler(Yt[:, k], L[:, k], H[:, k])
    for k, t in enumerate(TARGETS):
        PN[f"B2_{t}_width"] = (per[f"B2_{t}_hi"] - per[f"B2_{t}_lo"]).to_numpy(); PN[f"B2_{t}_winkler"] = per[f"B2_{t}_winkler"].to_numpy()
    PN.to_csv(os.path.join(out, "nested_per_night.csv"))
    pairs = [("R1", "R0"), ("R2", "R0"), ("R3", "R1"), ("R3", "R2"), ("R4", "R3"), ("R5", "R4"), ("B2", "R3"), ("B2", "R5"), ("R6", "R2"), ("B2", "R6")]
    C6["paired"] = {f"{x}_minus_{y}|{t}|{s}": boot(PN[f"{x}_{t}_{s}"] - PN[f"{y}_{t}_{s}"], rng) for x, y in pairs for t in TARGETS for s in ("width", "winkler")}
    R["C6_nested_baselines"] = C6

    # ---------- C8: B1 san rieng, khong dich vi tri
    smin1 = np.percentile(np.array([F["SAMP"][m][0].std(0) for m in train]), 5, axis=0)
    c8 = r2.calibrate(Rc, Yc, smin1); O8 = r2.apply(Rt, c8, F["f"].sd)
    res8, _ = r2.evaluate(O8, Yt, test, D, F["f"].sd, np.random.default_rng(1))
    R["C8_B1_ownfloor_noshift"] = dict(smin_B1_own=smin1.tolist(), smin_B4=F["smin"].tolist(), B1=res8["methods"]["B1"],
                                      B1_primary_reproduced=F["res"]["methods"]["B1"], B4_primary_reproduced=F["res"]["methods"]["B4"])

    # ---------- C7: D3 cua so khong dung PSG
    ov = pd.read_csv(os.path.join(a.mesa, "overlap", "mesa-actigraphy-psg-overlap.csv")).set_index("mesaid")
    with Pool(a.workers, initializer=_init, initargs=(dict(mesa=a.mesa, ov=ov),)) as pool:
        got = list(tqdm(pool.imap_unordered(_job, use, chunksize=4), total=len(use), desc="cua so D3", file=sys.stdout))
    n3, info = dict(nights), []
    for m, r in got:
        if "error" in r:
            sys.exit(f"Loi cua so D3 {m}: {r['error']}")
        info.append(r["info"])
        if not r["info"]["fallback"]:
            n3[m] = {k: r[k] for k in ("activity", "light", "wake_vendor", "label")}
    I = pd.DataFrame(info); I.to_csv(os.path.join(out, "d3_windows.csv"), index=False)
    F3 = fit_frozen(D, n3, train, cal, test); p3 = F3["per"]; p3.to_csv(os.path.join(out, "d3_per_night.csv"))
    C7 = dict(n_fallback=int(I.fallback.sum()), fallback_reasons=I.reason.value_counts().to_dict() if "reason" in I else {},
              epochs_median=float(I.n_epochs.median()), frac_psg_covered_median=float(I.frac_psg_covered.median()),
              n_frac_psg_covered_lt_0_5=int((I.frac_psg_covered < 0.5).sum()), n_test_frac_psg_covered_lt_0_5=int((I.set_index("mesaid").loc[test].frac_psg_covered < 0.5).sum()),
              methods={B: {t: F3["res"]["methods"][B][t] for t in TARGETS} for B in F3["res"]["methods"]}, compare_vs_reproduced={})
    for B in ("B2", "C0", "B0"):
        for t in TARGETS:
            C7["compare_vs_reproduced"][f"{B}_{t}_width"] = boot((p3[f"{B}_{t}_hi"] - p3[f"{B}_{t}_lo"]) - (per[f"{B}_{t}_hi"] - per[f"{B}_{t}_lo"]), rng)
            C7["compare_vs_reproduced"][f"{B}_{t}_winkler"] = boot(p3[f"{B}_{t}_winkler"] - per[f"{B}_{t}_winkler"], rng)
            c0 = (per[t] >= per[f"{B}_{t}_lo"]) & (per[t] <= per[f"{B}_{t}_hi"]); c3 = (p3[t] >= p3[f"{B}_{t}_lo"]) & (p3[t] <= p3[f"{B}_{t}_hi"])
            b, cc = int((c0 & ~c3).sum()), int((~c0 & c3).sum())
            C7["compare_vs_reproduced"][f"{B}_{t}_mcnemar"] = dict(covered_to_missed=b, missed_to_covered=cc, p=float(binomtest(b, b + cc).pvalue) if b + cc else None)
    R["C7_D3_window"] = C7

    R["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(R, open(os.path.join(out, "review_posthoc.json"), "w"), indent=1, default=J)
    print(json.dumps({k: R[k] for k in ("C1_reproduction_max_abs_diff", "C3_cal_bootstrap") if k in R}, indent=0, default=J)[:2500])
    print("xong ->", out, R["runtime_min"], "phut")


if __name__ == "__main__":
    main()
