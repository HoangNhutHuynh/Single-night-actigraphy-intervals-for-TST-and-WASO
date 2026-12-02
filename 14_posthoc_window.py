#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - phan tich do nhay ve CUA SO (hau kiem, sau phan bien vong 1). Khai bao: POSTHOC_LOG.md, muc 14.

Khong sua 08_route2_models.py (da khoa hash); chi import ham. Phan vung giu nguyen (Train 883 / Cal 350 / Test 528).
Chay lai dung pipeline dong bang (beta = 0,1) theo hai thiet ke:
  D1 'merged' : cua so = tu dau doan rest dau tien den cuoi doan rest cuoi cung giao voi dem PSG (gom ca khoang
                ho giua cac doan). Nguoi chi co mot doan giu nguyen cache cu. Dich = PSG ca dem (nhu phan tich chinh).
  D2 'within' : cua so goc, dich = TST/WASO PSG tinh CHI trong cua so (tu nhan XML theo epoch). Tach sai so phan loai
                khoi sai so cua so.
Kem: ma tran nham lan epoch (Test) cua bo phan loai chinh, kappa/do nhay/do dac hieu voi CI bootstrap theo nguoi;
     so sanh ghep cap D1 vs phan tich chinh (B2, C0, B0: width, Winkler) tren cung dich PSG ca dem.

Chay chinh thuc (mot lan):  python 14_posthoc_window.py --mesa E:\\Hoang\\mesa --confirm-posthoc --workers 4
Thu code (chi Train, chia gia):  python 14_posthoc_window.py --mesa ... --smoke 120
Ket qua: results/route2_posthoc_window/ (D1_merged/, D2_within/, epoch_confusion.json, d1_vs_primary.json).
"""
import argparse, json, os, sys, time
import importlib.util
from multiprocessing import Pool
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
BETA = 0.1
N_BOOT = 2000
G = {}


# ============================================================================= cua so gop
def merged_night(mid):
    """Tra ve dict mang cho cua so gop neu co >1 doan rest giao dem PSG, nguoc lai None."""
    M, ov, tib = G["mesa"], G["ov"].loc[mid], G["tib"].get(mid, np.nan)
    x = pd.read_csv(os.path.join(M, "actigraphy", f"mesa-sleep-{mid:04d}.csv"),
                    usecols=["line", "offwrist", "activity", "interval", "wake"] + prep.LIGHT, low_memory=False)
    x = x.sort_values("line").reset_index(drop=True)
    s0 = int(ov.line); delta = prep.secs(ov.linetime) - prep.secs(ov.starttime_psg)
    if delta < -43200: delta += 86400
    if delta > 43200: delta -= 86400
    n_psg = int(np.ceil((tib if np.isfinite(tib) else 480.0) * 2))
    psg = ((x.line >= s0) & (x.line < s0 + n_psg)).to_numpy()
    rest = x.interval.astype(str).str.upper().str.startswith("REST").to_numpy()
    lab = np.cumsum(np.r_[1, np.diff(rest.astype(int)) != 0])
    segs = np.unique(lab[rest & psg])
    if len(segs) <= 1:
        return None
    inseg = np.isin(lab, segs) & rest; pos = np.flatnonzero(inseg)
    w = np.zeros(len(x), bool); w[pos.min(): pos.max() + 1] = True
    xw = x[w]
    t_mid = (xw.line.to_numpy() - s0) * 30.0 + delta + 15.0
    label = np.full(len(xw), -1, np.int8)
    st = prep.hypnogram(os.path.join(M, "polysomnography", "annotations-events-nsrr", f"mesa-sleep-{mid:04d}-nsrr.xml"))
    for a, d, c in st:
        mm = (t_mid >= a) & (t_mid < a + d)
        label[mm] = 1 if c in prep.SLEEP_CODES else (0 if c == "0" else -1)
    act = pd.to_numeric(xw.activity, errors="coerce").to_numpy(np.float32)
    off = pd.to_numeric(xw.offwrist, errors="coerce").fillna(1).to_numpy() > 0
    act[off] = np.nan
    light = xw[prep.LIGHT].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    wake_v = pd.to_numeric(xw.wake, errors="coerce").to_numpy(np.float32)
    tst_xml = sum(d for a, d, c in st if c in prep.SLEEP_CODES) / 60.0
    info = dict(mesaid=mid, n_segments=int(len(segs)), n_epochs=int(w.sum()), gap_epochs=int(w.sum() - inseg[w].sum()),
                tst_in_window_min=float((label == 1).sum() / 2.0), tst_xml_min=tst_xml)
    return dict(activity=act, light=light, wake_vendor=wake_v, label=label, info=info)


def _init(g):
    G.update(g)


def _job(mid):
    try:
        return mid, merged_night(mid)
    except Exception as e:  # noqa
        return mid, dict(error=repr(e))


# ============================================================================= pipeline dong bang (nhu nhanh test cua 08)
def run_frozen(D, nights, train, cal, test, rng_seed=0):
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
    res["info"] = dict(temperature=T, epoch_test=r2.epoch_report(P, test, nights))
    return res, per, P


def boot(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def confusion(P, ids, nights, rng):
    """Ma tran nham lan epoch (nguong 0,5), CI bootstrap theo nguoi."""
    C = []
    for m in ids:
        y = nights[m]["label"]; k = y >= 0; yy = y[k]; pp = (P[m][k] >= 0.5).astype(int)
        C.append([((yy == 1) & (pp == 1)).sum(), ((yy == 1) & (pp == 0)).sum(), ((yy == 0) & (pp == 1)).sum(), ((yy == 0) & (pp == 0)).sum()])
    C = np.array(C, float)

    def met(c):
        tp, fn, fp, tn = c; n = c.sum(); po = (tp + tn) / n
        pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / n ** 2
        return dict(sens_sleep=tp / (tp + fn), spec_wake=tn / (tn + fp), ppv_sleep=tp / (tp + fp), npv_wake=tn / (tn + fn),
                    accuracy=po, balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)), kappa=(po - pe) / (1 - pe))
    est = met(C.sum(0)); B = [met(C[rng.integers(0, len(C), len(C))].sum(0)) for _ in range(N_BOOT)]
    out = {k: dict(est=float(v), ci=[float(np.percentile([b[k] for b in B], 2.5)), float(np.percentile([b[k] for b in B], 97.5))]) for k, v in est.items()}
    out["counts"] = dict(zip(["TP_sleep", "FN_sleep", "FP_sleep", "TN_wake"], C.sum(0).astype(int).tolist()))
    return out


def subset_cov(per, ids, B="B2"):
    out = {}
    for t in TARGETS:
        y = per.loc[ids, t]; cov = (y >= per.loc[ids, f"{B}_{t}_lo"]) & (y <= per.loc[ids, f"{B}_{t}_hi"])
        out[t] = dict(n=int(len(ids)), coverage=float(cov.mean()), ci=list(r2.wilson(cov.sum(), len(cov))),
                      width_median=float((per.loc[ids, f"{B}_{t}_hi"] - per.loc[ids, f"{B}_{t}_lo"]).median()))
    return out


def summary(res):
    rows = []
    for B, r in res["methods"].items():
        for t in TARGETS:
            rows.append(dict(method=B, target=t, coverage=r[t]["coverage"], cov_lo=r[t]["coverage_ci"][0], cov_hi=r[t]["coverage_ci"][1],
                             width_median=r[t]["width_median"], winkler=r[t]["winkler_mean"], bias=r[t]["bias"], mae=r[t]["mae"]))
    return pd.DataFrame(rows).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--confirm-posthoc", action="store_true"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = os.path.join(HERE, "results", "route2_posthoc_window" + (f"_smoke{a.smoke}" if a.smoke else ""))
    if not a.smoke:
        if not a.confirm_posthoc:
            sys.exit("Chay tren Test chi voi --confirm-posthoc.")
        if "14_posthoc_window.py" not in open(os.path.join(HERE, "POSTHOC_LOG.md"), encoding="utf-8").read():
            sys.exit("POSTHOC_LOG.md chua khai bao muc 14.")
        if os.path.exists(os.path.join(out, "d1_vs_primary.json")):
            sys.exit(f"Ket qua da ton tai o {out} - khong chay lai.")
    os.makedirs(out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(2)
    D, nights = r2.load(a.mesa)
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv")).set_index("mesaid")
    D["ahi_stratum"] = sp.loc[D.index, "ahi_stratum"]; D["nsrr_race"] = sp.loc[D.index, "nsrr_race"]
    train = D.index[D.split == "train"].tolist(); cal = D.index[D.split == "cal"].tolist(); test = D.index[D.split == "test"].tolist()
    if a.smoke:
        ids = train[: a.smoke]; n1, n2 = int(0.6 * len(ids)), int(0.8 * len(ids)); train, cal, test = ids[:n1], ids[n1:n2], ids[n2:]
        print(f"SMOKE: {len(train)}/{len(cal)}/{len(test)} tu Train; Cal/Test that khong duoc doc.", flush=True)
    use = train + cal + test; D = D.loc[use]; nights = {m: nights[m] for m in use}
    res_all = dict(note="Hau kiem cua so (POSTHOC_LOG muc 14); khong sua pipeline chinh.", n=dict(train=len(train), cal=len(cal), test=len(test)))

    # ---------- D2: cua so goc, dich trong cua so (+ ma tran nham lan epoch cua mo hinh chinh)
    D2 = D.copy()
    st = np.array([r2.stats_point(nights[m]["label"] == 1) for m in use])
    D2["TST"], D2["WASO"] = st[:, 0], st[:, 1]
    res2, per2, P2 = run_frozen(D2, nights, train, cal, test)
    os.makedirs(os.path.join(out, "D2_within"), exist_ok=True)
    json.dump(res2, open(os.path.join(out, "D2_within", "metrics.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    per2.to_csv(os.path.join(out, "D2_within", "per_night.csv")); summary(res2).to_csv(os.path.join(out, "D2_within", "summary.csv"), index=False)
    res_all["epoch_confusion_primary_model_test"] = confusion(P2, test, nights, rng)
    print("D2:\n", summary(res2).to_string(index=False), flush=True)

    # ---------- D1: cua so gop
    ov = pd.read_csv(os.path.join(a.mesa, "overlap", "mesa-actigraphy-psg-overlap.csv")).set_index("mesaid")
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv"))
    g = dict(mesa=a.mesa, ov=ov, tib=dict(zip(au.mesaid, au.TIB)))
    with Pool(a.workers, initializer=_init, initargs=(g,)) as pool:
        got = list(tqdm(pool.imap_unordered(_job, use, chunksize=4), total=len(use), desc="cua so gop", file=sys.stdout))
    n1 = dict(nights); info = []
    for m, r in got:
        if r is None:
            continue
        if "error" in r:
            sys.exit(f"Loi cua so gop {m}: {r['error']}")
        n1[m] = {k: r[k] for k in ("activity", "light", "wake_vendor", "label")}; info.append(r["info"])
    I = pd.DataFrame(info); os.makedirs(os.path.join(out, "D1_merged"), exist_ok=True); I.to_csv(os.path.join(out, "D1_merged", "merged_windows.csv"), index=False)
    multi = [m for m in test if m in set(I.mesaid)] if len(I) else []
    res1, per1, P1 = run_frozen(D, n1, train, cal, test)
    json.dump(res1, open(os.path.join(out, "D1_merged", "metrics.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    per1.to_csv(os.path.join(out, "D1_merged", "per_night.csv")); summary(res1).to_csv(os.path.join(out, "D1_merged", "summary.csv"), index=False)
    res_all["epoch_confusion_merged_model_test"] = confusion(P1, test, n1, rng)
    res_all["merged"] = dict(n_multi_all=int(len(I)), n_multi_test=len(multi),
                             gap_minutes_median=float(I.gap_epochs.median() / 2) if len(I) else None)
    print("D1:\n", summary(res1).to_string(index=False), flush=True)

    # ---------- D1 so voi phan tich chinh (cung dich PSG ca dem)
    if not a.smoke:
        per0 = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0).loc[test]
        cmp = {}
        for B in ("B2", "C0", "B0"):
            for t in TARGETS:
                w0 = per0[f"{B}_{t}_hi"] - per0[f"{B}_{t}_lo"]; w1 = per1.loc[test, f"{B}_{t}_hi"] - per1.loc[test, f"{B}_{t}_lo"]
                cmp[f"{B}_{t}_width_merged_minus_primary"] = boot(w1 - w0, rng)
                cmp[f"{B}_{t}_winkler_merged_minus_primary"] = boot(per1.loc[test, f"{B}_{t}_winkler"] - per0[f"{B}_{t}_winkler"], rng)
        single = [m for m in test if m not in set(multi)]
        res_all["d1_vs_primary"] = cmp
        res_all["B2_by_segments"] = dict(primary_multi=subset_cov(per0, multi), merged_multi=subset_cov(per1, multi),
                                         primary_single=subset_cov(per0, single), merged_single=subset_cov(per1, single))
    res_all["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(res_all, open(os.path.join(out, "d1_vs_primary.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in res_all.items() if k != "d1_vs_primary"}, indent=1, default=str)[:4000]); print("xong ->", out, res_all["runtime_min"], "phut")


if __name__ == "__main__":
    main()
