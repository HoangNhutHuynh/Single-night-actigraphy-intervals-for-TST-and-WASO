#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - phan tich mo ta theo phan bien Q1 (POSTHOC_LOG muc 18). Khong fit mo hinh; chi doc output da co.

  A1 Khoang gioi han mien gia tri: [max(0,L), U] (chinh); D2: [max(0,L), min(U,W)], W = do dai cua so. Coverage, width, Winkler.
     D2: so du doan diem co TST + WASO > W.
  A2 Coverage dong thoi cua hai khoang bien (TST va WASO cung trung) va coverage vung chung (joint region) tu metrics.json.
  A3 Miss tung duoi (PSG < L, PSG > U) cho 6 phuong phap.
  A4 Phan bo do rong: min, P10, P25, median, P75, P90, max, mean; so khoang dat <= 90 / <= 60 phut.
  A5 Phan loai co bo phieu trang: quy tac khoang (so ca quyet dinh, do chinh xac, Wilson CI) va duong risk-coverage
     cua xac suat logistic truc tiep (giu cac dem tu tin nhat).
  A6 MAE, RMSE cho 6 phuong phap; B2 - B0 ghep cap (width, Winkler, |sai so|) bootstrap theo nguoi.
  A7 D1 vs chinh: McNemar chinh xac cho coverage B2 (covered -> missed, missed -> covered).
  A8 Coverage B2 theo bien co san khi suy luan: do dai cua so, ti le epoch bat dong, gia tri du doan (tam phan vi).
  A9 Nhat quan dich D2: TST/WASO toan dem tinh tu cung XML theo cung quy uoc epoch, so voi trong cua so va voi bien tom tat.
  A10 So ca dung cua so du phong 8 h trong 1761 nguoi.
Chay: python 18_review_descriptives.py --mesa E:\\Hoang\\mesa      Ket qua: results/route2_review/
"""
import argparse, json, os, importlib.util
import numpy as np, pandas as pd
from scipy.stats import binomtest
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
M6 = ["B0", "B1", "B2", "B3", "B4", "C0"]; T = ["TST", "WASO"]; CRIT = {"TST": 90, "WASO": 60}
N_BOOT = 2000


def _imp(name, fn):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def wink(y, lo, hi, a=0.10):
    return (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)


def boot(d, rng):
    d = np.asarray(d, float); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return dict(mean=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")); a = ap.parse_args()
    out = os.path.join(HERE, "results", "route2_review"); os.makedirs(out, exist_ok=True); rng = np.random.default_rng(18); R = {}
    P0 = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0)
    P1 = pd.read_csv(os.path.join(HERE, "results", "route2_posthoc_window", "D1_merged", "per_night.csv"), index_col=0).loc[P0.index]
    P2 = pd.read_csv(os.path.join(HERE, "results", "route2_posthoc_window", "D2_within", "per_night.csv"), index_col=0).loc[P0.index]
    M0 = json.load(open(os.path.join(HERE, "results", "route2_test_beta0.1", "metrics.json")))
    ids = P0.index.tolist(); n = len(ids)
    W, IMM = {}, {}
    for m in ids:
        z = np.load(os.path.join(HERE, "cache_mesa", f"{m}.npz"), allow_pickle=True)
        act = np.nan_to_num(z["activity"], nan=0.0); W[m] = len(act) * 0.5; IMM[m] = float((act <= 2).mean())
    W = pd.Series(W); IMM = pd.Series(IMM)

    # A1
    A1 = {}
    for name, P, upper in (("primary", P0, None), ("D2", P2, W)):
        for B in M6:
            for t in T:
                y, lo, hi = P[t], P[f"{B}_{t}_lo"], P[f"{B}_{t}_hi"]
                lo2 = lo.clip(lower=0); hi2 = hi if upper is None else np.minimum(hi, upper.loc[P.index])
                c0 = ((y >= lo) & (y <= hi)); c2 = ((y >= lo2) & (y <= hi2))
                A1[f"{name}|{B}|{t}"] = dict(n_lower_negative=int((lo < 0).sum()), n_upper_above_W=None if upper is None else int((hi > upper.loc[P.index]).sum()),
                                             coverage=float(c0.mean()), coverage_constrained=float(c2.mean()),
                                             width_median=float((hi - lo).median()), width_median_constrained=float((hi2 - lo2).median()),
                                             width_mean=float((hi - lo).mean()), width_mean_constrained=float((hi2 - lo2).mean()),
                                             winkler=float(wink(y, lo, hi).mean()), winkler_constrained=float(wink(y, lo2, hi2).mean()))
        if name == "D2":
            A1["D2_point_sum_exceeds_W"] = {B: int(((P[f"{B}_TST_pt"] + P[f"{B}_WASO_pt"]) > W.loc[P.index]).sum()) for B in M6}
            A1["D2_target_sum_exceeds_W"] = int(((P.TST + P.WASO) > W.loc[P.index] + 1e-9).sum())
    R["A1_support_constrained"] = A1

    # A2, A3, A4
    A2, A3, A4 = {}, {}, {}
    for B in M6:
        cov = {t: (P0[t] >= P0[f"{B}_{t}_lo"]) & (P0[t] <= P0[f"{B}_{t}_hi"]) for t in T}
        k = int((cov["TST"] & cov["WASO"]).sum())
        A2[B] = dict(simultaneous_k=k, n=n, simultaneous=k / n, ci=wilson(k, n), joint_region_coverage=M0["methods"][B].get("joint_coverage"))
        for t in T:
            y, lo, hi = P0[t], P0[f"{B}_{t}_lo"], P0[f"{B}_{t}_hi"]; w = hi - lo
            A3[f"{B}|{t}"] = dict(below_lower=int((y < lo).sum()), above_upper=int((y > hi).sum()),
                                 below_rate=float((y < lo).mean()), above_rate=float((y > hi).mean()))
            q = np.percentile(w, [0, 10, 25, 50, 75, 90, 100])
            A4[f"{B}|{t}"] = dict(zip(["min", "p10", "p25", "median", "p75", "p90", "max"], map(float, q)), mean=float(w.mean()),
                                  n_within_criterion=int((w <= CRIT[t]).sum()))
    R["A2_simultaneous"] = A2; R["A3_tails"] = A3; R["A4_width_distribution"] = A4

    # A5
    A5 = {"interval_rule": {}, "risk_coverage_direct_logistic": {}}
    th = {"TST": ("p_TST_lt_360", lambda y: y < 360, lambda lo, hi: (hi < 360, lo >= 360)),
          "WASO": ("p_WASO_gt_60", lambda y: y > 60, lambda lo, hi: (lo > 60, hi <= 60))}
    for t, (col, fn, rule) in th.items():
        yb = fn(P0[t]).to_numpy()
        for B in M6:
            pos, neg = rule(P0[f"{B}_{t}_lo"].to_numpy(), P0[f"{B}_{t}_hi"].to_numpy())
            dec = pos | neg; corr = (pos & yb) | (neg & ~yb); kd = int(dec.sum()); kc = int(corr.sum())
            A5["interval_rule"][f"{B}|{t}"] = dict(decided=kd, decided_rate=kd / n, correct=kc, accuracy=(kc / kd if kd else None), accuracy_ci=wilson(kc, kd))
        p = P0[f"B2_{col}"].to_numpy(); conf = np.abs(p - 0.5); order = np.argsort(-conf); pred = p >= 0.5
        rc = []
        for frac in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            kk = int(round(frac * n)); sel = order[:kk]; acc = float((pred[sel] == yb[sel]).mean())
            rc.append(dict(coverage=frac, n=kk, accuracy=acc, ci=wilson(int((pred[sel] == yb[sel]).sum()), kk)))
        A5["risk_coverage_direct_logistic"][t] = rc
    R["A5_selective"] = A5

    # A6
    A6 = {"point_error": {}, "B2_minus_B0": {}}
    for B in M6:
        for t in T:
            e = P0[f"{B}_{t}_pt"] - P0[t]; A6["point_error"][f"{B}|{t}"] = dict(mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))
    for t in T:
        w2 = P0[f"B2_{t}_hi"] - P0[f"B2_{t}_lo"]; w0 = P0[f"B0_{t}_hi"] - P0[f"B0_{t}_lo"]
        A6["B2_minus_B0"][t] = dict(width=boot(w2 - w0, rng), winkler=boot(P0[f"B2_{t}_winkler"] - P0[f"B0_{t}_winkler"], rng),
                                    abs_error=boot((P0[f"B2_{t}_pt"] - P0[t]).abs() - (P0[f"B0_{t}_pt"] - P0[t]).abs(), rng))
    R["A6_point_and_B2_vs_B0"] = A6

    # A7
    A7 = {}
    for t in T:
        c0 = ((P0[t] >= P0[f"B2_{t}_lo"]) & (P0[t] <= P0[f"B2_{t}_hi"])); c1 = ((P1[t] >= P1[f"B2_{t}_lo"]) & (P1[t] <= P1[f"B2_{t}_hi"]))
        b = int((c0 & ~c1).sum()); c = int((~c0 & c1).sum())
        A7[t] = dict(covered_to_missed=b, missed_to_covered=c, mcnemar_exact_p=float(binomtest(b, b + c, 0.5).pvalue) if b + c else None)
    R["A7_D1_mcnemar"] = A7

    # A8
    A8 = {}
    for var, s in (("window_min", W), ("immobile_fraction", IMM), ("pred_TST", P0["B2_TST_pt"]), ("pred_WASO", P0["B2_WASO_pt"])):
        g = pd.qcut(s.loc[ids], 3, labels=["low", "mid", "high"])
        for lev in ["low", "mid", "high"]:
            idx = g[g == lev].index
            for t in T:
                cv = ((P0.loc[idx, t] >= P0.loc[idx, f"B2_{t}_lo"]) & (P0.loc[idx, t] <= P0.loc[idx, f"B2_{t}_hi"]))
                A8[f"{var}|{lev}|{t}"] = dict(n=int(len(idx)), range=[float(s.loc[idx].min()), float(s.loc[idx].max())], coverage=float(cv.mean()),
                                             ci=wilson(int(cv.sum()), len(idx)), width_median=float((P0.loc[idx, f"B2_{t}_hi"] - P0.loc[idx, f"B2_{t}_lo"]).median()))
    R["A8_conditional_coverage"] = A8

    # A9
    prep = _imp("prep", "07_prep_mesa.py"); r2 = _imp("r2", "08_route2_models.py")
    rows = []
    for m in tqdm(ids, desc="XML toan dem"):
        st = prep.hypnogram(os.path.join(a.mesa, "polysomnography", "annotations-events-nsrr", f"mesa-sleep-{m:04d}-nsrr.xml"))
        ep = []
        for s0, d, c in st:
            k = int(round(d / 30.0)); ep += [1 if c in prep.SLEEP_CODES else (0 if c == "0" else -1)] * k
        ep = np.array(ep); sl = ep == 1
        tw, ww = r2.stats_point(sl)
        z = np.load(os.path.join(HERE, "cache_mesa", f"{m}.npz"), allow_pickle=True); ti, wi = r2.stats_point(z["label"] == 1)
        rows.append(dict(mesaid=m, tst_whole_xml=tw, waso_whole_xml=ww, tst_within=ti, waso_within=wi, tst_summary=P0.loc[m, "TST"], waso_summary=P0.loc[m, "WASO"]))
    X = pd.DataFrame(rows).set_index("mesaid")
    R["A9_D2_target_consistency"] = dict(
        within_gt_whole_xml_TST=int((X.tst_within > X.tst_whole_xml).sum()), within_gt_whole_xml_TST_by_more_than_1min=int((X.tst_within - X.tst_whole_xml > 1).sum()),
        max_within_minus_whole_xml_TST=float((X.tst_within - X.tst_whole_xml).max()),
        within_gt_whole_xml_WASO=int((X.waso_within > X.waso_whole_xml).sum()), within_gt_whole_xml_WASO_by_more_than_5min=int((X.waso_within - X.waso_whole_xml > 5).sum()),
        within_gt_summary_TST=int((X.tst_within > X.tst_summary).sum()), within_gt_summary_WASO=int((X.waso_within > X.waso_summary).sum()),
        whole_xml_minus_summary_TST=dict(mean=float((X.tst_whole_xml - X.tst_summary).mean()), max_abs=float((X.tst_whole_xml - X.tst_summary).abs().max()),
                                         n_abs_gt_1=int(((X.tst_whole_xml - X.tst_summary).abs() > 1).sum())),
        whole_xml_minus_summary_WASO=dict(mean=float((X.waso_whole_xml - X.waso_summary).mean()), max_abs=float((X.waso_whole_xml - X.waso_summary).abs().max()),
                                          n_abs_gt_5=int(((X.waso_whole_xml - X.waso_summary).abs() > 5).sum())))

    # A10
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv")); sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
    R["A10_fallback_8h_in_analyzed"] = int(au[au.mesaid.isin(sp.mesaid)].psg_window_fallback_8h.sum())

    json.dump(R, open(os.path.join(out, "review_descriptives.json"), "w"), indent=1)
    print(json.dumps({k: R[k] for k in ("A2_simultaneous", "A7_D1_mcnemar", "A9_D2_target_consistency", "A10_fallback_8h_in_analyzed")}, indent=0)[:3000])
    print("xong ->", out)


if __name__ == "__main__":
    main()
