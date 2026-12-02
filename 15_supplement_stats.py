#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - thong ke mo ta cho Supplement (hau kiem, POSTHOC_LOG muc 15). Khong fit mo hinh moi.

Chi doc ket qua Test da co (results/route2_test_beta0.1/per_night.csv) va du lieu goc:
  S1 Bland-Altman: bias, LoA 95% (+-1,96 SD) voi CI bootstrap theo nguoi; hoi quy hieu ~ trung binh (bias ti le).
  S2 ECE (15 bin dong so luong, giong calib_metrics cua 08) + Brier, kem CI bootstrap; B1/B2/B3/B4/C0, hai nguong.
  S3 Mot hinh reliability (10 bin dong so luong) cho hai nguong.
  S4 So sanh nhom duoc chon (phan vung 1761) voi nhom bi loai (mesa_audit con lai): tuoi, gioi, chung toc, BMI,
     AHI, TST, WASO tu bo harmonized; SMD.
Chay:  python 15_supplement_stats.py --mesa E:\\Hoang\\mesa
Ket qua: results/route2_supplement/ (khong chua du lieu cap nguoi).
"""
import argparse, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TH = {"TST": ("p_TST_lt_360", lambda y: y < 360), "WASO": ("p_WASO_gt_60", lambda y: y > 60)}
N_BOOT = 2000


def ece(p, y, nb=15):
    p = np.clip(p, 1e-4, 1 - 1e-4); b = np.array_split(np.argsort(p), nb)
    return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in b) / len(p))


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bland_altman(pt, y, rng):
    d = pt - y; m = (pt + y) / 2; n = len(d)

    def f(i):
        di, mi = d[i], m[i]; b, s = di.mean(), di.std(ddof=1); sl, ic = np.polyfit(mi, di, 1)
        return b, b - 1.96 * s, b + 1.96 * s, sl
    est = f(np.arange(n)); B = np.array([f(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    k = ["bias", "loa_lower", "loa_upper", "prop_bias_slope"]
    return {k[j]: dict(est=float(est[j]), ci=ci(B[:, j])) for j in range(4)}


def smd(a, b, binary=False):
    a, b = a.dropna(), b.dropna()
    if binary:
        p1, p2 = a.mean(), b.mean(); s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    else:
        p1, p2 = a.mean(), b.mean(); s = np.sqrt((a.var() + b.var()) / 2)
    return float((p1 - p2) / s) if s > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa")); a = ap.parse_args()
    out = os.path.join(HERE, "results", "route2_supplement"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(15)
    per = pd.read_csv(os.path.join(HERE, "results", "route2_test_beta0.1", "per_night.csv"), index_col=0)
    n = len(per); R = {"n_test": n}

    # S1 Bland-Altman
    ba = {}
    for B in ("B0", "B2", "B3", "C0"):
        for t in ("TST", "WASO"):
            ba[f"{B}_{t}"] = bland_altman(per[f"{B}_{t}_pt"].to_numpy(float), per[t].to_numpy(float), rng)
    R["bland_altman"] = ba

    # S2 ECE/Brier + CI (bootstrap theo nguoi, cung chi so cho moi phuong phap)
    idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]; cal = {}; rel = {}
    for t, (col, fn) in TH.items():
        y = fn(per[t].to_numpy(float)).astype(float)
        for B in ("B1", "B2", "B3", "B4", "C0"):
            p = per[f"{B}_{col}"].to_numpy(float)
            e = np.array([ece(p[i], y[i]) for i in idx]); br = np.array([((p[i] - y[i]) ** 2).mean() for i in idx])
            cal[f"{B}_{t}"] = dict(ece=dict(est=ece(p, y), ci=ci(e)), brier=dict(est=float(((p - y) ** 2).mean()), ci=ci(br)))
            bins = np.array_split(np.argsort(p), 10)
            rel[f"{B}_{t}"] = [(float(p[b].mean()), float(y[b].mean()), len(b)) for b in bins]
        cal[f"prevalence_only_{t}"] = dict(brier=float(((y.mean() - y) ** 2).mean()), prevalence=float(y.mean()))
    R["calibration"] = cal; R["reliability_bins"] = rel

    # S3 hinh reliability (mot hinh, 2 panel)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.6})
    fig, ax = plt.subplots(1, 2, figsize=(180 / 25.4, 85 / 25.4), constrained_layout=True)
    sty = {"B1": ("#0072B2", "o"), "B2": ("#D55E00", "s"), "B3": ("#009E73", "^"), "B4": ("#CC79A7", "D"), "C0": ("#555555", "v")}
    lab = {"TST": "P(TST < 360 min)", "WASO": "P(WASO > 60 min)"}
    for k, t in enumerate(TH):
        ax[k].plot([0, 1], [0, 1], color="0.7", lw=0.8, ls="--", zorder=0)
        for B, (c, mk) in sty.items():
            xs, ys, _ = zip(*rel[f"{B}_{t}"])
            ax[k].plot(xs, ys, color=c, marker=mk, ms=3, lw=0.9, label=f"{B} (ECE {cal[f'{B}_{t}']['ece']['est']:.3f})")
        ax[k].set(xlim=(0, 1), ylim=(0, 1), xlabel=f"Predicted {lab[t]}", ylabel="Observed proportion", aspect="equal")
        ax[k].set_title(("a  " if k == 0 else "b  ") + lab[t], loc="left", fontsize=8, fontweight="bold")
        ax[k].legend(frameon=False, loc="upper left", fontsize=6, handlelength=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"FigS_reliability.{ext}"), dpi=600)
    plt.close(fig)

    # S4 chon vs loai
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv"))
    H = pd.read_csv(os.path.join(a.mesa, "datasets", "mesa-sleep-harmonized-dataset-0.8.0.csv"), low_memory=False)
    H.columns = [c.lower() for c in H.columns]; H = H.rename(columns={"nsrrid": "mesaid"})
    X = au[["mesaid", "has_overlap", "psg_night_ok"]].merge(H, on="mesaid", how="left")
    X["selected"] = X.mesaid.isin(sp.mesaid)
    X["reason"] = np.where(X.selected, "selected", np.where(~X.has_overlap, "no_psg_overlap",
                           np.where(~X.psg_night_ok.astype(bool), "offwrist_or_psg_night_not_ok", "other")))
    X["male"] = (X.nsrr_sex.astype(str).str.lower() == "male").astype(float).where(X.nsrr_sex.notna())
    for r in X.nsrr_race.dropna().unique():
        X[f"race_{r}"] = (X.nsrr_race == r).astype(float).where(X.nsrr_race.notna())
    S, E = X[X.selected], X[~X.selected]
    rows = []
    for v, nm in [("nsrr_age", "age_y"), ("nsrr_bmi", "bmi"), ("nsrr_ahi_hp3u", "ahi_3pct"), ("nsrr_tst_f1", "tst_min"), ("nsrr_waso_f1", "waso_min")]:
        rows.append(dict(variable=nm, sel_n=int(S[v].notna().sum()), sel_mean=S[v].mean(), sel_sd=S[v].std(), sel_median=S[v].median(),
                         exc_n=int(E[v].notna().sum()), exc_mean=E[v].mean(), exc_sd=E[v].std(), exc_median=E[v].median(), smd=smd(S[v], E[v])))
    for v in ["male"] + sorted(c for c in X if c.startswith("race_")):
        rows.append(dict(variable=v, sel_n=int(S[v].notna().sum()), sel_mean=S[v].mean(), exc_n=int(E[v].notna().sum()), exc_mean=E[v].mean(),
                         smd=smd(S[v], E[v], True)))
    T = pd.DataFrame(rows).round(3); T.to_csv(os.path.join(out, "TableS_selected_vs_excluded.csv"), index=False)
    R["selected_vs_excluded"] = dict(n_selected=int(len(S)), n_excluded=int(len(E)), reasons=X.reason.value_counts().to_dict(),
                                     n_excluded_without_harmonized_row=int(E.nsrr_age.isna().sum()))
    assert len(S) == len(sp), "phan vung khong khop mesa_audit"
    json.dump(R, open(os.path.join(out, "supplement_stats.json"), "w"), indent=1)
    flat = [dict(item=k, **{f"{m}_{q}": (v[m]["est"] if q == "est" else v[m]["ci"][0 if q == "lo" else 1]) for m in v for q in ("est", "lo", "hi")})
            for k, v in ba.items()]
    pd.DataFrame(flat).round(1).to_csv(os.path.join(out, "TableS_bland_altman.csv"), index=False)
    pd.DataFrame([dict(item=k, ece=v["ece"]["est"], ece_lo=v["ece"]["ci"][0], ece_hi=v["ece"]["ci"][1], brier=v["brier"]["est"],
                       brier_lo=v["brier"]["ci"][0], brier_hi=v["brier"]["ci"][1]) for k, v in cal.items() if "ece" in v]).round(3)\
        .to_csv(os.path.join(out, "TableS_ece_brier.csv"), index=False)
    print(T.to_string(index=False)); print(json.dumps(R["selected_vs_excluded"], indent=1)); print("xong ->", out)


if __name__ == "__main__":
    main()
