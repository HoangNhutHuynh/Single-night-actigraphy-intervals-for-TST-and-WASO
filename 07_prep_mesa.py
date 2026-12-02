#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Lo trinh 2 - buoc 1: dung cache tung dem cho 1.761 nguoi trong phan vung da khoa.

Moi nguoi -> cache_mesa/<mesaid>.npz gom, tren doan REST/REST-S cua Actiware giao lon nhat voi dem PSG:
  activity (n,), light (n,4), wake_vendor (n,), label (n,: -1 khong co nhan, 0 thuc, 1 ngu)
va cac so mo ta (do dai REST, ty le ngu PSG nam ngoai REST, ...). Nhan PSG chi dung de huan luyen/danh gia.
Cung ghi cache_mesa/index.csv. Chay lai se bo qua nguoi da co cache.
"""
import argparse, os, re, sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
import numpy as np, pandas as pd
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
LIGHT = ["whitelight", "redlight", "greenlight", "bluelight"]
SLEEP_CODES = {"1", "2", "3", "4", "5"}
G = {}


def secs(hms):
    h, m, s = (int(x) for x in str(hms).split(":")); return h * 3600 + m * 60 + s


def hypnogram(xml_path):
    """Tra ve (start_s, dur_s, code) cua cac su kien giai doan ngu."""
    out = []
    for ev in ET.parse(xml_path).getroot().iter("ScoredEvent"):
        typ = (ev.findtext("EventType") or "")
        if not typ.startswith("Stages"):
            continue
        code = (ev.findtext("EventConcept") or "").split("|")[-1].strip()
        out.append((float(ev.findtext("Start")), float(ev.findtext("Duration")), code))
    return out


def process(mid):
    out = os.path.join(G["cache"], f"{mid}.npz")
    if os.path.exists(out):
        return dict(np.load(out, allow_pickle=True)["info"].item())
    M = G["mesa"]; ov = G["ov"].loc[mid]; tib = G["tib"].get(mid, np.nan)
    x = pd.read_csv(os.path.join(M, "actigraphy", f"mesa-sleep-{mid:04d}.csv"),
                    usecols=["line", "offwrist", "activity", "interval", "wake"] + LIGHT, low_memory=False)
    s0 = int(ov.line); delta = secs(ov.linetime) - secs(ov.starttime_psg)
    if delta < -43200: delta += 86400
    if delta > 43200: delta -= 86400
    n_psg = int(np.ceil((tib if np.isfinite(tib) else 480.0) * 2))
    psg = ((x.line >= s0) & (x.line < s0 + n_psg)).to_numpy()
    rest = x.interval.astype(str).str.upper().str.startswith("REST").to_numpy()
    lab = np.cumsum(np.r_[1, np.diff(rest.astype(int)) != 0])
    seg = pd.Series(lab[rest & psg])
    if seg.empty:
        return dict(mesaid=mid, status="no_rest")
    w = lab == seg.value_counts().idxmax()
    xw = x[w]
    # nhan PSG tai diem giua moi epoch actigraphy
    t_mid = (xw.line.to_numpy() - s0) * 30.0 + delta + 15.0
    label = np.full(len(xw), -1, np.int8)
    st = hypnogram(os.path.join(M, "polysomnography", "annotations-events-nsrr", f"mesa-sleep-{mid:04d}-nsrr.xml"))
    for a, d, c in st:
        m = (t_mid >= a) & (t_mid < a + d)
        label[m] = 1 if c in SLEEP_CODES else (0 if c == "0" else -1)
    # TST cua toan bo hypnogram PSG va phan nam trong REST
    tst_xml = sum(d for a, d, c in st if c in SLEEP_CODES) / 60.0
    act = pd.to_numeric(xw.activity, errors="coerce").to_numpy(np.float32)
    off = pd.to_numeric(xw.offwrist, errors="coerce").fillna(1).to_numpy() > 0
    act[off] = np.nan
    light = xw[LIGHT].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    wake_v = pd.to_numeric(xw.wake, errors="coerce").to_numpy(np.float32)
    info = dict(mesaid=mid, status="ok", n_epochs=int(len(xw)), rest_min=len(xw) / 2.0,
                rest_start_vs_psg_min=float((xw.line.min() - s0) / 2.0), n_labelled=int((label >= 0).sum()),
                tst_xml_min=tst_xml, tst_in_rest_min=float((label == 1).sum() / 2.0),
                frac_psg_sleep_outside_rest=float(1 - (label == 1).sum() / 2.0 / tst_xml) if tst_xml > 0 else np.nan,
                act_missing=float(np.isnan(act).mean()), delta_s=float(delta))
    np.savez_compressed(out, activity=act, light=light, wake_vendor=wake_v, label=label, info=np.array(info, dtype=object))
    return info


def init(g):
    G.update(g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", default=os.environ.get("MESA_ROOT", r"E:\Hoang\mesa"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    sp = pd.read_csv(os.path.join(HERE, "splits", "route2_split_v1.csv"))
    ov = pd.read_csv(os.path.join(a.mesa, "overlap", "mesa-actigraphy-psg-overlap.csv")).set_index("mesaid")
    au = pd.read_csv(os.path.join(HERE, "results", "mesa_audit.csv"))
    g = dict(mesa=a.mesa, cache=os.path.join(HERE, "cache_mesa"), ov=ov, tib=dict(zip(au.mesaid, au.TIB)))
    os.makedirs(g["cache"], exist_ok=True)
    with Pool(a.workers, initializer=init, initargs=(g,)) as pool:
        rows = list(tqdm(pool.imap_unordered(process, sp.mesaid.tolist(), chunksize=4), total=len(sp), file=sys.stdout))
    I = pd.DataFrame(rows).sort_values("mesaid")
    I.to_csv(os.path.join(g["cache"], "index.csv"), index=False)
    ok = I[I.status == "ok"]
    print(I.status.value_counts().to_dict())
    print(ok[["rest_min", "rest_start_vs_psg_min", "n_labelled", "tst_xml_min", "tst_in_rest_min", "frac_psg_sleep_outside_rest", "act_missing", "delta_s"]].describe().round(2).to_string())
