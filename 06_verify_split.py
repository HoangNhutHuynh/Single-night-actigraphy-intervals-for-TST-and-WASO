#!/usr/bin/env python3
# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
# Release header added for publication; code below this block is byte-identical to the hashed analysis file.
"""Kiem tra phan vung Lo trinh 2 chua bi thay doi. Thoat voi ma loi 1 neu hash khong khop.
Goi o dau moi script huan luyen va truoc lan danh gia Test duy nhat:
    python 06_verify_split.py
"""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {
    "splits/route2_split_v1.csv": "afb33f8c86bfc3c19c03457f47559c21244816305db74b7d9106bead92bdbfe0",
    "splits/route2_test_ids_v1.txt": "ec37f6b39d228ef2ccd893c4c61f2c7bfe400a1c95afc3b9c46c4691aaea183a",
}
bad = 0
for rel, h in EXPECTED.items():
    p = os.path.join(HERE, rel)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "MISSING"
    ok = got == h; bad += not ok
    print(("OK   " if ok else "FAIL ") + rel + ("" if ok else f"\n     expected {h}\n     got      {got}"))
sys.exit(1 if bad else 0)
