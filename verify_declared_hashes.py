# Author: Hoang Nhut Huynh, Graduate Institute of Biomedical Engineering, National Chung Hsing University, Taiwan
# Project: single-night wrist-actigraphy prediction intervals for PSG total sleep time and WASO (MESA Sleep)
"""Check that the released scripts match the SHA-256 hashes declared before each analysis was run.

The released files carry a three-line author header. This script removes that header, hashes the
remaining bytes and compares the result with the hashes recorded in FREEZE.md and POSTHOC_LOG.md.
Usage: python verify_declared_hashes.py
"""
import glob, hashlib, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "# Release header added for publication;"


def original_bytes(path):
    lines = open(path, "rb").read().decode("utf-8").splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith(TAG))
    return "".join(lines[:i - 2] + lines[i + 1:]).encode("utf-8")


declared = {}
for log in ("FREEZE.md", "POSTHOC_LOG.md"):
    for h, name in re.findall(r"\b([0-9a-f]{64})\s+(\S+\.py)\b", open(os.path.join(HERE, log), encoding="utf-8").read()):
        declared[name] = h

ok = True
for f in sorted(glob.glob(os.path.join(HERE, "[0-9][0-9]_*.py"))):
    name = os.path.basename(f); h = hashlib.sha256(original_bytes(f)).hexdigest()
    if name in declared:
        match = h == declared[name]; ok &= match
        print(f"{name:32s} {'OK' if match else 'MISMATCH'}")
    else:
        print(f"{name:32s} (no declared hash)")
print("all declared hashes match" if ok else "at least one declared hash does not match")
