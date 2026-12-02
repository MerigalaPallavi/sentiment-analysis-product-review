#!/usr/bin/env python3
# MAP: validate each CSV row, normalise whitespace, emit  key<TAB>fields  (key = hash of product+customer+text)
import sys, csv, hashlib
def c(s): return " ".join((s or "").replace("\t", " ").split())
for row in csv.reader(sys.stdin):
    if len(row) < 6 or row[0] == "Product_ID": continue
    pid, pn, cid, txt, rt, dt = [c(x) for x in row[:6]]
    if not txt: continue
    k = hashlib.md5(f"{pid}|{cid}|{txt}".encode()).hexdigest()
    print("\t".join([k, pid, pn, cid, txt, rt, dt]))
