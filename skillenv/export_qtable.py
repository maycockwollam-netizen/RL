#!/usr/bin/env python3
"""Export the trained Q-table (qtable.pt) to a compact text format Java can read.

Format: one line per nonzero state:
    <state_index> <v0> <v1> <v2> <v3> <v4> <v5>
Positive integer-valued Q, rounded to 2 decimals.
"""
import torch
import sys

SRC = '/workspace/skillenv_cpu/out/qtable.pt'
DST = '/workspace/project/RLSteve/src/main/resources/qweights.txt'

q = torch.load(SRC)  # (2520, 6)
with open(DST, 'w') as f:
    f.write("# rlsteve gather/craft Q-table (2520 states x 6 actions)\n")
    for i in range(q.shape[0]):
        row = q[i]
        if not row.any():
            continue
        vals = " ".join(f"{v:.2f}" for v in row.tolist())
        f.write(f"{i} {vals}\n")
print("wrote", DST)
import os
print("size:", os.path.getsize(DST), "bytes | nonzero rows:", sum(1 for l in open(DST) if l and not l.startswith('#')))