"""One line per run: last eval of every checkpoints/*.log.jsonl (puzzles with the policy and, for AV runs, the Q head)."""

import glob
import json
import os
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/*.log.jsonl"
at = int(sys.argv[2]) if len(sys.argv) > 2 else None  # compare runs at the same number of positions seen
rows = []
for p in sorted(glob.glob(pat)):
    recs = [json.loads(line) for line in open(p) if line.strip()]
    if not recs:
        continue
    if at is not None:
        recs = [r for r in recs if r["seen"] <= at]
        if not recs:
            continue
    last = recs[-1]
    pz = [r for r in recs if "puzzles" in r]
    r = pz[-1] if pz else last
    name = os.path.basename(p).replace(".log.jsonl", "")
    rows.append((name, last["params"], last["seen"], r.get("puzzles"), r.get("puzzles_q"), last["val_pol"], last["val_acc"]))
print(f"{'run':28s} {'params':>9s} {'seen':>11s}  puzzles  puzzles_q  val_pol  val_acc")
for n, pa, seen, pz, pq, vp, va in sorted(rows):
    f = lambda x: f"{x:.3f}" if x is not None else "  -  "  # noqa: E731
    print(f"{n:28s} {pa:>9,} {seen:>11,}  {f(pz):>7s}  {f(pq):>9s}  {vp:.3f}    {va:.3f}")
