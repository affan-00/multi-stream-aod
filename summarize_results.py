#!/usr/bin/env python3
import glob, os, re, sys

ROW = re.compile(r"^\|\s*(Full pipeline|Continuous|Stage-1|[0-4] [+b]|full w/o|\*\*Overall)|^TOTAL ")
target = sys.argv[1] if len(sys.argv) > 1 else "results"
paths = [target] if os.path.isfile(target) else sorted(glob.glob(os.path.join(target, "*.txt")))
if not paths:
    sys.exit(f"no .txt files under {target}")
for p in paths:
    rows = [ln.rstrip() for ln in open(p, encoding="utf-8", errors="ignore") if ROW.match(ln)]
    print(f"\n=== {os.path.basename(p)} ===")
    print("\n".join(rows) if rows else "  (no summary rows found)")
