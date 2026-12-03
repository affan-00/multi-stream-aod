#!/usr/bin/env python3
import sys
from pathlib import Path

def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for p in sorted(root.glob("*.txt")):
        print(f"\n=== {p.name} ===")
        found = 0
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if (
                s.startswith("| ")
                or s.startswith("TOTAL ")
                or (s.startswith("[") and "| Full pipeline" in s)
                or "rho=" in s
                or "OVERALL " in s
                or "Test mAP" in s
                or "Test Precision" in s
                or "Test Recall" in s
                or ("|" in s and ("YES" in s or "NO" in s) and "MB" in s)
            ):
                print(s)
                found += 1
        if not found:
            print("  (no summary rows found)")

if __name__ == "__main__":
    main()
