#!/usr/bin/env python3
"""Aggregate MOS ratings: per system and question, mean and 95% CI over raters. See PROTOCOL.md.

    python mos/aggregate.py mos-test/key.csv ratings/*.csv [--keep-flagged] [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

REF = "__hidden_reference__"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key", type=Path)
    ap.add_argument("ratings", nargs="+", type=Path)
    ap.add_argument("--keep-flagged", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    key = {r["stimulus"]: r for r in csv.DictReader(open(args.key))}
    rows = [r for p in args.ratings for r in csv.DictReader(open(p))]
    questions = sorted({r["question"] for r in rows})

    # rater screening
    flags: dict[str, list[str]] = defaultdict(list)
    first = {}
    for r in rows:
        k = (r["rater"], r["stimulus"], r["question"])
        if r["repeat"] == "1":
            continue
        first[k] = int(r["score"])
    for r in rows:
        if r["repeat"] == "1":
            k = (r["rater"], r["stimulus"], r["question"])
            if k in first and abs(first[k] - int(r["score"])) > 2:
                flags[r["rater"]].append(f"inconsistent repeat on {r['question']}")
        elif key[r["stimulus"]]["system"] == REF and r["question"] in ("similarity", "sync") and int(r["score"]) < 4:
            flags[r["rater"]].append(f"hidden reference scored {r['score']} on {r['question']}")
    excluded = set() if args.keep_flagged else set(flags)

    # per rater, per system, per question: mean over that rater's clips (repeats left out)
    per: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["repeat"] == "1" or r["rater"] in excluded:
            continue
        per[(key[r["stimulus"]]["system"], r["question"])][r["rater"]].append(int(r["score"]))

    systems = sorted({s for s, _ in per}, key=lambda s: (s == REF, s))
    table = {}
    for s in systems:
        for q in questions:
            means = np.array([np.mean(v) for v in per[(s, q)].values()])
            if len(means) == 0:
                continue
            ci = float(stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else float("nan")
            table[(s, q)] = {"mos": float(means.mean()), "ci95": ci, "raters": int(len(means))}

    raters = sorted({r["rater"] for r in rows})
    print(f"{len(raters)} raters, {len(raters) - len(excluded)} used" + (f" ({len(excluded)} flagged and left out)" if excluded else ""))
    print()
    print("| system | " + " | ".join(questions) + " |")
    print("|---|" + "---|" * len(questions))
    for s in systems:
        cells = []
        for q in questions:
            t = table.get((s, q))
            cells.append("–" if not t else f"{t['mos']:.2f} ± {t['ci95']:.2f}")
        print(f"| {'original (hidden reference)' if s == REF else s} | " + " | ".join(cells) + " |")
    if flags:
        print("\nFlagged raters:")
        for r, why in sorted(flags.items()):
            print(f"- {r}: {'; '.join(sorted(set(why)))}")
    if args.json:
        args.json.write_text(json.dumps({
            "table": [{"system": s, "question": q, **v} for (s, q), v in table.items()],
            "flagged": flags, "excluded": sorted(excluded),
        }, indent=2))


if __name__ == "__main__":
    main()
