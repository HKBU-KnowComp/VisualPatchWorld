#!/usr/bin/env python
"""PushT column of the main table with the stride-1 baselines: mean, SD, and paired tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_tests import ART, METHODS, SEEDS, baseline, compare, holm, ours  # noqa: E402

R = ART / "reports/fair_wm_ranking_gt90"
OURS = {
    "one-step": ("v1", "offline_one_step"),
    "multi-step": ("v1", "offline_multi_step"),
    "bank": ("bank_general", "offline_multi_step"),
}


def fmt(data):
    if not data:
        return "missing"
    rates = [100 * float(np.mean(data[s])) for s in sorted(data)]
    sd = np.std(rates, ddof=1) if len(rates) > 1 else float("nan")
    return f"{np.mean(rates):.1f} +- {sd:.1f} (n={len(rates)})"


def main() -> None:
    rng = np.random.default_rng(0)
    for llm in ("coder", "qwen35", "gptoss"):
        print(f"== {llm}")
        base = {}
        for m in METHODS:
            d = baseline(R / f"stride1_{llm}_baselines", m, "pusht")
            base[m] = d
            print(f"  {m:12s} {fmt(d)}")
        rows = dict(OURS)
        if llm == "qwen35":
            rows["refinement"] = None
        for row, key in rows.items():
            if key is None:
                continue
            data = ours(f"{key[0]}_pusht_{llm}_s0", key[1])
            tests = []
            for m in METHODS:
                other = base[m] or {s: [0.0] * len(data[s]) for s in SEEDS}
                tests.append(compare(data, other, rng))
            adj = holm([t["p"] for t in tests])
            sig = all(t["diff"] > 0 and a < 0.01 for t, a in zip(tests, adj))
            worst = max(adj)
            print(f"  VPW {row:10s} {fmt(data)} bold={sig} max_holm_p={worst:.2g} "
                  f"min_diff={min(t['diff'] for t in tests):.1f}")


if __name__ == "__main__":
    main()
