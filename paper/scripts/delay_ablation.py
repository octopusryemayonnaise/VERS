#!/usr/bin/env python3
"""Steering from the start of reasoning (delay 0) against later delays, on the dev200 screen.

Paired over the same questions, with a 95% question bootstrap (10,000 draws, seed 0).

    uv run python paper/scripts/delay_ablation.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCREEN = ROOT / "data/reasoning_policy_v1/stage1/rollouts.csv"
STRENGTHS = ("0.1", "0.25", "0.5", "1.0")
LATER = (256, 512, 1024)


def load() -> dict[str, dict[str, tuple[float, float]]]:
    csv.field_size_limit(10**9)
    runs: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for row in csv.DictReader(open(SCREEN)):
        runs[row["policy"]][row["question_id"]] = (
            float(row["correct"]),
            float(row["total_tokens"]),
        )
    return runs


def compare(runs, pairs: list[tuple[str, str]], label: str) -> None:
    questions = sorted(set.intersection(*[set(runs[a]) & set(runs[b]) for a, b in pairs]))
    diff = np.mean(
        [[100 * (runs[a][q][0] - runs[b][q][0]) for q in questions] for a, b in pairs], axis=0
    )
    draws = np.random.default_rng(0).integers(0, len(questions), (10_000, len(questions)))
    lo, hi = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
    length = [
        np.mean([runs[p][q][1] for q in questions for p in side])
        for side in zip(*pairs, strict=True)
    ]
    print(
        f"{label:34s} n={len(questions)}  accuracy {diff.mean():+.1f} pp [{lo:+.1f}, {hi:+.1f}]"
        f"  mean length {length[0]:.0f} vs {length[1]:.0f}"
    )


def main() -> None:
    runs = load()
    for d in LATER:
        compare(runs, [("N@a1.0d0", f"N@a1.0d{d}")], f"N, alpha 1: delay 0 vs {d}")
    for name in ("N", "D"):
        compare(
            runs,
            [(f"{name}@a{a}d0", f"{name}@a{a}d256") for a in STRENGTHS],
            f"{name}, all strengths: delay 0 vs 256",
        )
        compare(
            runs,
            [(f"{name}@a{a}d0", f"{name}@a{a}d{d}") for a in STRENGTHS for d in LATER],
            f"{name}, all strengths: delay 0 vs later",
        )


if __name__ == "__main__":
    main()
