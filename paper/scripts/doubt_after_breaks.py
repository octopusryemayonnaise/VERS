#!/usr/bin/env python3
"""Share of paragraph breaks followed by a doubt paragraph, on base 1.7B rollouts.

uv run python paper/scripts/doubt_after_breaks.py
"""

from __future__ import annotations

import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from reasoning_attention.loops import DOUBT_MARKERS  # noqa: E402

RUNS = {
    "MATH-500": "data/eval_math500/stage2_shard*/rollouts.jsonl",
    "gsm997": "data/eval_gsm8k_fresh/stage2_shard*/rollouts.jsonl",
}
DOUBT = re.compile(r"\b(?:" + "|".join(map(re.escape, DOUBT_MARKERS)) + r")\b", re.I)
CONCLUSION = re.compile(r"\b(?:so|therefore|thus|hence)\b", re.I)
GROUPS = ("all", "conclusion", "no conclusion", "plain+conclusion", "plain+no conclusion")


def is_doubt(paragraph: str) -> bool:
    return bool(DOUBT.search(re.split(r"(?<=[.!?])\s", paragraph.strip(), maxsplit=1)[0]))


def share_with_ci(counts: np.ndarray, draws: int = 5000) -> tuple[float, float, float]:
    """counts: one row per question, columns (doubt, breaks)."""
    idx = np.random.default_rng(0).integers(0, len(counts), (draws, len(counts)))
    sums = counts[idx].sum(axis=1)
    doubt, breaks = counts.sum(axis=0)
    return (doubt / breaks, *np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]))


def main() -> None:
    for name, pattern in RUNS.items():
        counts = {g: defaultdict(lambda: [0, 0]) for g in GROUPS}
        rollouts = 0
        for path in sorted(glob.glob(str(ROOT / pattern))):
            for line in open(path):
                row = json.loads(line)
                if row["policy"] != "base":
                    continue
                rollouts += 1
                paragraphs = row["text"].split("</think>")[0].split("<think>")[-1].split("\n\n")
                for i, (before, after) in enumerate(zip(paragraphs, paragraphs[1:], strict=False)):
                    doubt = is_doubt(after)
                    kind = "conclusion" if CONCLUSION.search(before) else "no conclusion"
                    groups = ["all", kind]
                    if i == 0 or not is_doubt(before):
                        groups.append("plain+" + kind)
                    for g in groups:
                        counts[g][row["question_id"]][0] += doubt
                        counts[g][row["question_id"]][1] += 1
        print(f"{name}: {rollouts} rollouts")
        for g in GROUPS:
            c = np.array([v for v in counts[g].values()])
            share, lo, hi = share_with_ci(c)
            print(
                f"  {g:20s} breaks {c[:, 1].sum():7d}  doubt next {share:.1%} [{lo:.1%}, {hi:.1%}]"
            )


if __name__ == "__main__":
    main()
