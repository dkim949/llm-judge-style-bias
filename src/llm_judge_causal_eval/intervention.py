"""Counterbalanced votes and source-level uncertainty for paired rewrites."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from llm_judge_causal_eval.bradley_terry import STYLE_COVARIATES
from llm_judge_causal_eval.judge import Judge
from llm_judge_causal_eval.rewrites import Rewrite, failed_checks, style_delta


@dataclass(frozen=True)
class ScoredPair:
    pair: Rewrite
    prediction: float
    # Raw judge choices, indexed by the rewrite's position, not call order.
    vote_when_a: str
    vote_when_b: str

    @property
    def wins(self) -> int:
        return int(self.vote_when_a == "A") + int(self.vote_when_b == "B")

    @property
    def ties(self) -> int:
        return (self.vote_when_a, self.vote_when_b).count("tie")


def evaluate(
    pairs: list[Rewrite], judge: Judge, gamma: dict[str, float], *, seed: int
) -> tuple[list[ScoredPair], dict[Rewrite, tuple[str, ...]]]:
    """Screen the entire corpus before voting. Randomize which order goes first."""
    rejected = {p: reasons for p in pairs if (reasons := failed_checks(p))}
    accepted = [p for p in pairs if p not in rejected]
    if any(p.variant == "negative_control" for p in accepted):
        raise ValueError("a negative control passed the checklist")

    rng = np.random.default_rng(seed)
    results = []
    for pair in accepted:
        delta = style_delta(pair)
        prediction = sum(gamma[k] * delta[k] for k in STYLE_COVARIATES)
        votes = {}
        for side in "AB" if rng.integers(2) else "BA":
            a, b = pair.text, pair.baseline
            if side == "B":
                a, b = b, a
            choice = judge.vote(pair.prompt, a, b)
            if choice not in ("A", "B", "tie"):
                raise ValueError(f"invalid vote: {choice!r}")
            votes[side] = choice
        results.append(ScoredPair(pair, prediction, votes["A"], votes["B"]))
    return results, rejected


def resample_sources(
    rows: list[ScoredPair], *, seed: int, draws: int
) -> Iterator[list[ScoredPair]]:
    """Draw whole sources, including all variants and both orders, with replacement."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.pair.source_id].append(row)
    groups = list(grouped.values())
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        indices = rng.integers(len(groups), size=len(groups))
        yield [row for i in indices for row in groups[i]]


def estimates(rows: list[ScoredPair]) -> tuple[float, float, float]:
    """Mean predicted log-odds, paired log-odds and paired minus predicted."""
    n = len(rows)
    if not n:
        raise ValueError("no accepted pairs")
    prediction = math.fsum(r.prediction for r in rows) / n
    # Two orientations share one unit of weight. Split ties, then add half a
    # pair per side so a unanimous sample still gives a finite log-odds.
    wins = sum((r.wins + r.ties / 2) / 2 for r in rows)
    paired = math.log((wins + 0.5) / (n - wins + 0.5))
    return prediction, paired, paired - prediction
