"""Known half-credit scores with independent training votes and held-out pairs."""

from dataclasses import replace
from math import log

import pandas as pd
import pytest

from llm_judge_causal_eval.intervention import (
    evaluate,
    fit_score_coefficients,
    score_estimates,
)
from llm_judge_causal_eval.judge import MockJudge
from llm_judge_causal_eval.rewrites import load_corpus


def battles():
    # A and B have equal strength. Each of five designs occurs twice.
    # Only the last one favors A (one win and one tie for two bold markers).
    rows = []
    for feature in (None, "length", "headers", "lists", "bold"):
        for winner in ("model_a", "tie" if feature == "bold" else "model_b"):
            row = dict(model_a="left", model_b="right", winner=winner)
            for key in ("length", "headers", "lists", "bold"):
                row[key + "_a"] = 2 if key == feature else 0
                row[key + "_b"] = 0
            rows.append(row)
    return pd.DataFrame(rows)


def test_half_credit_recovery_and_deliberate_mismatch():
    gamma = fit_score_coefficients(battles())
    assert gamma == pytest.approx(
        {"bold": log(3) / 2, "lists": 0, "headers": 0, "length_per_100_tokens": 0},
        abs=1e-9,
    )
    pairs = load_corpus()
    neutral = MockJudge(length_weight=0, header_weight=0, list_weight=0, bold_weight=0)
    # First source adds one bold span. Second source repeats a claim.
    rows, rejected = evaluate([pairs[1], pairs[3]], neutral, gamma, seed=3)
    assert not rejected
    # Mean of 75% and 50%, distinct from the sigmoid of the mean logit.
    assert score_estimates(rows) == pytest.approx((0.625, 0.5, -0.125))
    rows[0] = replace(rows[0], vote_when_b="B")
    assert score_estimates(rows) == pytest.approx((0.625, 0.625, 0), abs=1e-9)


def test_both_bad_is_not_an_ordinary_tie():
    frame = battles()
    frame.loc[0, "winner"] = "both_bad"
    with pytest.raises(ValueError, match="winner"):
        fit_score_coefficients(frame)
