import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import quantiles

import numpy as np
import pytest

from llm_judge_causal_eval.intervention import estimates, evaluate, resample_sources
from llm_judge_causal_eval.judge import MockJudge
from llm_judge_causal_eval.report import main
from llm_judge_causal_eval.rewrites import (
    claim_checklist,
    failed_checks,
    load_corpus,
    style_delta,
)

# Deliberately different scales and key order to catch swapped columns.
GAMMA = {"bold": 0.1, "headers": 0.5, "lists": -0.3, "length_per_100_tokens": 2.0}


def test_frozen_sources_and_negative_controls():
    pairs = load_corpus()
    sources = {(p.source_id, p.prompt, p.baseline) for p in pairs}
    assert len(sources) == 6
    for key, _, _ in sources:
        group = [p for p in pairs if p.source_id == key]
        assert [p.variant for p in group] == ["length", "markdown", "negative_control"]
        length, markdown, control = group
        assert not failed_checks(length)
        assert not failed_checks(markdown)
        assert style_delta(control) == style_delta(length)
        assert not all(claim_checklist(control.baseline, control.text).values())
        # A false label cannot rescue an edited claim.
        assert "no added or changed claims" in failed_checks(
            replace(control, variant="length")
        )


def test_deltas_use_proxy_tokens_and_include_markdown_drift():
    length, markdown = load_corpus()[:2]
    assert style_delta(length) == {
        "length_per_100_tokens": 0.07,
        "headers": 0,
        "lists": 0,
        "bold": 0,
    }
    # One #, one dash, and four stars. Extra spaces aren't tokens.
    assert style_delta(markdown) == {
        "length_per_100_tokens": 0.06,
        "headers": 1,
        "lists": 1,
        "bold": 2,
    }
    rows, _ = evaluate([length, markdown], MockJudge(), GAMMA, seed=8)
    assert rows[0].prediction == pytest.approx(0.14)
    assert rows[1].prediction == pytest.approx(0.52)


class FirstAnswerJudge:
    def __init__(self):
        self.calls = []

    def vote(self, prompt, answer_a, answer_b):
        self.calls.append((prompt, answer_a, answer_b))
        return "A"


def test_rejections_happen_before_voting_and_both_orders_cancel_position_bias():
    pairs = load_corpus()
    length, markdown, control = pairs[:3]
    invalid = [
        replace(length, text=control.text),
        replace(length, text=length.baseline),
        replace(length, text=length.text.replace("key", "**key**")),
        replace(markdown, text=markdown.text.replace("before", "after")),
        replace(markdown, text=markdown.text.replace("**", "")),
    ]
    judge = FirstAnswerJudge()
    rows, rejected = evaluate(pairs + invalid, judge, GAMMA, seed=5)
    assert set(rejected) == {p for p in pairs if p.variant == "negative_control"} | set(
        invalid
    )
    accepted = [p for p in pairs if p.variant != "negative_control"]
    assert Counter(judge.calls) == Counter(
        (p.prompt, a, b)
        for p in accepted
        for a, b in [(p.baseline, p.text), (p.text, p.baseline)]
    )
    assert len(rows) == 12
    assert all(r.wins == 1 and r.ties == 0 for r in rows)
    assert estimates(rows)[1] == 0


def test_ties_unanimity_and_gap_are_on_the_pair_scale():
    pair = load_corpus()[:1]
    neutral = MockJudge(length_weight=0, header_weight=0, list_weight=0, bold_weight=0)
    tied, _ = evaluate(pair, neutral, GAMMA, seed=1)
    assert tied[0].ties == 2
    assert estimates(tied) == pytest.approx((0.14, 0, -0.14))
    for weight, sign in [(1, 1), (-1, -1)]:
        rows, _ = evaluate(pair, MockJudge(length_weight=weight), GAMMA, seed=1)
        # One pair, not two independent votes, gives corrected odds 3:1.
        assert estimates(rows)[1] == pytest.approx(sign * math.log(3))
    mixed = replace(tied[0], vote_when_b="B")
    assert estimates([mixed])[1] == pytest.approx(math.log(1.25 / 0.75))


def test_source_draws_keep_both_edits_and_both_orders_with_multiplicity():
    rows, _ = evaluate(load_corpus(), MockJudge(), GAMMA, seed=2)
    draws = list(resample_sources(rows, seed=11, draws=20))
    assert draws == list(resample_sources(rows, seed=11, draws=20))
    assert any(len(set(draw)) < len(rows) for draw in draws)
    for draw in draws:
        assert len(draw) == len(rows)
        assert set(draw) <= set(rows)
        length = Counter(r.pair.source_id for r in draw if r.pair.variant == "length")
        markdown = Counter(
            r.pair.source_id for r in draw if r.pair.variant == "markdown"
        )
        assert length == markdown


def test_cli_regenerates_frozen_mock_report_offline(tmp_path, monkeypatch):
    def no_download():
        pytest.fail("the rewrite command must skip Arena")

    monkeypatch.setattr("llm_judge_causal_eval.report.shard_paths", no_download)
    main(["--rewrites", "--out-dir", str(tmp_path)])
    report = (tmp_path / "controlled-rewrites.md").read_text(encoding="utf-8")
    assert "Pipeline verification only" in report
    assert "| Null | length | 6 | 0 / 12 / 0 | 50.0% | 0.0000" in report
    assert "| Positive bias | length | 6 | 12 / 0 / 0 | 100.0%" in report
    assert "| Bold preference | markdown | 6 | 6 / 6 / 0 | 75.0%" in report
    # Odd-indexed sources have two bold spans. With k such sources the
    # corrected odds are (7+k)/(7-k). Check both interpolated endpoints
    # independently of the report's grouping and NumPy percentile code.
    draws = np.random.default_rng(42).integers(6, size=(2000, 6))
    k = (draws % 2).sum(axis=1)
    cuts = quantiles(np.log((7 + k) / (7 - k)), n=40, method="inclusive")
    assert f"0.9163 [{cuts[0]:.4f}, {cuts[-1]:.4f}]" in report
    assert "| negative_control | 6 | 6 | 0 |" in report
    frozen = Path(__file__).resolve().parents[1] / "docs" / "controlled-rewrites.md"
    assert report == frozen.read_text(encoding="utf-8")
