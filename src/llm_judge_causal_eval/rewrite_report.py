"""Regenerate the offline controlled-rewrite report from the repository root."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

import numpy as np
import pandas as pd

from llm_judge_causal_eval.bradley_terry import STYLE_COVARIATES
from llm_judge_causal_eval.data import simulate_battles
from llm_judge_causal_eval.intervention import (
    ScoredPair,
    estimates,
    evaluate,
    fit_score_coefficients,
    resample_sources,
    score_estimates,
)
from llm_judge_causal_eval.judge import MockJudge
from llm_judge_causal_eval.rewrites import CORPUS, VARIANTS, load_corpus, style_delta

BATTLES = 5000
FIT_SEED = 0
ORDER_SEED = 17
BOOTSTRAP_SEED = 42
DRAWS = 2000


def _comparison(name: str, rows: list[ScoredPair]) -> tuple[list[str], list[str]]:
    samples = list(resample_sources(rows, seed=BOOTSTRAP_SEED, draws=DRAWS))
    scores = []
    lines = []
    for arm in ("length", "markdown"):
        pairs = [r for r in rows if r.pair.variant == arm]
        n = len(pairs)
        wins = sum(r.wins for r in pairs)
        ties = sum(r.ties for r in pairs)
        losses = 2 * n - wins - ties
        draws = [[r for r in sample if r.pair.variant == arm] for sample in samples]
        predicted, observed, gap = score_estimates(pairs)
        lo, hi = np.percentile([score_estimates(d)[2] for d in draws], [2.5, 97.5])
        scores.append(
            f"| {name} | {arm} | {predicted:.2%} | {observed:.2%} | "
            f"{100 * gap:z.2f} [{100 * lo:z.2f}, {100 * hi:z.2f}] |"
        )
        low, high = np.percentile([estimates(d) for d in draws], [2.5, 97.5], axis=0)
        cells = [
            f"{value:z.4f} [{lo:z.4f}, {hi:z.4f}]"
            for value, lo, hi in zip(estimates(pairs), low, high, strict=True)
        ]
        lines.append(
            f"| {name} | {arm} | {n} | {wins} / {ties} / {losses} | {observed:.1%} | "
            + " | ".join(cells)
            + " |"
        )
    return scores, lines


def render_report() -> str:
    """Compare deterministic mocks with fits on separate synthetic battles."""
    pairs = load_corpus()
    frame = simulate_battles(n=BATTLES, seed=FIT_SEED).frame
    # Opposite outcomes on identical designs force the null MLE to zero.
    reverse = frame["winner"].replace({"model_a": "model_b", "model_b": "model_a"})
    balanced = pd.concat([frame, frame.assign(winner=reverse)], ignore_index=True)
    neutral = MockJudge(length_weight=0, header_weight=0, list_weight=0, bold_weight=0)
    bold = MockJudge(length_weight=0, header_weight=-2, list_weight=0, bold_weight=1)
    scores = []
    comparisons = []
    coefficients = []
    for name, battles, scenarios in [
        ("Null", balanced, [("Null", neutral)]),
        (
            "Positive bias",
            frame,
            [("Positive bias", MockJudge()), ("Bold preference", bold)],
        ),
    ]:
        gamma = fit_score_coefficients(battles)
        coefficients.append(
            f"| {name} | {len(battles):,} | "
            + " | ".join(f"{gamma[k]:z.4f}" for k in STYLE_COVARIATES)
            + " |"
        )
        for scenario, judge in scenarios:
            rows, rejected = evaluate(pairs, judge, gamma, seed=ORDER_SEED)
            matched, legacy = _comparison(scenario, rows)
            scores.extend(matched)
            comparisons.extend(legacy)

    screening = []
    for variant in VARIANTS:
        cases = [p for p in pairs if p.variant == variant]
        kept = [p for p in cases if p not in rejected]
        deltas = [style_delta(p) for p in kept]
        means = [
            f"{np.mean([d[k] for d in deltas]):.3f}" if kept else "n/a"
            for k in STYLE_COVARIATES
        ]
        screening.append(
            f"| {variant} | {len(cases)} | {len(cases) - len(kept)} | {len(kept)} | "
            + " | ".join(means)
            + " |"
        )
    failures = Counter(reason for reasons in rejected.values() for reason in reasons)
    reasons = ", ".join(f"‘{reason}’ ({count})" for reason, count in failures.items())
    return f"""# Controlled rewrites on synthetic data

**Pipeline verification only.** These MockJudge runs provide no evidence about
real judges or humans. All scenarios use the same frozen pairs.

## Expected and observed rewrite credit

| Scenario | Edit | Predicted | Observed | Gap (points, 95% interval) |
| --- | --- | ---: | ---: | ---: |
{"\n".join(scores)}

Each vote earns 1 for a rewrite win, 0.5 for a tie and 0 for a loss.
For each pair we compare `sigmoid(γ · δ)` with mean credit over both orders,
then average across sources. Gap is observed minus predicted in percentage
points. The synthetic training votes have no ties.
The [measurement plan](measurement.md) specifies how to fit tied votes too.

The intervals resample all six sources with replacement {DRAWS:,} times
(seed {BOOTSTRAP_SEED}), keeping each source's edits and orders together.
They hold γ fixed. The mock and simulator have different scoring rules,
so the gaps exercise the calculation only. Six examples cannot establish
accuracy on a new population.

## Original log-odds comparison

The original diagnostic averages predictions on the log-odds scale and
transforms the observed average afterward. Those operations can disagree
even with correct predictions. Use the score comparison above for the new plan.

| Scenario | Edit | Pairs | W / T / L | Score | Mean γ · δ | Paired log-odds | Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{"\n".join(comparisons)}

W / T / L counts rewrite wins, ties and losses. Each pair gets both orders, with
the first order randomized (seed {ORDER_SEED}). Score gives a tie half credit and
averages the two orders. With n pairs and S = n × score, paired log-odds are
`log((S + 0.5) / (n − S + 0.5))`. The half-pair correction keeps unanimous
wins finite. Their uncorrected log-odds are infinite.

Gap is paired minus predicted log-odds. Brackets give 95% percentile intervals
from {DRAWS:,} bootstrap draws of source IDs with replacement (seed {BOOTSTRAP_SEED}).
Each draw keeps both edits and orders together and recomputes the gap.
Intervals condition on the fitted γ. Identical mock outcomes across sources
give zero-width paired intervals. The correction depends on sample size.

## Eligibility and mean style changes

| Variant | Total | Rejected | Scored | Δ tokens / 100 | Δ headers | Δ lists | Δ bold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{"\n".join(screening)}

The [checklist](../src/llm_judge_causal_eval/rewrites.py) rejected
{len(rejected)} of {len(pairs)} rewrites before scoring. Counts are per scenario.
Failed checks can overlap and include {reasons}.
The [v1 corpus](../src/llm_judge_causal_eval/rewrites.v1.json) uses one claim per
line. An exact repeated claim lengthens the answer. Markdown preserves word
order. Its extra punctuation counts toward the
[synthetic token proxy](data.md#controlled-rewrites).

Corpus SHA-256 `{sha256(CORPUS.read_bytes()).hexdigest()}`

## Observational prediction

| Synthetic fit | Battles | γ per 100 tokens | γ headers | γ lists | γ bold |
| --- | ---: | ---: | ---: | ---: | ---: |
{"\n".join(coefficients)}

Both fits use the raw Bradley–Terry design on synthetic battles generated
separately from the rewrites (`simulate_battles`, n = {BATTLES:,}, seed {FIT_SEED}).
Each prediction is the dot product of fitted γ and the style difference
(rewrite minus baseline), including any Markdown length drift. Model strength
cancels. The table compares the mean prediction with pooled paired log-odds.
These summaries can differ when style changes vary across pairs.

- **Null.** Adding an opposite outcome for every simulated battle forces γ to
  zero. All four mock weights are zero, so every comparison should tie.
- **Positive bias.** The original simulation has positive style coefficients.
  The default mock rewards characters and all three Markdown features, so both
  edits should win. Extra markup also adds characters.
- **Bold preference.** Keep the positive-bias fit fixed. This mock scores
  bold markers minus twice the header count and ignores length and lists.
  One bold span offsets the added header, two spans win, and length edits tie.
  This case checks the interval when outcomes differ across sources.

The deterministic mock weights are separate from the fitted γ.

Regenerate from the repository root after installing the locked dependencies.

```bash
uv run --offline --frozen llm-judge-causal-eval --rewrites
```
"""
