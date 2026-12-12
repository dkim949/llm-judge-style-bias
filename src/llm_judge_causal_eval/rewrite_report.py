"""Regenerate the offline controlled-rewrite report from the repository root."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

import numpy as np
import pandas as pd

from llm_judge_causal_eval.bradley_terry import (
    STYLE_COVARIATES,
    fit_bradley_terry,
    style_matrix,
)
from llm_judge_causal_eval.data import decisive, simulate_battles
from llm_judge_causal_eval.intervention import (
    ScoredPair,
    estimates,
    evaluate,
    resample_sources,
)
from llm_judge_causal_eval.judge import MockJudge
from llm_judge_causal_eval.rewrites import CORPUS, VARIANTS, load_corpus, style_delta

BATTLES = 5000
FIT_SEED = 0
ORDER_SEED = 17
BOOTSTRAP_SEED = 42
DRAWS = 2000


def _comparison(name: str, rows: list[ScoredPair]) -> list[str]:
    samples = list(resample_sources(rows, seed=BOOTSTRAP_SEED, draws=DRAWS))
    lines = []
    for arm in ("length", "markdown"):
        pairs = [r for r in rows if r.pair.variant == arm]
        n = len(pairs)
        wins = sum(r.wins for r in pairs)
        ties = sum(r.ties for r in pairs)
        losses = 2 * n - wins - ties
        score = (wins + ties / 2) / (2 * n)
        boot = [
            estimates([r for r in sample if r.pair.variant == arm])
            for sample in samples
        ]
        low, high = np.percentile(boot, [2.5, 97.5], axis=0)
        cells = [
            f"{value:z.4f} [{lo:z.4f}, {hi:z.4f}]"
            for value, lo, hi in zip(estimates(pairs), low, high, strict=True)
        ]
        lines.append(
            f"| {name} | {arm} | {n} | {wins} / {ties} / {losses} | {score:.1%} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def render_report() -> str:
    """Compare deterministic mocks with fits on separate synthetic battles."""
    pairs = load_corpus()
    frame = decisive(simulate_battles(n=BATTLES, seed=FIT_SEED).frame)
    # Opposite outcomes on identical designs force the null MLE to zero.
    balanced = pd.concat([frame, frame.assign(y=1 - frame["y"])], ignore_index=True)
    neutral = MockJudge(length_weight=0, header_weight=0, list_weight=0, bold_weight=0)
    bold = MockJudge(length_weight=0, header_weight=-2, list_weight=0, bold_weight=1)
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
        fit = fit_bradley_terry(
            battles["model_a"],
            battles["model_b"],
            battles["y"].to_numpy(),
            style_matrix(battles),
        )
        if not fit.converged:
            raise RuntimeError(f"{name} synthetic Bradley-Terry fit did not converge")
        gamma = fit.style_coef
        coefficients.append(
            f"| {name} | {fit.n:,} | "
            + " | ".join(f"{gamma[k]:z.4f}" for k in STYLE_COVARIATES)
            + " |"
        )
        for scenario, judge in scenarios:
            rows, rejected = evaluate(pairs, judge, gamma, seed=ORDER_SEED)
            comparisons.extend(_comparison(scenario, rows))

    screening = []
    for variant in VARIANTS:
        cases = [p for p in pairs if p.variant == variant]
        kept = [p for p in cases if p not in rejected]
        deltas = [style_delta(p) for p in kept]
        means = [
            f"{np.mean([d[k] for d in deltas]):.3f}" if kept else "—"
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
