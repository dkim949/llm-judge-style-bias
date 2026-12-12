# Controlled rewrites on synthetic data

**Pipeline verification only.** These MockJudge runs provide no evidence about
real judges or humans. All scenarios use the same frozen pairs.

| Scenario | Edit | Pairs | W / T / L | Score | Mean γ · δ | Paired log-odds | Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Null | length | 6 | 0 / 12 / 0 | 50.0% | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| Null | markdown | 6 | 0 / 12 / 0 | 50.0% | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| Positive bias | length | 6 | 12 / 0 / 0 | 100.0% | 0.0209 [0.0199, 0.0218] | 2.5649 [2.5649, 2.5649] | 2.5441 [2.5432, 2.5450] |
| Positive bias | markdown | 6 | 12 / 0 / 0 | 100.0% | 0.3955 [0.3610, 0.4305] | 2.5649 [2.5649, 2.5649] | 2.1694 [2.1345, 2.2039] |
| Bold preference | length | 6 | 0 / 12 / 0 | 50.0% | 0.0209 [0.0199, 0.0218] | 0.0000 [0.0000, 0.0000] | -0.0209 [-0.0218, -0.0199] |
| Bold preference | markdown | 6 | 6 / 6 / 0 | 75.0% | 0.3955 [0.3610, 0.4305] | 0.9163 [0.2877, 1.8111] | 0.5208 [-0.0733, 1.3806] |

W / T / L counts rewrite wins, ties and losses. Each pair gets both orders, with
the first order randomized (seed 17). Score gives a tie half credit and
averages the two orders. With n pairs and S = n × score, paired log-odds are
`log((S + 0.5) / (n − S + 0.5))`. The half-pair correction keeps unanimous
wins finite. Their uncorrected log-odds are infinite.

Gap is paired minus predicted log-odds. Brackets give 95% percentile intervals
from 2,000 bootstrap draws of source IDs with replacement (seed 42).
Each draw keeps both edits and orders together and recomputes the gap.
Intervals condition on the fitted γ. Identical mock outcomes across sources
give zero-width paired intervals. The correction depends on sample size.

## Eligibility and mean style changes

| Variant | Total | Rejected | Scored | Δ tokens / 100 | Δ headers | Δ lists | Δ bold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| length | 6 | 0 | 6 | 0.075 | 0.000 | 0.000 | 0.000 |
| markdown | 6 | 0 | 6 | 0.080 | 1.000 | 1.000 | 3.000 |
| negative_control | 6 | 6 | 0 | — | — | — | — |

The [checklist](../src/llm_judge_causal_eval/rewrites.py) rejected
6 of 18 rewrites before scoring. Counts are per scenario.
Failed checks can overlap and include ‘all original claims retained’ (6), ‘no added or changed claims’ (6), ‘exact repetition’ (6).
The [v1 corpus](../src/llm_judge_causal_eval/rewrites.v1.json) uses one claim per
line. An exact repeated claim lengthens the answer. Markdown preserves word
order. Its extra punctuation counts toward the
[synthetic token proxy](data.md#controlled-rewrites).

Corpus SHA-256 `1d103b3926fc46c244b943aada0958a22a4b51c7c711b746e4717156b5940e0e`

## Observational prediction

| Synthetic fit | Battles | γ per 100 tokens | γ headers | γ lists | γ bold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Null | 10,000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Positive bias | 5,000 | 0.2782 | 0.1130 | 0.1217 | 0.0462 |

Both fits use the raw Bradley–Terry design on synthetic battles generated
separately from the rewrites (`simulate_battles`, n = 5,000, seed 0).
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
