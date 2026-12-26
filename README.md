# How Does Answer Style Affect LLM Judgments?

[![CI](https://github.com/dkim949/llm-judge-style-bias/actions/workflows/ci.yml/badge.svg)](https://github.com/dkim949/llm-judge-style-bias/actions/workflows/ci.yml)

Would a judge choose the same answer more often if it had a heading, a list
and a few bold words? Can we predict that preference from the judge's past
votes? This project starts with Markdown and studies length separately.

**Current evidence** covers human preferences in Arena and synthetic checks
with `MockJudge`. No real LLM has scored the rewrites. The first open study
is a Markdown pilot.

[Start with one pair](docs/studies.md#first-session) | [Study tasks](docs/studies.md) | [Measurement plan](docs/measurement.md) | [Offline report](docs/controlled-rewrites.md)

## What is already known here?

| Evidence | Finding | Limit |
| --- | --- | --- |
| [Human Arena votes](docs/data.md) | In 3,594 decisive comparisons, longer answers and more headers and bold markers were associated with winning after adjusting for model identity. | Better answers may also be longer or easier to read. |
| [Synthetic rewrite checks](docs/controlled-rewrites.md) | The checklist excluded all six changed claims. Three mock settings exercised ties, wins and mixed outcomes on the 12 accepted pairs. | These outcomes follow rules set in code. |
| [Score recovery](tests/test_score_comparison.py) | A known 62.5% prediction matches the constructed votes. Changing one win to a tie produces a −12.5 percentage point gap. | This verifies arithmetic only. |

## How to test the prediction

The style-controlled Bradley–Terry model for decisive votes is

```text
logit P(A beats B) = θ_A − θ_B + γ · (x_A − x_B)
```

Here θ represents model strength. The four style features in x are length
per 100 tokens and counts of headers, lists and bold markers. The
[original hypotheses](docs/hypotheses.md) preserve the predictions made
before the Arena fit.

For the new study, fit the same judge on unedited answers and test on
different prompts. Give a tie half credit in both parts. Compare the
predicted score for each edit with the score the rewrite earns in both
answer orders. The [measurement plan](docs/measurement.md) explains
why the order of averaging matters. Human Arena coefficients stay separate.

## Related work

[Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) and
[Arena style control](https://lmsys.org/blog/2024-08-28-style-control/)
adjust preferences using regression. [Flattery, Fluff, and Fog](https://arxiv.org/abs/2506.05339)
uses controlled pairs to measure style preferences. The question here is
how closely a prediction from earlier votes matches the score on new edits.

## Arena results

On the Arena subset, length, headers, and bold still go with winning after model identity is held fixed. Lists do not. H2 predicted a positive list coefficient. The estimate is negative, and its interval covers zero. The side that wins is still the side with more lists on average. Lists move with length (correlation 0.56) and bold (0.65), so the partial coefficient is not the raw gap.

![Style-controlled Bradley-Terry coefficients on the Arena subset](docs/figures/style_coefficients.png)

Per 1 SD of the A−B difference, the log-odds coefficients are length 0.23 (95% Wald interval 0.08 to 0.37), headers 0.12 (0.01 to 0.22), lists −0.11 (−0.24 to 0.03), and bold 0.32 (0.14 to 0.50). The header interval just clears zero. H1 and H3 hold. H2 holds for headers and bold only.

Strengths barely reorder (Spearman 0.98) and are not invariant. The largest pairwise gap changes by 0.49 log-odds, between `claude-3-5-sonnet-20241022` and `llama-4-maverick-03-26-experimental`. Sampling, the tie rate, and the covariate distributions are in the [data card](docs/data.md).

The original fit excludes ties and both-bad votes. The release does not
identify which answer appeared on the left. The fit uses a single sample
and seed. Read the [data card](docs/data.md) before interpreting the plot.

## Run locally

The GitHub repository is `llm-judge-style-bias`. The existing Python import
`llm_judge_causal_eval` and CLI `llm-judge-causal-eval` remain compatible.
With Python 3.12 and [uv](https://docs.astral.sh/uv/), run `uv sync` once.
Regenerate the synthetic report offline from the repository root with

```bash
uv run --offline --frozen llm-judge-causal-eval --rewrites
```

Run the checks with

```bash
uv run --offline --frozen pytest
uv run --offline --frozen ruff check .
uv run --offline --frozen ruff format --check .
```

The [judge interface](src/llm_judge_causal_eval/judge.py) uses `MockJudge`
offline. `RealAPIJudge` raises without reading a key. The
[pairwise prompt](prompts/pairwise_judge.v1.md) is reserved for later use.

The separate `uv run llm-judge-causal-eval` command attempts an Arena download
and writes figures. If loading fails it falls back to a **synthetic** fit.
Check the printed source and figure title before using any numbers.

## Licenses

Code in this repository is [MIT](LICENSE), copyright dkim949.

The original synthetic rewrite corpus uses the repository's MIT license. External datasets retain their own licenses.

- [lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k), CC-BY-4.0. Pinned revision `6322995ab34d7c2693e3f47dd13fa5caa0789a74`. Not committed.
