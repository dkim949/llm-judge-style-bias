# llm-judge-causal-eval

[![CI](https://github.com/dkim949/llm-judge-causal-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/dkim949/llm-judge-causal-eval/actions/workflows/ci.yml)

Do the observational style corrections used for LLM judges recover the effect of actually changing length or markdown, and can a few hundred human labels turn a judge win rate into an interval that covers the human win rate?

## Why it matters

LLM judges prefer longer answers, heavier markdown, the answer in a favored position, and sometimes their own style. Leaderboards still treat a judge win rate as a quality score. Two popular fixes regress the win indicator on those style features and then read a style-held-fixed rating: length-controlled AlpacaEval, and Arena style control. The regression removes an association. It does not, by itself, show that the association is the effect you would get by rewriting the same answer and changing only length or only markdown.

If those numbers differ, a style-controlled leaderboard is not a debiased leaderboard. If a small human set can anchor the judge, the win rate that ships can at least carry an interval for the human preference.

## Method

On a pairwise battle the style-controlled Bradley-Terry model is

```text
logit P(A beats B) = θ_A − θ_B + γ · (x_A − x_B)
```

`θ` is model strength. `x` holds length and the markdown header, list, and bold counts. Arena style control reports `θ`, the strength at equal style. Length-controlled AlpacaEval is the same idea with a length covariate, read at a fixed length gap.

Week 1 fits that model from scratch on a seeded 5,000-row subset of Arena and checks the MLE against unpenalized logistic regression on the same design matrix. The hypotheses and the week-2 rewrite design are in [`docs/hypotheses.md`](docs/hypotheses.md). The data card is [`docs/data.md`](docs/data.md).

The week-2 intervention rewrites one answer so that only length, or only markdown, moves. The observational prediction for that pair is `γ · δ`. The interventional result is the paired log-odds that the rewrite wins. Week 5 compares them. The null is that they match. No sign is predicted for the gap.

The judge sits behind `Judge`. Tests and local runs use `MockJudge`. `RealAPIJudge` raises and does not read a key. The prompt it would send is `prompts/pairwise_judge.v1.md`.

Week 6 takes 200–500 human labels and a large set of judge votes and forms a PPI++ interval for the human win rate (`ppi_py`, MIT). Week 7 uses that interval, together with the intervention gap, as a gate: a judge-only gain is not a ship decision when the human interval includes zero, or when a length or markdown rewrite moves the judge by more than the human gain.

## Where this sits

Length-controlled AlpacaEval (Dubois et al., [arXiv:2404.04475](https://arxiv.org/abs/2404.04475)) and the [Arena style-control](https://lmsys.org/blog/2024-08-28-style-control/) model correct length and markdown inside the regression. CALM (Ye et al., [arXiv:2410.02736](https://arxiv.org/abs/2410.02736)) rewrites answers to inject one bias at a time and records whether the judge flips. It does not ask whether `γ · δ` would have predicted that flip. CJE (Landesberg and Narayan, [arXiv:2512.11150](https://arxiv.org/abs/2512.11150)) calibrates judge scores to a small oracle set and audits transport to a new policy. The target here is a pairwise win rate, and the regression is checked against a rewrite before judge labels are used as predictions of human labels. PPI++ then supplies the interval for the human rate. A calibrated judge of style is still a judge of style.

## Roadmap

| Week | Work | Status |
| --- | --- | --- |
| 1 | Arena 5k subset, Bradley-Terry, style control, hypotheses | Done on the Arena sample |
| 2 | Length-only and markdown-only rewrites of the same answer | Frozen synthetic v1 |
| 3 | Judge harness on the mock backend; real APIs left unwired | Both orders tested offline |
| 4 | Interventional effects of those rewrites | Mock verification only |
| 5 | Compare `γ · δ` to the interventional log-odds | Synthetic comparison only |
| 6 | PPI++ intervals from 200–500 human labels | Not started |
| 7 | Gate judge-only promotion on the interval and the intervention gap | Not started |
| 8 | Release the estimator, the data card, and the limits | Not started |

## First controlled rewrite experiment

The [controlled rewrite report](docs/controlled-rewrites.md) verifies the pipeline on **synthetic data with MockJudge**. It provides no evidence about real judges or humans. The week-1 Arena results below remain separate.

Each of six prompt and baseline pairs has a length edit, a Markdown edit and a meaning-changing control. The [claim checklist](src/llm_judge_causal_eval/rewrites.py) screens all 18 candidates before scoring. The six controls fail. Each mock sees the 12 accepted pairs in both orders. The report retains ties and resamples whole sources for the uncertainty intervals.

The null mock ties every pair. The default mock prefers both edits. A third mock rewards a second bold span and ties on length edits, which checks that the pipeline handles mixed outcomes. The report compares each result with raw Bradley–Terry coefficients fitted on separate synthetic battles. See the [data card](docs/data.md#controlled-rewrites) for the token proxy and checklist limits.

## Week 1 result

On the Arena subset, length, headers, and bold still go with winning after model identity is held fixed. Lists do not. H2 predicted a positive list coefficient. The estimate is negative, and its interval covers zero. The side that wins is still the side with more lists on average. Lists move with length (correlation 0.56) and bold (0.65), so the partial coefficient is not the raw gap.

![Style-controlled Bradley-Terry coefficients on the Arena subset](docs/figures/style_coefficients.png)

Per 1 SD of the A−B difference, the log-odds coefficients are length 0.23 (95% Wald interval 0.08 to 0.37), headers 0.12 (0.01 to 0.22), lists −0.11 (−0.24 to 0.03), and bold 0.32 (0.14 to 0.50). The header interval just clears zero. H1 and H3 hold. H2 holds for headers and bold only.

Strengths barely reorder (Spearman 0.98) and are not invariant. The largest pairwise gap changes by 0.49 log-odds, between `claude-3-5-sonnet-20241022` and `llama-4-maverick-03-26-experimental`. Sampling, the tie rate, and the covariate distributions are in the [data card](docs/data.md).

These are observational associations. Testing the Arena associations against real rewrite judgments remains open.

## Limits

The Arena likelihood excludes ties. The release does not mark which answer was shown on the left, so the fit has no position term. Length uses released assistant tokens per 100. The Arena fit uses one sample and one seed. The synthetic checklist covers only exact repetitions and formatting. PPI++ is not fit yet.

## Run

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
uv run llm-judge-causal-eval
```

The Arena download is cached under `data/` and is gitignored. If the download fails, the command refits a labeled synthetic sample and titles the figure as synthetic. That run checks the code. It is not an Arena result.

After `uv sync`, regenerate only `docs/controlled-rewrites.md` offline from the repository root.

```bash
uv run --offline --frozen llm-judge-causal-eval --rewrites
```

## Licenses

Code in this repository is [MIT](LICENSE), copyright dkim949.

The original synthetic rewrite corpus uses the repository's MIT license. External datasets retain their own licenses.

- [lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k), CC-BY-4.0. Pinned revision `6322995ab34d7c2693e3f47dd13fa5caa0789a74`. Not committed.
- [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), CC-BY-4.0. Not loaded in week 1. Reserved for the human-label weeks.
- `ppi_py` is MIT. It is a week-6 dependency and is not installed yet.

## Layout

```text
src/llm_judge_causal_eval/   estimator, loader, judges, frozen corpus and paired experiment
prompts/                     judge prompt, not sent by the mock
docs/hypotheses.md           pre-registration
docs/data.md                 data card
docs/controlled-rewrites.md  generated synthetic comparison
docs/figures/                figures used above and in the data card
data/                        local download, gitignored
tests/                       pytest
AGENTS.md                    instructions for coding agents
```
