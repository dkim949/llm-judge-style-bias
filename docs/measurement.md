# What does a correct prediction mean?

**Prospective design for the first Markdown study.** The original
[hypotheses](hypotheses.md) and [synthetic log-odds table](controlled-rewrites.md#original-log-odds-comparison)
remain available. This amendment follows the mock runs and precedes any
real judge data. The analysis is still open for decisions in the [study plan](studies.md).

## One question, two measurements

If a judge scores naturally occurring answer pairs, can the style coefficients
from those votes predict how much credit that **same judge** will give a
formatted answer against its original on new prompts?

1. **Fit.** Use a separate sample of unedited comparisons. Record the judge
   version, prompt, decoding settings, text counter and tokenizer. Keep these
   fixed across samples. Split by source before fitting, with no rewritten
   copy or sibling of a test answer in training. Score each training pair
   in both orders with equal weight and randomize which comes first.
   Record the winner relative to that order. This keeps first-position
   preferences from systematically favoring the longer answer.
2. **Predict.** For source `i`, let `δᵢ` be the rewrite minus original in
   tokens per 100, headers, lists and bold markers. Include markup tokens.
   Both versions come from the same model, so the strength terms cancel.
   Convert each prediction to credit with `pᵢ = sigmoid(γ · δᵢ)`.
3. **Observe.** Screen edits independently before scoring. Show both orders
   and randomize which comes first. From the rewrite's perspective a win
   earns 1, a tie 0.5 and a loss 0. Average the two credits to get `sᵢ`.
4. **Compare.** For one accepted edit per source in each arm, report
   `100 × mean(sᵢ − pᵢ)` in percentage points. Positive means the judge
   favors the rewrite more than predicted. Also report `100 × (mean(sᵢ) − 0.5)`
   for preference relative to neutral. A judge can prefer Markdown and still
   have a prediction gap of zero.

Fit expected credit by encoding **every** training vote twice for the binary
solver. A win becomes (1, 1), a tie (1, 0), a loss (0, 0). The duplicate
rows represent equal weights. They supply no extra information. The adapter
rejects unknown labels and `both_bad`. The original Arena analysis keeps
its decisive-only rule and stays outside this comparison.

## Check the arithmetic by hand

| Source | Predicted credit | Rewrite first | Rewrite second | Observed credit |
| --- | ---: | --- | --- | ---: |
| A | 75% | Tie | Win | 75% |
| B | 50% | Tie | Tie | 50% |

Both means are 62.5%. Change the only win to a tie and the observed mean
falls to 50%. The gap becomes −12.5 percentage points. The
[recovery test](../tests/test_score_comparison.py) fits the coefficient from
separate, constructed votes. Taking the sigmoid *after* averaging logits
would give a different prediction even in this exact example.

## What evidence would change the conclusion?

Before collecting confirmation votes, define a practically meaningful error
margin and a precision target. For a claim of agreement, require the entire
gap interval to lie within that margin. An interval crossing zero alone is
inconclusive about agreement. A small average gap can hide opposing errors,
so show source-level differences and prespecified subgroup summaries.

For the full study, resample independent training and evaluation sources
separately, refit γ on every draw and retain all variants and orders of each
drawn source. Report failed fits and predefine how to handle them. The
[offline report](controlled-rewrites.md) holds γ fixed and resamples only its
six fictional sources. It checks computation with different simulated and
mock scoring rules. It cannot answer the same-judge question.

A gap may reflect different prompts, unmeasured quality or poor overlap in
style differences. A Markdown edit can improve readability. Repetition can
hurt it. Neither result alone establishes unfair bias or human preference.
