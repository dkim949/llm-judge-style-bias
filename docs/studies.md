# Research tasks

**Working paper**

*Can Observational Data Predict the Effects of Answer Style on LLM Judgments?*

Start with [one Markdown pair](#first-session). Check a box when the linked
evidence exists. Keep a short [study record](study-template.md) for each
new result, including a null result. The first paper can stop after the
Markdown comparison. Length and human judgments are separate extensions.

## First session

Open the [lockers example](../src/llm_judge_causal_eval/rewrites.v1.json).
Read the original and the Markdown version. Before running anything, write
down what changed, what stayed fixed and which version you expect a judge
to choose. Which answer should fail the claim check, and why?

After `uv sync`, run these from the repository root.

```bash
uv run --offline --frozen pytest -q tests/test_rewrites.py -k frozen_sources
uv run --offline --frozen pytest -q tests/test_score_comparison.py
uv run --offline --frozen llm-judge-causal-eval --rewrites
```

Compare your notes with the [checklist](../src/llm_judge_causal_eval/rewrites.py)
and [mock report](controlled-rewrites.md). Record one thing the test would
miss. A passing test says nothing about a real judge's preference.

## Phase 0. Specify the question

- [x] 0.1 State the [primary comparison](measurement.md) in one sentence.
- [x] 0.2 Identify [related methods](../README.md#related-work) and the question to test.
- [x] 0.3 Define score, sign, unit, tie rule and source weights in the measurement plan.
- [ ] 0.4 Choose an error margin in percentage points. Give an example where a larger error would change a decision.
- [ ] 0.5 Freeze the primary contrast, exclusions and uncertainty method in a dated record before confirmation votes.

## Study 1. What do human votes tell us?

- [x] 1.1 Pin the public data revision and draw [5,000 rows](data.md).
- [x] 1.2 Reconcile exclusions to 3,594 decisive comparisons and 48 models.
- [x] 1.3 Check the [estimator](../tests/test_bradley_terry.py) against logistic regression.
- [x] 1.4 Report coefficients and intervals against the [original hypotheses](hypotheses.md).
- [ ] 1.5 Explain the raw and adjusted list results in your own words.
- [ ] 1.6 Compare decisive and half-credit fits on a fixed set of models. Report ties and both-bad votes separately.

## Offline checks for all studies

- [x] V1 Freeze [six sources](data.md#controlled-rewrites) and their three variants.
- [x] V2 Reject changed claims before voting. Verify that no rejected pair reaches the judge.
- [x] V3 Exercise both orders, ties and source-level resampling in [tests](../tests/test_rewrites.py).
- [x] V4 Regenerate the [null and biased mock results](controlled-rewrites.md).
- [x] V5 Recover the [known credit and a deliberately wrong prediction](../tests/test_score_comparison.py).
- [ ] V6 Simulate independent training and evaluation samples. Check interval coverage when refitting on each draw.

## Study 2. Does Markdown change LLM judgments?

- [ ] 2.1 Write one original and one formatted version. Show that stripping markup restores the original words in order.
- [ ] 2.2 Change one condition or number. Verify rejection before a vote.
- [ ] 2.3 Build a new version with ten pilot sources. Log marker counts, token drift and exclusions. Keep v1 frozen.
- [ ] 2.4 Review meaning and readability without seeing votes. Record disagreements separately.
- [ ] 2.5 Specify one local model, prompt, tokenizer, decoding settings and seed. Keep paid APIs disabled.
- [ ] 2.6 Run one pair in both orders. Save both raw decisions and verify the direction by hand.
- [ ] 2.7 Pilot the ten sources. Tabulate wins, ties, losses, order reversals and missing votes.
- [ ] 2.8 Simulate the number of independent sources needed for the chosen precision. Keep pilot sources out of confirmation.
- [ ] 2.9 Freeze the confirmation corpus and analysis plan. If testing predictions, complete 4.1 and 4.2 before scoring. Report mean credit, interval and rejection counts.

## Study 3. Does answer length change LLM judgments?

- [ ] 3.1 Write a natural expansion that adds no facts. Document what the exact-match checker cannot verify.
- [ ] 3.2 Review the expansion independently. Record clarity and redundancy alongside claim preservation.
- [ ] 3.3 Compare natural expansions with exact repetition separately. Report achieved length and any formatting drift.
- [ ] 3.4 Repeat the two-order protocol and write a separate result for each edit type.

## Study 4. Can prior votes predict the edit response?

Start with Study 2. Repeat for Study 3 only when its data are ready.

- [ ] 4.1 Score unedited pairs with the same judge in both orders with equal weight. Check source separation and feature overlap.
- [ ] 4.2 Fit expected credit, check convergence and freeze per-pair predictions before scoring held-out edits.
- [ ] 4.3 Join by source and edit. Verify a single prediction and vote by hand.
- [ ] 4.4 Compute the [prediction gap](measurement.md) and interval with both sources of uncertainty.
- [ ] 4.5 Repeat with a second model family before making cross-model claims.
- [ ] 4.6 Publish one figure and a short paper with a reproduction command, limitations and any null result.

## Study 5. Do humans respond differently?

- [ ] 5.1 Define the human comparison and settle ethics review, consent and data handling before recruitment.
- [ ] 5.2 Collect blinded ratings for the same pairs. Preserve source and rater identifiers in de-identified form.
- [ ] 5.3 Compare human and model credit with uncertainty accounting for repeated ratings. State who the result applies to.

The [original schedule](hypotheses.md) remains a record of earlier plans.
Human win-rate calibration and deployment decisions are outside the first paper.
