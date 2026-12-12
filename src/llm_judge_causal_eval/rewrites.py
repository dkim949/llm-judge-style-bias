"""Frozen synthetic pairs and a judge-independent checklist for their narrow grammar."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from llm_judge_causal_eval.style import counts_from_text

CORPUS = Path(__file__).with_name("rewrites.v1.json")
VARIANTS = ("length", "markdown", "negative_control")
# Week 1 A−B length SD in docs/data.md. Only a scale check for synthetic tokens.
MAX_TOKEN_DRIFT = 0.1 * 1635


@dataclass(frozen=True)
class Rewrite:
    source_id: str
    prompt: str
    baseline: str
    variant: str
    text: str


def load_corpus(path: Path = CORPUS) -> list[Rewrite]:
    """Expand each prompt/baseline group into its three frozen comparisons."""
    sources = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    pairs = []
    for source in sources:
        key = source["source_id"]
        if key in seen or not key or not source["prompt"].strip():
            raise ValueError(f"duplicate or incomplete source: {key!r}")
        seen.add(key)
        for variant in VARIANTS:
            pairs.append(
                Rewrite(
                    key, source["prompt"], source["baseline"], variant, source[variant]
                )
            )
    return pairs


def _tokens(text: str) -> int:
    """Synthetic token proxy. Count words and individual punctuation marks."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def style_delta(pair: Rewrite) -> dict[str, float]:
    """Rewrite minus baseline, in the order and units of the raw regression."""
    before = counts_from_text(pair.baseline)
    after = counts_from_text(pair.text)
    return {
        "length_per_100_tokens": (_tokens(pair.text) - _tokens(pair.baseline)) / 100,
        **{key: after[key] - before[key] for key in ("headers", "lists", "bold")},
    }


def _unbold(text: str) -> str:
    return re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)


def claim_checklist(baseline: str, rewrite: str) -> dict[str, bool]:
    """Each v1 line after the title is one atomic claim. Allow exact repeats.

    Checking complete lines preserves names, numbers, negations and qualifiers.
    This conservative rule cannot validate free paraphrases.
    """
    title, *claims = baseline.split("\n")
    plain = _unbold(rewrite.removeprefix("# ").replace("\n- ", "\n", 1))
    heading, *proposed = plain.split("\n")
    return {
        "same title": heading == title,
        "all original claims retained": bool(claims) and set(claims) <= set(proposed),
        "no added or changed claims": set(proposed) <= set(claims),
    }


def failed_checks(pair: Rewrite) -> tuple[str, ...]:
    """Check content and isolation before either answer order can be scored."""
    checks = claim_checklist(pair.baseline, pair.text)
    delta = style_delta(pair)
    if pair.variant == "markdown":
        marked = "# " + pair.baseline.replace("\n", "\n- ", 1)
        checks["same wording and order"] = _unbold(pair.text) == marked
        checks["header, list and bold added"] = (
            delta["headers"] == 1 and delta["lists"] == 1 and delta["bold"] >= 2
        )
        checks["length drift below threshold"] = (
            abs(100 * delta["length_per_100_tokens"]) < MAX_TOKEN_DRIFT
        )
    elif pair.variant in ("length", "negative_control"):
        # Negative controls face exactly the same tests as ordinary length edits.
        original, _, extra = pair.text.rpartition("\n")
        checks["exact repetition"] = (
            original == pair.baseline and extra in pair.baseline.split("\n")[1:]
        )
        checks["unchanged markdown"] = all(
            delta[k] == 0 for k in ("headers", "lists", "bold")
        )
        tokens = _tokens(pair.baseline)
        checks["25–35% longer"] = 1.25 * tokens <= _tokens(pair.text) <= 1.35 * tokens
    else:
        raise ValueError(f"unknown variant: {pair.variant}")
    return tuple(name for name, passed in checks.items() if not passed)
