"""Rank fitting configurations into three buckets: fastest, balanced, smartest.

Each :class:`~profiler.fit.FitResult` gets a *quality* score (model capability x
quantisation fidelity, plus a small bonus for longer context) and a *speed* score
(log-scaled predicted tok/s at full context). A slider in ``[0, 1]`` blends them::

    score = slider * quality + (1 - slider) * speed

``slider=0`` is the "fastest" bucket, ``slider=1`` is "smartest", and the value the
user passes drives "balanced" (default 0.5). Buckets are de-duplicated per model so
the tables show the best configuration of each model rather than the same model at
three context sizes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from profiler.fit import FitResult

SPEED_FLOOR_TOK_S = 1.0
SPEED_CEILING_TOK_S = 200.0
CAPABILITY_FLOOR_PARAMS = 0.5e9
CAPABILITY_CEILING_PARAMS = 120e9
CONTEXT_BONUS = 0.10


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _fidelity(fit: FitResult) -> float:
    if fit.bits >= 16:
        return 1.0
    if fit.bits == 8:
        return 0.97
    if fit.model.qat:
        return 0.93
    return 0.80 if fit.accuracy_label.startswith("risky") else 0.87


def quality_score(fit: FitResult) -> float:
    """0..1: capability (dense-equivalent params, log scale) x fidelity + context bonus."""
    equivalent = math.sqrt(fit.model.total_params * fit.model.active_params)  # geometric mean for MoE
    capability = _clamp(
        (math.log2(equivalent) - math.log2(CAPABILITY_FLOOR_PARAMS))
        / (math.log2(CAPABILITY_CEILING_PARAMS) - math.log2(CAPABILITY_FLOOR_PARAMS))
    )
    context_bonus = CONTEXT_BONUS * _clamp(math.log2(max(fit.context, 1) / 8192) / 4.0)
    return _clamp((capability * _fidelity(fit) + context_bonus) / (1.0 + CONTEXT_BONUS))


def speed_score(fit: FitResult) -> float:
    """0..1: geometric-mean predicted tok/s at full context on a log scale (1 tok/s -> 0, 200 -> 1)."""
    mid = math.sqrt(max(fit.tok_s_low, 1e-9) * max(fit.tok_s_high, 1e-9))
    return _clamp(
        (math.log2(max(mid, SPEED_FLOOR_TOK_S)) - math.log2(SPEED_FLOOR_TOK_S))
        / (math.log2(SPEED_CEILING_TOK_S) - math.log2(SPEED_FLOOR_TOK_S))
    )


@dataclass
class Ranked:
    fit: FitResult
    quality: float
    speed: float
    score: float


def rank(fits: list[FitResult], slider: float, min_tok_s: float = 0.0, min_context: int = 0) -> list[Ranked]:
    """Score fitting configurations and sort them best-first (ties: smaller footprint wins)."""
    if not 0.0 <= slider <= 1.0:
        raise ValueError("slider must be within [0, 1]")
    ranked = []
    for fit in fits:
        if not fit.fits or fit.tok_s_low < min_tok_s or fit.context < min_context:
            continue
        quality, speed = quality_score(fit), speed_score(fit)
        ranked.append(Ranked(fit, quality, speed, slider * quality + (1.0 - slider) * speed))
    ranked.sort(key=lambda r: (-r.score, r.fit.footprint_gb))
    return ranked


def dedupe_by_model(ranked: list[Ranked]) -> list[Ranked]:
    seen: set[str] = set()
    unique = []
    for item in ranked:
        if item.fit.model.name not in seen:
            seen.add(item.fit.model.name)
            unique.append(item)
    return unique


def buckets(fits: list[FitResult], slider: float = 0.5, top: int = 5, min_tok_s: float = 0.0,
            min_context: int = 0, dedupe: bool = True) -> dict[str, list[Ranked]]:
    """``{"fastest": ..., "balanced": ..., "smartest": ...}`` with up to ``top`` entries each."""
    out: dict[str, list[Ranked]] = {}
    for name, weight in (("fastest", 0.0), ("balanced", slider), ("smartest", 1.0)):
        ranked = rank(fits, weight, min_tok_s, min_context)
        out[name] = (dedupe_by_model(ranked) if dedupe else ranked)[:top]
    return out


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------

COLUMNS = ("model", "quant", "context", "footprint", "tok/s @ctx", "accuracy", "spec-dec", "device", "score")


def format_row(item: Ranked) -> tuple[str, ...]:
    fit = item.fit
    return (
        fit.model.name,
        fit.quant_tag,
        f"{fit.context // 1024}k",
        f"{fit.footprint_gb:.1f} GB",
        f"{fit.tok_s_low:.0f}-{fit.tok_s_high:.0f}",
        fit.accuracy_label,
        f"yes ({fit.drafter.name})" if fit.spec_decoding and fit.drafter else "no",
        fit.device,
        f"{item.score:.2f}",
    )


def format_table(items: list[Ranked], title: str) -> str:
    rows = [format_row(item) for item in items]
    if not rows:
        return f"== {title} ==\n  (nothing fits with the current filters)"
    widths = [max(len(col), *(len(r[i]) for r in rows)) for i, col in enumerate(COLUMNS)]
    header = "  ".join(col.ljust(w) for col, w in zip(COLUMNS, widths))
    lines = [f"== {title} ==", header, "-" * len(header)]
    lines.extend("  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows)
    return "\n".join(lines)


def format_buckets(groups: dict[str, list[Ranked]], slider: float) -> str:
    titles = {
        "fastest": "fastest (slider 0.0)",
        "balanced": f"balanced (slider {slider:.2f})",
        "smartest": "smartest (slider 1.0)",
    }
    return "\n\n".join(format_table(items, titles[name]) for name, items in groups.items())
