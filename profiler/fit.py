"""Does a (model, bits, context) configuration fit, and how fast will it decode?

Memory::

    footprint = weights(total params, bits) + KV(context x concurrency) + overhead

``weights`` uses *total* parameters even for MoE models (every expert must be
resident; only the routing decides which ones are read). ``overhead`` covers the
runtime, compute buffers and (on GPUs) the driver context.

Speed - decode is bandwidth-bound, not compute-bound. Producing one token means
streaming every *active* weight plus the whole KV cache for the current context
through the memory bus once::

    bytes_per_token = active_params * bytes_per_param + kv_bytes_per_token * context
    tok/s           = bandwidth / bytes_per_token * efficiency        (efficiency band 0.5 - 0.8)

The efficiency band absorbs everything the formula ignores (kernel quality,
attention compute, batch effects). :func:`evaluate` reports the range at a *full*
context (late in a long agent loop) and at an empty context (first turn).

Accuracy is a qualitative label from the bit width and whether the model has a
quantisation-aware-trained variant: agents need exact tool-call structure, so a
4-bit quantisation that is fine for chat is not automatically fine here.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable

from profiler.catalog import (
    CATALOG,
    GB,
    QUANT_TAGS,
    ModelSpec,
    active_weights_bytes,
    find_drafter,
    kv_bytes_per_token,
    targets,
    weights_bytes,
)
from profiler.hardware import HardwareProfile

EFFICIENCY_BAND: tuple[float, float] = (0.5, 0.8)
RUNTIME_OVERHEAD_GB = 1.0       # runtime + CUDA/Metal context + misc allocations
COMPUTE_BUFFER_FACTOR = 0.05    # compute/scratch buffers scale with weights + KV
DRAFTER_BITS = 8                # drafters are small; keep them at 8-bit so they do not miss


@dataclass
class MemoryBudget:
    """What the runtime may actually use, independent of how it was detected."""

    ram_gb: float
    ram_bandwidth_gbs: float
    vram_gb: float | None = None
    vram_bandwidth_gbs: float | None = None
    unified: bool = False
    efficiency: tuple[float, float] = EFFICIENCY_BAND

    @classmethod
    def from_profile(
        cls,
        profile: HardwareProfile,
        ram_fraction: float = 0.9,
        vram_fraction: float = 0.92,
        fallback_bandwidth_gbs: float = 20.0,
    ) -> "MemoryBudget":
        """Derive a budget from a :class:`HardwareProfile` (available RAM, VRAM headroom for the driver)."""
        bandwidth = profile.measured_bandwidth_gbs or fallback_bandwidth_gbs
        ram_gb = profile.ram_available_gb * ram_fraction
        if profile.unified_memory and profile.unified_gpu_share:
            pool = min(profile.ram_total_gb * profile.unified_gpu_share, profile.ram_available_gb) * ram_fraction
            return cls(ram_gb, bandwidth, pool, bandwidth, unified=True)
        if profile.gpus:
            vram = sum(g.vram_total_gb for g in profile.gpus) * vram_fraction
            gpu_bw = profile.gpus[0].theoretical_bandwidth_gbs
            return cls(ram_gb, bandwidth, vram, gpu_bw)
        return cls(ram_gb, bandwidth)

    @property
    def capacity_gb(self) -> float:
        """Largest footprint that could fit anywhere (VRAM + RAM, or the unified pool)."""
        if self.unified:
            return self.vram_gb or 0.0
        return self.ram_gb + (self.vram_gb or 0.0)


@dataclass
class Placement:
    device: str          # gpu | gpu (unified) | gpu+cpu | cpu | none
    fits: bool
    headroom_gb: float
    gpu_layers: int | None
    bandwidth_gbs: float
    notes: list[str] = field(default_factory=list)


@dataclass
class FitResult:
    """Everything the recommender and the harness writer need for one configuration."""

    model: ModelSpec
    bits: int
    context: int
    concurrency: int
    kv_bits: int
    weights_gb: float
    kv_gb: float
    overhead_gb: float
    footprint_gb: float
    device: str
    fits: bool
    headroom_gb: float
    gpu_layers: int | None
    bandwidth_gbs: float
    tok_s_low: float
    tok_s_high: float
    tok_s_empty_low: float
    tok_s_empty_high: float
    accuracy_label: str
    drafter: ModelSpec | None
    spec_decoding: bool
    notes: list[str] = field(default_factory=list)

    @property
    def quant_tag(self) -> str:
        return QUANT_TAGS[self.bits]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["model"] = self.model.name
        data["drafter"] = self.drafter.name if self.drafter else None
        data["quant_tag"] = self.quant_tag
        return data


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def footprint_bytes(model: ModelSpec, bits: int, context: int, kv_bits: int = 16, concurrency: int = 1
                    ) -> tuple[float, float, float, float]:
    """(weights, kv, overhead, total) in bytes for one configuration."""
    weights = weights_bytes(model, bits)
    kv = kv_bytes_per_token(model, kv_bits) * context * concurrency
    overhead = RUNTIME_OVERHEAD_GB * GB + COMPUTE_BUFFER_FACTOR * (weights + kv)
    return weights, kv, overhead, weights + kv + overhead


def bytes_per_token(model: ModelSpec, bits: int, context_tokens: int, kv_bits: int = 16) -> float:
    """Bytes streamed to decode one token when ``context_tokens`` are already in the KV cache."""
    return active_weights_bytes(model, bits) + kv_bytes_per_token(model, kv_bits) * context_tokens


def predicted_tok_s(bandwidth_gbs: float, bytes_per_tok: float,
                    efficiency: tuple[float, float] = EFFICIENCY_BAND) -> tuple[float, float]:
    """Bandwidth-bound decode speed range: ``bandwidth / bytes_per_token`` scaled by the efficiency band."""
    if bytes_per_tok <= 0:
        raise ValueError("bytes_per_token must be positive")
    raw = bandwidth_gbs * GB / bytes_per_tok
    return raw * efficiency[0], raw * efficiency[1]


def accuracy_label(model: ModelSpec, bits: int) -> str:
    """Qualitative fidelity for agent workloads (structured tool calls), from bits + QAT."""
    if bits >= 16:
        return "reference (fp16)"
    if bits == 8:
        return "near-lossless (8-bit)"
    if model.qat:
        return "agent-safe (4-bit QAT)"
    if model.total_params < 4e9 or model.is_moe:
        return "risky for tool calls (4-bit, no QAT)"
    return "chat-ok; verify tool calls (4-bit, no QAT)"


def place(footprint_gb: float, model: ModelSpec, budget: MemoryBudget) -> Placement:
    """Decide where the configuration lives and which bandwidth bounds its decode speed."""
    if budget.unified:
        capacity = budget.vram_gb or 0.0
        fits = footprint_gb <= capacity
        return Placement("gpu (unified)" if fits else "none", fits, capacity - footprint_gb,
                         model.layers if fits else None, budget.vram_bandwidth_gbs or budget.ram_bandwidth_gbs)
    if budget.vram_gb is None:
        fits = footprint_gb <= budget.ram_gb
        return Placement("cpu" if fits else "none", fits, budget.ram_gb - footprint_gb, 0 if fits else None,
                         budget.ram_bandwidth_gbs)
    if footprint_gb <= budget.vram_gb:
        notes = []
        bandwidth = budget.vram_bandwidth_gbs
        if bandwidth is None:
            bandwidth = budget.ram_bandwidth_gbs
            notes.append("VRAM bandwidth unknown; speed uses measured RAM bandwidth as a lower bound")
        return Placement("gpu", True, budget.vram_gb - footprint_gb, model.layers, bandwidth, notes)
    total = budget.vram_gb + budget.ram_gb
    if footprint_gb <= total:
        gpu_fraction = budget.vram_gb / footprint_gb
        gpu_layers = int(math.floor(gpu_fraction * model.layers))
        gpu_bw = budget.vram_bandwidth_gbs or budget.ram_bandwidth_gbs
        effective = 1.0 / (gpu_fraction / gpu_bw + (1.0 - gpu_fraction) / budget.ram_bandwidth_gbs)
        note = (f"partial offload: ~{gpu_layers}/{model.layers} layers on GPU, "
                f"{1 - gpu_fraction:.0%} of each token streams from RAM")
        return Placement("gpu+cpu", True, total - footprint_gb, gpu_layers, effective, [note])
    return Placement("none", False, total - footprint_gb, None, budget.ram_bandwidth_gbs)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(model: ModelSpec, bits: int, context: int, budget: MemoryBudget, kv_bits: int = 16,
             concurrency: int = 1, catalog: Iterable[ModelSpec] = CATALOG) -> FitResult:
    """Full assessment of one configuration against a memory budget."""
    weights, kv, overhead, total = footprint_bytes(model, bits, context, kv_bits, concurrency)
    placement = place(total / GB, model, budget)
    notes = list(placement.notes)

    low, high = predicted_tok_s(placement.bandwidth_gbs, bytes_per_token(model, bits, context, kv_bits), budget.efficiency)
    empty_low, empty_high = predicted_tok_s(placement.bandwidth_gbs, bytes_per_token(model, bits, 0, kv_bits), budget.efficiency)
    if model.is_moe:
        notes.append("MoE: all experts resident (footprint uses total params), speed uses active params")
    if context > model.max_context:
        notes.append(f"context {context} exceeds the model's trained window ({model.max_context})")
    if concurrency > 1:
        notes.append(f"{concurrency} parallel slots: KV cache is {concurrency}x, each request keeps {context} tokens")

    drafter = find_drafter(model, catalog)
    spec_ok = False
    if drafter is not None and placement.fits:
        extra_gb = weights_bytes(drafter, DRAFTER_BITS) / GB
        spec_ok = placement.headroom_gb >= extra_gb
        if spec_ok:
            notes.append(f"speculative decoding possible with {drafter.name} (+{extra_gb:.1f} GB)")
        else:
            notes.append(f"drafter {drafter.name} would need {extra_gb:.1f} GB more than is left")

    return FitResult(
        model=model, bits=bits, context=context, concurrency=concurrency, kv_bits=kv_bits,
        weights_gb=weights / GB, kv_gb=kv / GB, overhead_gb=overhead / GB, footprint_gb=total / GB,
        device=placement.device, fits=placement.fits, headroom_gb=placement.headroom_gb,
        gpu_layers=placement.gpu_layers, bandwidth_gbs=placement.bandwidth_gbs,
        tok_s_low=low, tok_s_high=high, tok_s_empty_low=empty_low, tok_s_empty_high=empty_high,
        accuracy_label=accuracy_label(model, bits), drafter=drafter, spec_decoding=spec_ok, notes=notes,
    )


def evaluate_all(budget: MemoryBudget, contexts: Iterable[int] = (8192, 32768, 131072),
                 bits_options: Iterable[int] = (4, 8, 16), kv_bits: int = 16, concurrency: int = 1,
                 catalog: Iterable[ModelSpec] = CATALOG) -> list[FitResult]:
    """Every target model x available bit width x context, in catalog order."""
    catalog = list(catalog)
    results: list[FitResult] = []
    for model in targets(catalog):
        for bits in bits_options:
            if bits not in model.bits_available:
                continue
            for context in contexts:
                if context > model.max_context:
                    continue
                results.append(evaluate(model, bits, context, budget, kv_bits, concurrency, catalog))
    return results
