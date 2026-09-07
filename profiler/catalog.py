"""A small catalog of generic open-model shapes and the two formulas everything else builds on.

The entries are *size classes*, not claims about any specific released model:
a "dense-8b" is what an 8-billion-parameter dense transformer typically looks like
(32 layers, 8 KV heads of 128 dims), a "moe-35b-a3b" is a mixture-of-experts model
with 35B total parameters of which about 3B are active per token, and so on. Real
checkpoints differ in details; add or edit entries with the real layer/head counts
from the model card when you profile a specific one.

* :func:`weights_bytes` - bytes needed to hold the weights at a given bit width
  (MoE models need **all** experts resident, so this uses total parameters).
* :func:`kv_bytes_per_token` - bytes of KV cache per token of context
  (``2 * layers * kv_heads * head_dim * bytes_per_value``); this is what a 20-30 turn
  agent loop keeps growing while the weights stay the same size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

GIB = 1024**3
GB = 1e9

# Effective bits per weight including quantisation scales/zero points and the tensors
# that stay at higher precision (embeddings, norms). Q4_K_M-style 4-bit files are ~4.85 bpw,
# Q8_0 ~8.5 bpw, fp16/bf16 exactly 16.
EFFECTIVE_BITS: dict[int, float] = {4: 4.85, 8: 8.5, 16: 16.0}
QUANT_TAGS: dict[int, str] = {4: "Q4_K_M", 8: "Q8_0", 16: "F16"}


@dataclass(frozen=True)
class ModelSpec:
    """Shape of one model size class."""

    name: str
    family: str  # models in the same family share a tokenizer, so they can pair for speculative decoding
    total_params: float
    active_params: float
    layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    max_context: int
    qat: bool  # a quantisation-aware-trained low-bit variant exists
    bits_available: tuple[int, ...] = (4, 8, 16)
    role: str = "target"  # "target" or "draft" (only useful as a speculative-decoding drafter)
    notes: str = ""

    @property
    def is_moe(self) -> bool:
        return self.active_params < self.total_params

    @property
    def label(self) -> str:
        return f"{self.name} ({'MoE' if self.is_moe else 'dense'})"


def _dense(name: str, family: str, params: float, layers: int, hidden: int, heads: int, kv_heads: int,
           head_dim: int, max_context: int, qat: bool, role: str = "target", notes: str = "") -> ModelSpec:
    return ModelSpec(name, family, params, params, layers, hidden, heads, kv_heads, head_dim, max_context, qat,
                     (4, 8, 16), role, notes)


CATALOG: list[ModelSpec] = [
    _dense("draft-0.5b", "alpha", 0.5e9, 24, 896, 14, 2, 64, 32_768, False, role="draft",
           notes="Tiny drafter for speculative decoding; not a target for agent work."),
    _dense("draft-1b", "beta", 1.0e9, 16, 2048, 32, 8, 64, 131_072, False, role="draft",
           notes="Small drafter for the beta family."),
    _dense("dense-2b", "alpha", 2.0e9, 26, 2048, 16, 4, 128, 32_768, True,
           notes="Small dense model; QAT 4-bit variant available. Fine for simple tool routing."),
    _dense("dense-4b", "beta", 4.0e9, 36, 2560, 32, 8, 128, 131_072, True,
           notes="Small dense model with a QAT 4-bit variant; good agent floor on 8 GB machines."),
    _dense("dense-8b", "alpha", 8.0e9, 32, 4096, 32, 8, 128, 131_072, False,
           notes="The classic 8B dense shape (32 layers, GQA with 8 KV heads)."),
    _dense("dense-14b", "alpha", 14.0e9, 40, 5120, 40, 8, 128, 131_072, False,
           notes="Mid-size dense model; needs ~9 GB at 4-bit before any context."),
    ModelSpec("moe-35b-a3b", "gamma", 35.0e9, 3.0e9, 48, 2048, 32, 4, 128, 131_072, False, (4, 8, 16), "target",
              "Mixture of experts: 35B total, ~3B active. Decodes like a 3B model but must hold all 35B."),
    _dense("dense-32b", "alpha", 32.0e9, 64, 5120, 40, 8, 128, 131_072, False,
           notes="Large dense model; strong tool use at 8-bit, ~19 GB at 4-bit."),
    _dense("dense-70b", "beta", 70.0e9, 80, 8192, 64, 8, 128, 131_072, False,
           notes="Flagship dense size class; 4-bit needs ~42 GB before context."),
    ModelSpec("moe-120b-a5b", "gamma", 120.0e9, 5.0e9, 36, 2880, 64, 8, 64, 131_072, True, (4, 8, 16), "target",
              "Large MoE (120B total, ~5B active) shipped with native 4-bit expert weights."),
]


def get_model(name: str, catalog: Iterable[ModelSpec] = CATALOG) -> ModelSpec:
    for spec in catalog:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown model {name!r}")


def targets(catalog: Iterable[ModelSpec] = CATALOG) -> list[ModelSpec]:
    return [m for m in catalog if m.role == "target"]


def weights_bytes(model: ModelSpec, bits: int) -> float:
    """Bytes to hold every weight (all experts for MoE) at ``bits`` per parameter."""
    if bits not in EFFECTIVE_BITS:
        raise ValueError(f"unsupported bit width {bits}; choose from {sorted(EFFECTIVE_BITS)}")
    return model.total_params * EFFECTIVE_BITS[bits] / 8.0


def active_weights_bytes(model: ModelSpec, bits: int) -> float:
    """Bytes read per decoded token for the weights: only the active parameters stream through."""
    return model.active_params * EFFECTIVE_BITS[bits] / 8.0


def kv_bytes_per_token(model: ModelSpec, kv_bits: int = 16) -> float:
    """KV-cache bytes per token: K and V for every layer and KV head at ``kv_bits`` precision."""
    if kv_bits not in (8, 16):
        raise ValueError("kv_bits must be 8 (q8_0 cache) or 16 (f16 cache)")
    return 2 * model.layers * model.n_kv_heads * model.head_dim * (kv_bits / 8.0)


def find_drafter(model: ModelSpec, catalog: Iterable[ModelSpec] = CATALOG, max_ratio: float = 0.2) -> ModelSpec | None:
    """Largest drafter in the same family that is at most ``max_ratio`` of the target's active size."""
    candidates = [
        m for m in catalog
        if m.role == "draft" and m.family == model.family and m.name != model.name
        and m.total_params <= model.active_params * max_ratio
    ]
    return max(candidates, key=lambda m: m.total_params) if candidates else None


def describe(catalog: Iterable[ModelSpec] = CATALOG) -> str:
    """Human-readable table of the catalog with 4-bit weight size and KV per token."""
    lines = [f"{'model':<14} {'family':<6} {'total':>7} {'active':>7} {'layers':>6} {'kv':>3} {'w@4bit':>8} {'KV/tok':>8} qat drafter"]
    for m in catalog:
        drafter = find_drafter(m, catalog)
        lines.append(
            f"{m.name:<14} {m.family:<6} {m.total_params/1e9:>6.1f}B {m.active_params/1e9:>6.1f}B {m.layers:>6} "
            f"{m.n_kv_heads:>3} {weights_bytes(m, 4)/GB:>7.1f}G {kv_bytes_per_token(m)/1024:>6.0f}KB "
            f"{'yes' if m.qat else 'no ':<3} {drafter.name if drafter else '-'}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
