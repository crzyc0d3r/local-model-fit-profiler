"""Fit math: footprints, the three headline cases, the bandwidth-bound speed formula, placement."""
from __future__ import annotations

import pytest

from profiler.catalog import GB, get_model, kv_bytes_per_token, weights_bytes
from profiler.fit import (
    EFFICIENCY_BAND,
    MemoryBudget,
    accuracy_label,
    bytes_per_token,
    evaluate,
    evaluate_all,
    footprint_bytes,
    place,
    predicted_tok_s,
)
from profiler.hardware import GpuInfo, HardwareProfile


def budget_ram(gb: float, bandwidth: float = 50.0) -> MemoryBudget:
    return MemoryBudget(ram_gb=gb, ram_bandwidth_gbs=bandwidth)


def budget_gpu(vram_gb: float, ram_gb: float = 0.0, gpu_bw: float = 900.0, ram_bw: float = 50.0) -> MemoryBudget:
    return MemoryBudget(ram_gb=ram_gb, ram_bandwidth_gbs=ram_bw, vram_gb=vram_gb, vram_bandwidth_gbs=gpu_bw)


def test_2b_model_at_4bit_is_one_to_two_gb() -> None:
    model = get_model("dense-2b")
    gb = weights_bytes(model, 4) / GB
    assert 1.0 <= gb <= 2.0
    fit = evaluate(model, 4, 8192, budget_ram(8.0))
    assert fit.fits and 1.5 <= fit.footprint_gb <= 3.5


def test_35b_moe_at_4bit_does_not_fit_16gb() -> None:
    model = get_model("moe-35b-a3b")
    assert model.is_moe
    assert weights_bytes(model, 4) / GB > 16  # all experts must be resident: total params count
    for budget in (budget_ram(16.0), budget_gpu(16.0)):
        fit = evaluate(model, 4, 8192, budget)
        assert not fit.fits
        assert fit.device == "none"
        assert fit.headroom_gb < 0


def test_35b_moe_at_8bit_fits_64gb_with_room() -> None:
    model = get_model("moe-35b-a3b")
    fit = evaluate(model, 8, 32768, budget_ram(64.0))
    assert fit.fits
    assert fit.footprint_gb < 50
    assert fit.headroom_gb > 10
    assert any("MoE" in note for note in fit.notes)


def test_footprint_components_add_up_and_kv_scales() -> None:
    model = get_model("dense-8b")
    w, kv, overhead, total = footprint_bytes(model, 4, 32768)
    assert total == pytest.approx(w + kv + overhead)
    assert kv == pytest.approx(kv_bytes_per_token(model) * 32768)
    # KV per token: 2 * layers * kv_heads * head_dim * 2 bytes = 2*32*8*128*2 = 131072
    assert kv_bytes_per_token(model) == 131072
    assert kv_bytes_per_token(model, kv_bits=8) == 65536
    _, kv_4slots, _, _ = footprint_bytes(model, 4, 32768, concurrency=4)
    assert kv_4slots == pytest.approx(4 * kv)
    # a 128k context on an 8B model costs more memory than the 4-bit weights themselves
    _, kv_128k, _, _ = footprint_bytes(model, 4, 131072)
    assert kv_128k > w


def test_speed_formula_is_bandwidth_over_bytes_per_token() -> None:
    low, high = predicted_tok_s(100.0, 1.0 * GB)
    assert (low, high) == pytest.approx((50.0, 80.0))
    assert EFFICIENCY_BAND == (0.5, 0.8)
    model = get_model("dense-8b")
    empty = bytes_per_token(model, 4, 0)
    full = bytes_per_token(model, 4, 32768)
    assert empty == pytest.approx(8e9 * 4.85 / 8)
    assert full == pytest.approx(empty + 131072 * 32768)
    with pytest.raises(ValueError):
        predicted_tok_s(100.0, 0)


def test_moe_speed_uses_active_params_but_memory_uses_total() -> None:
    moe = get_model("moe-35b-a3b")
    dense = get_model("dense-32b")
    budget = budget_ram(96.0, bandwidth=100.0)
    moe_fit = evaluate(moe, 4, 8192, budget)
    dense_fit = evaluate(dense, 4, 8192, budget)
    assert moe_fit.footprint_gb > 20 and dense_fit.footprint_gb > 20
    assert moe_fit.tok_s_low > 5 * dense_fit.tok_s_low  # 3B active vs 32B active


def test_speed_drops_as_context_fills() -> None:
    model = get_model("dense-8b")
    fit = evaluate(model, 4, 131072, budget_gpu(48.0))
    assert fit.tok_s_empty_low > fit.tok_s_low
    assert fit.tok_s_empty_high > fit.tok_s_high


def test_placement_partial_offload_and_cpu_only() -> None:
    model = get_model("dense-32b")  # ~19.4 GB at 4-bit
    fit = evaluate(model, 4, 8192, budget_gpu(16.0, ram_gb=32.0, gpu_bw=1000.0, ram_bw=50.0))
    assert fit.fits and fit.device == "gpu+cpu"
    assert 0 < fit.gpu_layers < model.layers
    assert 50.0 < fit.bandwidth_gbs < 1000.0
    cpu_only = evaluate(model, 4, 8192, budget_ram(32.0))
    assert cpu_only.device == "cpu" and cpu_only.gpu_layers == 0
    on_gpu = evaluate(model, 4, 8192, budget_gpu(24.0))
    assert on_gpu.device == "gpu" and on_gpu.gpu_layers == model.layers


def test_unified_memory_budget_from_profile() -> None:
    profile = HardwareProfile("Darwin", "Apple M2 Max", 12, 64.0, 50.0, unified_memory=True,
                              unified_gpu_share=0.75, measured_bandwidth_gbs=300.0)
    budget = MemoryBudget.from_profile(profile)
    assert budget.unified and budget.vram_gb == pytest.approx(48.0 * 0.9)
    assert budget.vram_bandwidth_gbs == 300.0
    fit = evaluate(get_model("dense-32b"), 4, 32768, budget)
    assert fit.fits and fit.device == "gpu (unified)"


def test_discrete_gpu_budget_from_profile_uses_theoretical_bandwidth() -> None:
    gpu = GpuInfo("NVIDIA GeForce RTX 4090", 24.0, 23.0, 1008.0)
    profile = HardwareProfile("Linux", "cpu", 16, 64.0, 60.0, gpus=[gpu], measured_bandwidth_gbs=55.0)
    budget = MemoryBudget.from_profile(profile)
    assert budget.vram_gb == pytest.approx(24.0 * 0.92)
    assert budget.vram_bandwidth_gbs == 1008.0
    unknown = MemoryBudget.from_profile(HardwareProfile("Linux", "cpu", 16, 64.0, 60.0,
                                                        gpus=[GpuInfo("Mystery GPU", 24.0)],
                                                        measured_bandwidth_gbs=55.0))
    fit = evaluate(get_model("dense-8b"), 4, 8192, unknown)
    assert fit.device == "gpu" and fit.bandwidth_gbs == 55.0
    assert any("lower bound" in note for note in fit.notes)


def test_accuracy_labels() -> None:
    assert accuracy_label(get_model("dense-8b"), 16).startswith("reference")
    assert accuracy_label(get_model("dense-8b"), 8).startswith("near-lossless")
    assert accuracy_label(get_model("dense-4b"), 4).startswith("agent-safe")
    assert accuracy_label(get_model("dense-8b"), 4).startswith("chat-ok")
    assert accuracy_label(get_model("moe-35b-a3b"), 4).startswith("risky")


def test_speculative_decoding_pairing_depends_on_headroom() -> None:
    model = get_model("dense-8b")
    roomy = evaluate(model, 4, 8192, budget_gpu(24.0))
    assert roomy.drafter is not None and roomy.drafter.name == "draft-0.5b" and roomy.spec_decoding
    tight = evaluate(model, 4, 8192, budget_gpu(7.5))
    assert tight.fits and not tight.spec_decoding
    assert evaluate(get_model("moe-35b-a3b"), 8, 8192, budget_ram(64.0)).drafter is None


def test_evaluate_all_covers_targets_bits_and_contexts() -> None:
    fits = evaluate_all(budget_ram(64.0), contexts=(8192, 32768), bits_options=(4, 8))
    assert all(f.model.role == "target" for f in fits)
    assert {f.bits for f in fits} == {4, 8}
    assert {f.context for f in fits} == {8192, 32768}
    assert len(fits) == 8 * 2 * 2
    assert place(1.0, get_model("dense-2b"), budget_ram(4.0)).fits
