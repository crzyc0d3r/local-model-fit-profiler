"""Ranking buckets, the slider, harness config rendering, hardware helpers, and the CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from profiler.__main__ import main
from profiler.catalog import CATALOG, describe, find_drafter, get_model
from profiler.fit import MemoryBudget, evaluate, evaluate_all
from profiler.hardware import (
    decode_proxy,
    detect_memory,
    lookup_theoretical_bandwidth,
    measure_bandwidth,
    parse_nvidia_smi,
)
from profiler.harness_config import render_llama_server, render_modelfile, write_config
from profiler.recommend import buckets, format_buckets, quality_score, rank, speed_score

WORKSTATION = MemoryBudget(ram_gb=57.6, ram_bandwidth_gbs=60.0, vram_gb=22.0, vram_bandwidth_gbs=1000.0)


@pytest.fixture(scope="module")
def fits():
    return evaluate_all(WORKSTATION, contexts=(8192, 32768, 131072))


def test_slider_extremes_order_by_speed_and_quality(fits) -> None:
    fastest = rank(fits, 0.0)
    smartest = rank(fits, 1.0)
    assert fastest and smartest
    speeds = [speed_score(r.fit) for r in fastest]
    qualities = [quality_score(r.fit) for r in smartest]
    assert speeds == sorted(speeds, reverse=True)
    assert qualities == sorted(qualities, reverse=True)
    assert fastest[0].fit.tok_s_high >= max(f.tok_s_high for f in fits if f.fits) - 1e-9
    assert fastest[0].fit.model.name != smartest[0].fit.model.name
    with pytest.raises(ValueError):
        rank(fits, 1.5)


def test_buckets_are_deduplicated_and_filtered(fits) -> None:
    groups = buckets(fits, slider=0.5, top=4, min_tok_s=3.0)
    assert list(groups) == ["fastest", "balanced", "smartest"]
    for items in groups.values():
        names = [r.fit.model.name for r in items]
        assert len(names) == len(set(names)) and len(items) <= 4
        assert all(r.fit.fits and r.fit.tok_s_low >= 3.0 for r in items)
    text = format_buckets(groups, 0.5)
    assert "== fastest (slider 0.0) ==" in text and "== smartest (slider 1.0) ==" in text
    assert "(nothing fits" in format_buckets(buckets(fits, 0.5, 3, min_tok_s=1e9), 0.5)


def test_quality_prefers_higher_precision_and_bigger_models() -> None:
    q4 = evaluate(get_model("dense-8b"), 4, 8192, WORKSTATION)
    q8 = evaluate(get_model("dense-8b"), 8, 8192, WORKSTATION)
    big = evaluate(get_model("dense-32b"), 8, 8192, WORKSTATION)
    assert quality_score(q8) > quality_score(q4)
    assert quality_score(big) > quality_score(q8)
    assert speed_score(q4) > speed_score(q8) > speed_score(big)


def test_modelfile_and_llama_server_with_drafter() -> None:
    fit = evaluate(get_model("dense-8b"), 4, 32768, WORKSTATION)
    assert fit.spec_decoding
    modelfile = render_modelfile(fit, threads=8)
    assert "PARAMETER num_ctx 32768" in modelfile
    assert "PARAMETER num_gpu 99" in modelfile
    assert "PARAMETER num_thread 8" in modelfile
    assert "FROM ./dense-8b-Q4_K_M.gguf" in modelfile
    script = render_llama_server(fit, threads=8)
    assert "--ctx-size 32768" in script and "--parallel 1" in script
    assert "-ngl 32" in script
    assert "--model-draft ./draft-0.5b-Q8_0.gguf" in script and "--draft-max 16" in script
    assert "--jinja" in script


def test_llama_server_without_drafter_partial_offload_and_kv8() -> None:
    fit = evaluate(get_model("moe-35b-a3b"), 4, 16384, WORKSTATION, kv_bits=8, concurrency=2)
    assert fit.device == "gpu+cpu" and fit.drafter is None
    script = render_llama_server(fit, threads=4)
    assert "--model-draft" not in script
    assert "--ctx-size 32768" in script and "--parallel 2" in script
    assert f"-ngl {fit.gpu_layers}" in script and 0 < fit.gpu_layers < 48
    assert "--cache-type-k q8_0" in script
    assert f"PARAMETER num_gpu {fit.gpu_layers}" in render_modelfile(fit, threads=4)


def test_write_config_creates_files(tmp_path: Path) -> None:
    fit = evaluate(get_model("dense-4b"), 4, 8192, WORKSTATION)
    paths = write_config(tmp_path / "cfg", fit, threads=6, all_fits=[fit])
    assert [p.name for p in paths] == ["Modelfile", "llama-server.sh", "recommendation.json"]
    payload = json.loads((tmp_path / "cfg" / "recommendation.json").read_text())
    assert payload["recommended"]["model"] == "dense-4b" and payload["threads"] == 6
    assert len(payload["candidates"]) == 1


def test_catalog_consistency_and_drafters() -> None:
    names = [m.name for m in CATALOG]
    assert len(names) == len(set(names))
    for model in CATALOG:
        assert model.active_params <= model.total_params
        assert model.n_kv_heads <= model.n_heads and model.layers > 0
    assert find_drafter(get_model("dense-8b")).name == "draft-0.5b"
    assert find_drafter(get_model("dense-70b")).name == "draft-1b"
    assert find_drafter(get_model("dense-2b")) is None  # 0.5B is not <= 20 % of 2B
    assert "moe-35b-a3b" in describe(CATALOG)


def test_hardware_helpers() -> None:
    total, available = detect_memory()
    assert total > 0 and 0 < available <= total
    result = measure_bandwidth(sizes_mb=(8, 16), repeats=2)
    assert result.best_gbs > 0 and set(result.per_size_gbs) == {8, 16}
    assert measure_bandwidth(sizes_mb=(64,), repeats=1, budget_gb=0.01).best_gbs == 0.0
    assert decode_proxy(total_mb=32, dim=1024, repeats=2) > 0
    gpus = parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564, 23000\nbad line\n")
    assert len(gpus) == 1 and gpus[0].vram_total_gb == pytest.approx(24564 * 1024**2 / 1e9)
    assert gpus[0].theoretical_bandwidth_gbs == 1008
    assert lookup_theoretical_bandwidth("Apple M2 Max") == 400
    assert lookup_theoretical_bandwidth("Apple M2") == 100  # longest-match wins, not the "M2 Max" entry
    assert lookup_theoretical_bandwidth("unknown") is None


def test_cli_json_with_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--no-benchmark", "--ram-gb", "16", "--bandwidth-gbs", "40", "--json", "--top", "2"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["buckets"]) == {"fastest", "balanced", "smartest"}
    assert payload["budget"]["ram_gb"] == pytest.approx(16 * 0.9)
    assert all(len(items) <= 2 for items in payload["buckets"].values())
    assert any(c["model"] == "dense-2b" and c["fits"] for c in payload["candidates"])
    assert main(["--catalog"]) == 0
