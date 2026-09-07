"""``python -m profiler``: profile this machine, evaluate the catalog, print recommendations.

Everything is an estimate. The numbers that matter most - available memory and the
measured memory bandwidth - are real; the model shapes are generic size classes and
the efficiency band is a heuristic. Use the output to shortlist, then measure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from profiler.catalog import CATALOG, describe
from profiler.fit import MemoryBudget, evaluate_all
from profiler.hardware import HardwareProfile, format_profile, profile_hardware
from profiler.harness_config import write_config
from profiler.recommend import buckets, format_buckets, rank

DEFAULT_CONTEXTS = [8192, 32768, 131072]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m profiler",
        description="Profile this machine and recommend local LLM configurations for agent workloads.",
    )
    parser.add_argument("--slider", type=float, default=0.5, help="0 = fastest ... 1 = smartest (default 0.5)")
    parser.add_argument("--contexts", type=int, nargs="+", default=DEFAULT_CONTEXTS, help="per-request context sizes")
    parser.add_argument("--concurrency", type=int, default=1, help="parallel requests; multiplies the KV cache")
    parser.add_argument("--kv-bits", type=int, choices=[8, 16], default=16, help="KV cache precision")
    parser.add_argument("--top", type=int, default=5, help="rows per bucket")
    parser.add_argument("--min-tok-s", type=float, default=3.0,
                        help="drop configs whose low estimate is slower than this (default 3; 0 disables)")
    parser.add_argument("--min-context", type=int, default=0, help="drop configs with a smaller context")
    parser.add_argument("--all", action="store_true", help="do not de-duplicate buckets per model")
    parser.add_argument("--json", action="store_true", help="emit one JSON document instead of text")
    parser.add_argument("--write-config", type=Path, metavar="DIR", help="write Modelfile + llama-server.sh for the top pick")
    parser.add_argument("--catalog", action="store_true", help="print the model catalog and exit")
    bench = parser.add_argument_group("benchmark and what-if overrides")
    bench.add_argument("--no-benchmark", action="store_true", help="skip the bandwidth / decode-proxy benchmarks")
    bench.add_argument("--ram-gb", type=float, help="pretend this much RAM is available")
    bench.add_argument("--vram-gb", type=float, help="pretend a discrete GPU with this much VRAM exists")
    bench.add_argument("--bandwidth-gbs", type=float, help="override the measured RAM bandwidth")
    bench.add_argument("--gpu-bandwidth-gbs", type=float, help="override / supply the GPU memory bandwidth")
    bench.add_argument("--theoretical-bandwidth", type=float, help="spec-sheet bandwidth to compare against")
    return parser


def apply_overrides(profile: HardwareProfile, budget: MemoryBudget, args: argparse.Namespace) -> MemoryBudget:
    """What-if knobs: replace parts of the detected budget without touching detection code."""
    if args.ram_gb is not None:
        budget.ram_gb = args.ram_gb * 0.9
    if args.bandwidth_gbs is not None:
        budget.ram_bandwidth_gbs = args.bandwidth_gbs
        if budget.unified:
            budget.vram_bandwidth_gbs = args.bandwidth_gbs
    if args.vram_gb is not None:
        budget.vram_gb = args.vram_gb * 0.92
        budget.unified = False
    if args.gpu_bandwidth_gbs is not None:
        budget.vram_bandwidth_gbs = args.gpu_bandwidth_gbs
    if args.theoretical_bandwidth is not None:
        profile.theoretical_bandwidth_gbs = args.theoretical_bandwidth
        profile.theoretical_source = "command line"
    return budget


def format_budget(budget: MemoryBudget) -> str:
    parts = [f"usable RAM {budget.ram_gb:.1f} GB @ {budget.ram_bandwidth_gbs:.0f} GB/s"]
    if budget.unified:
        parts = [f"unified pool for the GPU {budget.vram_gb:.1f} GB @ {budget.vram_bandwidth_gbs:.0f} GB/s"]
    elif budget.vram_gb is not None:
        bw = f"{budget.vram_bandwidth_gbs:.0f} GB/s" if budget.vram_bandwidth_gbs else "bandwidth unknown"
        parts.append(f"usable VRAM {budget.vram_gb:.1f} GB @ {bw}")
    return "budget   : " + "; ".join(parts) + f"; efficiency band {budget.efficiency[0]:.1f}-{budget.efficiency[1]:.1f}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.catalog:
        print(describe(CATALOG))
        return 0

    profile = profile_hardware(run_benchmarks=not args.no_benchmark)
    budget = apply_overrides(profile, MemoryBudget.from_profile(profile), args)
    fits = evaluate_all(budget, args.contexts, kv_bits=args.kv_bits, concurrency=args.concurrency)
    groups = buckets(fits, args.slider, args.top, args.min_tok_s, args.min_context, dedupe=not args.all)
    ranked = rank(fits, args.slider, args.min_tok_s, args.min_context)
    top = ranked[0].fit if ranked else None

    written: list[Path] = []
    if args.write_config and top is not None:
        written = write_config(args.write_config, top, profile.cpu_count, fits)

    if args.json:
        payload = {
            "hardware": profile.to_dict(),
            "budget": {**budget.__dict__, "capacity_gb": budget.capacity_gb},
            "slider": args.slider,
            "buckets": {name: [{"score": r.score, "quality": r.quality, "speed": r.speed, **r.fit.to_dict()}
                               for r in items] for name, items in groups.items()},
            "candidates": [f.to_dict() for f in fits],
            "written": [str(p) for p in written],
        }
        json.dump(payload, sys.stdout, indent=2)
        print()
        return 0

    print(format_profile(profile))
    if profile.measured_bandwidth_gbs is None and args.bandwidth_gbs is None:
        print(f"bandwidth: not measured (--no-benchmark); assuming {budget.ram_bandwidth_gbs:.0f} GB/s, "
              "pass --bandwidth-gbs to set it")
    print(format_budget(budget))
    fitting = sum(1 for f in fits if f.fits)
    print(f"evaluated: {len(fits)} configurations ({fitting} fit) over contexts {args.contexts}, "
          f"concurrency {args.concurrency}, KV {args.kv_bits}-bit")
    print()
    print(format_buckets(groups, args.slider))
    if top is not None:
        print()
        print(f"top pick at slider {args.slider:.2f}: {top.model.name} {top.quant_tag} @ {top.context} tokens "
              f"({top.footprint_gb:.1f} GB, {top.tok_s_low:.0f}-{top.tok_s_high:.0f} tok/s, {top.accuracy_label})")
        for note in top.notes:
            print(f"  note: {note}")
    if written:
        print("wrote: " + ", ".join(str(p) for p in written))
    print()
    print("All speeds are bandwidth-bound estimates at the stated context; measure before you commit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
