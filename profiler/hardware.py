"""Detect the machine and *measure* what matters for local LLM decode: memory and bandwidth.

Detection (all best-effort, nothing here needs root):

* CPU count and model name;
* total / available RAM via ``psutil`` when installed, else ``/proc/meminfo`` (Linux),
  ``sysctl hw.memsize`` (macOS) or ``GlobalMemoryStatusEx`` (Windows);
* NVIDIA GPUs via ``nvidia-smi`` when present (name, total and free VRAM);
* Apple Silicon unified memory via ``sysctl`` with the usual wired-limit heuristic
  for how much of it the GPU may use.

Measurement:

* :func:`measure_bandwidth` - a numpy copy benchmark (several sizes, best of N,
  read+write bytes counted like STREAM "copy") gives the memory bandwidth decode is
  bounded by on CPU / unified-memory machines;
* :func:`decode_proxy` - matrix-vector products sized like a decode step (a few
  hundred MB of float32 weights streamed once per "token") give an effective GB/s
  that is usually lower than the raw copy figure; the ratio is the machine's own
  "efficiency" for the bandwidth-bound speed formula in :mod:`profiler.fit`.

A small lookup table of theoretical bandwidths for common GPUs and Apple chips is
used to show "measured vs theoretical" and, for discrete GPUs (whose VRAM numpy
cannot touch), as the only bandwidth estimate available.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np

GB = 1e9

# Theoretical peak memory bandwidth in GB/s, matched by substring against the device name
# (longest match wins). Public spec-sheet numbers; edit freely.
THEORETICAL_BANDWIDTH_GBS: dict[str, float] = {
    "RTX 5090": 1792, "RTX 5080": 960, "RTX 5070 Ti": 896, "RTX 5070": 672, "RTX 5060 Ti": 448,
    "RTX 4090": 1008, "RTX 4080": 717, "RTX 4070 Ti": 504, "RTX 4070": 504, "RTX 4060 Ti": 288, "RTX 4060": 272,
    "RTX 3090": 936, "RTX 3080": 760, "RTX 3070": 448, "RTX 3060": 360,
    "H100": 3350, "A100": 1935, "L40": 864, "L4": 300, "A10": 600, "T4": 320,
    "M1 Ultra": 800, "M1 Max": 400, "M1 Pro": 200, "M1": 68,
    "M2 Ultra": 800, "M2 Max": 400, "M2 Pro": 200, "M2": 100,
    "M3 Ultra": 819, "M3 Max": 400, "M3 Pro": 150, "M3": 100,
    "M4 Max": 546, "M4 Pro": 273, "M4": 120,
}


def lookup_theoretical_bandwidth(device_name: str) -> float | None:
    """Best matching theoretical bandwidth for a GPU / Apple chip name, or None."""
    best: tuple[int, float] | None = None
    for key, value in THEORETICAL_BANDWIDTH_GBS.items():
        if key.lower() in device_name.lower() and (best is None or len(key) > best[0]):
            best = (len(key), value)
    return best[1] if best else None


@dataclass
class GpuInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float | None = None
    theoretical_bandwidth_gbs: float | None = None


@dataclass
class BandwidthResult:
    """Copy bandwidth per buffer size (GB/s, read+write) and the best of them."""

    best_gbs: float
    per_size_gbs: dict[int, float] = field(default_factory=dict)  # MB -> GB/s
    repeats: int = 0


@dataclass
class HardwareProfile:
    platform: str
    cpu_model: str
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    unified_memory: bool = False
    unified_gpu_share: float | None = None  # fraction of RAM the GPU may use (Apple)
    measured_bandwidth_gbs: float | None = None
    bandwidth_per_size: dict[int, float] = field(default_factory=dict)
    decode_proxy_gbs: float | None = None
    theoretical_bandwidth_gbs: float | None = None
    theoretical_source: str = ""

    @property
    def decode_efficiency(self) -> float | None:
        """Measured matvec throughput as a fraction of copy bandwidth (the machine's own efficiency)."""
        if self.measured_bandwidth_gbs and self.decode_proxy_gbs:
            return min(1.0, self.decode_proxy_gbs / self.measured_bandwidth_gbs)
        return None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["decode_efficiency"] = self.decode_efficiency
        return data


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def detect_cpu() -> tuple[str, int]:
    """(model name, logical core count)."""
    count = os.cpu_count() or 1
    system = platform.system()
    name = platform.processor() or ""
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    elif system == "Darwin":
        name = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or name).strip()
    return name or platform.machine() or "unknown", count


def _meminfo_linux() -> tuple[float, float] | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            values = {}
            for line in handle:
                key, _, rest = line.partition(":")
                values[key] = float(rest.split()[0]) * 1024  # kB -> bytes
    except (OSError, ValueError, IndexError):
        return None
    total = values.get("MemTotal")
    available = values.get("MemAvailable", values.get("MemFree"))
    return (total / GB, available / GB) if total and available else None


def _meminfo_darwin() -> tuple[float, float] | None:
    out = _run(["sysctl", "-n", "hw.memsize"])
    if not out:
        return None
    total = float(out.strip()) / GB
    return total, total * 0.7  # without psutil we cannot see "available"; assume ~70 % free


def _meminfo_windows() -> tuple[float, float] | None:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return None
    except (AttributeError, OSError):
        return None
    return status.ullTotalPhys / GB, status.ullAvailPhys / GB


def detect_memory() -> tuple[float, float]:
    """(total GB, available GB); psutil first, then platform fallbacks."""
    try:
        import psutil  # type: ignore

        mem = psutil.virtual_memory()
        return mem.total / GB, mem.available / GB
    except ImportError:
        pass
    system = platform.system()
    result = None
    if system == "Linux":
        result = _meminfo_linux()
    elif system == "Darwin":
        result = _meminfo_darwin()
    elif system == "Windows":
        result = _meminfo_windows()
    return result or (0.0, 0.0)


def parse_nvidia_smi(output: str) -> list[GpuInfo]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits``."""
    gpus: list[GpuInfo] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            total_mib, free_mib = float(parts[1]), float(parts[2])
        except ValueError:
            continue
        name = parts[0]
        gpus.append(GpuInfo(name, total_mib * 1024**2 / GB, free_mib * 1024**2 / GB, lookup_theoretical_bandwidth(name)))
    return gpus


def detect_nvidia() -> list[GpuInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], timeout=10)
    return parse_nvidia_smi(out) if out else []


def detect_apple_unified(total_ram_gb: float) -> tuple[bool, float | None, str]:
    """(is Apple Silicon, GPU-usable share of unified memory, chip name)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False, None, ""
    chip = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon").strip()
    # macOS lets the GPU wire roughly 2/3 of RAM on <= 36 GB machines and ~3/4 above
    # (tunable with `sudo sysctl iogpu.wired_limit_mb=...`).
    share = 0.75 if total_ram_gb > 36 else 0.67
    return True, share, chip


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def measure_bandwidth(sizes_mb: tuple[int, ...] = (64, 256, 512), repeats: int = 5,
                      budget_gb: float | None = None) -> BandwidthResult:
    """Copy bandwidth (GB/s, read+write) with numpy: best of ``repeats`` for each buffer size.

    Buffers larger than ``budget_gb`` (two of them are needed) are skipped so the
    benchmark never pushes a small machine into swap.
    """
    per_size: dict[int, float] = {}
    for size_mb in sizes_mb:
        nbytes = size_mb * 1024**2
        if budget_gb is not None and 2 * nbytes / GB > budget_gb:
            continue
        src = np.ones(nbytes // 8, dtype=np.float64)
        dst = np.empty_like(src)
        np.copyto(dst, src)  # warm up / fault pages in
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            np.copyto(dst, src)
            best = min(best, time.perf_counter() - start)
        per_size[size_mb] = 2 * nbytes / best / GB
        del src, dst
    if not per_size:
        return BandwidthResult(0.0, {}, repeats)
    return BandwidthResult(max(per_size.values()), per_size, repeats)


def decode_proxy(total_mb: int = 512, dim: int = 4096, repeats: int = 5) -> float:
    """Effective GB/s of a synthetic decode step: stream ``total_mb`` of float32 weights through matvecs.

    A decode step reads every active weight once to produce one token, so it looks
    like a chain of matrix-vector products over a working set far larger than any
    cache. ``dim x dim`` float32 matrices (64 MB at 4096) are cycled until ``total_mb``
    is covered; the best wall time over ``repeats`` gives bytes-per-second.
    """
    per_matrix = dim * dim * 4
    n_matrices = max(1, int(total_mb * 1024**2 // per_matrix))
    rng = np.random.default_rng(0)
    weights = [rng.standard_normal((dim, dim), dtype=np.float32) for _ in range(n_matrices)]
    x = rng.standard_normal(dim, dtype=np.float32)
    for w in weights:  # warm up
        x = np.tanh(w @ x)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for w in weights:
            x = w @ x
        x = x / (np.linalg.norm(x) + 1e-6)
        best = min(best, time.perf_counter() - start)
    return n_matrices * per_matrix / best / GB


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


def profile_hardware(run_benchmarks: bool = True, bench_sizes_mb: tuple[int, ...] = (64, 256, 512),
                     proxy_mb: int = 512) -> HardwareProfile:
    """Detect everything and (optionally) run the two benchmarks."""
    cpu_model, cpu_count = detect_cpu()
    total, available = detect_memory()
    gpus = detect_nvidia()
    unified, share, chip = detect_apple_unified(total)
    profile = HardwareProfile(
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_model=cpu_model,
        cpu_count=cpu_count,
        ram_total_gb=total,
        ram_available_gb=available,
        gpus=gpus,
        unified_memory=unified,
        unified_gpu_share=share,
    )
    if unified:
        profile.theoretical_bandwidth_gbs = lookup_theoretical_bandwidth(chip)
        profile.theoretical_source = chip
    elif gpus and gpus[0].theoretical_bandwidth_gbs:
        profile.theoretical_bandwidth_gbs = gpus[0].theoretical_bandwidth_gbs
        profile.theoretical_source = gpus[0].name
    if run_benchmarks:
        budget = max(0.25, available * 0.25) if available else 0.5
        bandwidth = measure_bandwidth(bench_sizes_mb, budget_gb=budget)
        profile.measured_bandwidth_gbs = bandwidth.best_gbs
        profile.bandwidth_per_size = bandwidth.per_size_gbs
        proxy_budget_mb = int(min(proxy_mb, max(64, budget * 1024 / 2)))
        profile.decode_proxy_gbs = decode_proxy(total_mb=proxy_budget_mb)
    return profile


def format_profile(profile: HardwareProfile) -> str:
    lines = [
        f"platform : {profile.platform}",
        f"cpu      : {profile.cpu_model} ({profile.cpu_count} logical cores)",
        f"ram      : {profile.ram_total_gb:.1f} GB total, {profile.ram_available_gb:.1f} GB available",
    ]
    for gpu in profile.gpus:
        theo = f", theoretical {gpu.theoretical_bandwidth_gbs:.0f} GB/s" if gpu.theoretical_bandwidth_gbs else ""
        free = f", {gpu.vram_free_gb:.1f} GB free" if gpu.vram_free_gb is not None else ""
        lines.append(f"gpu      : {gpu.name}: {gpu.vram_total_gb:.1f} GB VRAM{free}{theo}")
    if profile.unified_memory:
        lines.append(f"unified  : Apple Silicon, GPU may use ~{profile.unified_gpu_share:.0%} of RAM")
    if profile.measured_bandwidth_gbs:
        sizes = ", ".join(f"{mb} MB: {gbs:.1f}" for mb, gbs in profile.bandwidth_per_size.items())
        lines.append(f"bandwidth: measured copy {profile.measured_bandwidth_gbs:.1f} GB/s (best of sizes; {sizes})")
    if profile.decode_proxy_gbs:
        eff = f" -> efficiency {profile.decode_efficiency:.2f}" if profile.decode_efficiency else ""
        lines.append(f"decode   : matvec proxy {profile.decode_proxy_gbs:.1f} GB/s{eff}")
    if profile.theoretical_bandwidth_gbs:
        lines.append(f"theory   : {profile.theoretical_bandwidth_gbs:.0f} GB/s for {profile.theoretical_source} (spec sheet)")
    else:
        lines.append("theory   : unknown for this memory (pass --theoretical-bandwidth to compare)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect hardware and measure memory bandwidth.")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true", help="skip the copy / matvec benchmarks")
    args = parser.parse_args(argv)
    profile = profile_hardware(run_benchmarks=not args.no_benchmark)
    if args.json:
        json.dump(profile.to_dict(), sys.stdout, indent=2)
        print()
    else:
        print(format_profile(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
