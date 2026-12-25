#!/usr/bin/env python3
"""Cross-platform hardware & live utilization probe for hybrid-previz.

Auto-detects CPU cores/utilization, system RAM usage, and NVIDIA GPU VRAM/utilization
(with zero mandatory third-party packages) and computes the maximum safe concurrency
for extraction, Blender OptiX rendering, and agent coding/QA.

Usage:
  python scripts/hardware_probe.py
  python scripts/hardware_probe.py --json
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any


# Measured approximate per-job peak resource footprints for hybrid-previz
EXTRACT_VRAM_GB = 4.5       # extract_props_sam2.py FP32 peak
EXTRACT_RAM_GB = 3.5
EXTRACT_CPU_CORES = 2.0

RENDER_VRAM_MIN_GB = 4.0    # minimum free VRAM to run OptiX safely
RENDER_VRAM_PER_WORKER_GB = 4.0
RENDER_RAM_PER_WORKER_GB = 3.0

AGENT_TASK_RAM_GB = 1.5     # build.py writing / frame reading / QA review
AGENT_TASK_CPU_CORES = 1.5


def _probe_cpu_psutil() -> float | None:
    if importlib.util.find_spec("psutil") is None:
        return None
    try:
        import psutil
        return float(psutil.cpu_percent(interval=0.4))
    except Exception:
        return None


def _probe_cpu_linux() -> float | None:
    if not os.path.exists("/proc/stat"):
        return None
    try:
        def read_stat():
            with open("/proc/stat", "r", encoding="utf-8") as f:
                parts = f.readline().split()[1:]
            vals = [int(x) for x in parts]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return total, idle

        t1, i1 = read_stat()
        time.sleep(0.35)
        t2, i2 = read_stat()
        dt = t2 - t1
        if dt <= 0:
            return None
        return round(max(0.0, min(100.0, (1.0 - (i2 - i1) / dt) * 100.0)), 1)
    except Exception:
        return None


def _probe_cpu_windows() -> float | None:
    if platform.system() != "Windows":
        return None
    try:
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            val = float(res.stdout.strip().splitlines()[-1].strip())
            return round(max(0.0, min(100.0, val)), 1)
    except Exception:
        return None
    return None


def probe_cpu() -> dict[str, Any]:
    logical = os.cpu_count() or 1
    util = _probe_cpu_psutil()
    source = "psutil" if util is not None else "unknown"
    if util is None:
        util = _probe_cpu_linux()
        if util is not None:
            source = "/proc/stat"
    if util is None:
        util = _probe_cpu_windows()
        if util is not None:
            source = "cim"
    if util is None and hasattr(os, "getloadavg"):
        try:
            load1 = os.getloadavg()[0]
            util = round(max(0.0, min(100.0, (load1 / logical) * 100.0)), 1)
            source = "loadavg"
        except Exception:
            pass
    if util is None:
        util = 0.0
    effective_free = round(max(1.0, logical * (1.0 - util / 100.0)), 2)
    return {
        "logical_cores": logical,
        "utilization_pct": util,
        "effective_free_cores": effective_free,
        "source": source,
    }


def _probe_ram_windows() -> dict[str, Any] | None:
    if platform.system() != "Windows":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        gib = 1024 ** 3
        total = stat.ullTotalPhys / gib
        avail = stat.ullAvailPhys / gib
        used_pct = round(float(stat.dwMemoryLoad), 1)
        return {
            "total_gb": round(total, 2),
            "available_gb": round(avail, 2),
            "used_pct": used_pct,
            "source": "GlobalMemoryStatusEx",
        }
    except Exception:
        return None


def _probe_ram_linux() -> dict[str, Any] | None:
    if not os.path.exists("/proc/meminfo"):
        return None
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_kb = info.get("MemTotal")
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        if not total_kb:
            return None
        gib_kb = 1024 ** 2
        total = total_kb / gib_kb
        avail = avail_kb / gib_kb
        used_pct = round(max(0.0, min(100.0, (1.0 - avail / total) * 100.0)), 1)
        return {
            "total_gb": round(total, 2),
            "available_gb": round(avail, 2),
            "used_pct": used_pct,
            "source": "/proc/meminfo",
        }
    except Exception:
        return None


def _probe_ram_psutil() -> dict[str, Any] | None:
    if importlib.util.find_spec("psutil") is None:
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        gib = 1024 ** 3
        return {
            "total_gb": round(vm.total / gib, 2),
            "available_gb": round(vm.available / gib, 2),
            "used_pct": round(float(vm.percent), 1),
            "source": "psutil",
        }
    except Exception:
        return None


def probe_ram() -> dict[str, Any]:
    for fn in (_probe_ram_psutil, _probe_ram_windows, _probe_ram_linux):
        data = fn()
        if data is not None:
            return data
    return {
        "total_gb": 0.0,
        "available_gb": 0.0,
        "used_pct": 0.0,
        "source": "unknown",
    }


def _probe_gpus_nvidia_smi() -> list[dict[str, Any]] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        gpus: list[dict[str, Any]] = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            total_mb = float(parts[2])
            used_mb = float(parts[3])
            free_mb = float(parts[4])
            try:
                util = float(parts[5])
            except ValueError:
                util = 0.0
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_total_gb": round(total_mb / 1024.0, 2),
                    "vram_used_gb": round(used_mb / 1024.0, 2),
                    "vram_free_gb": round(free_mb / 1024.0, 2),
                    "utilization_pct": round(util, 1),
                    "source": "nvidia-smi",
                }
            )
        return gpus or None
    except Exception:
        return None


def _probe_gpus_torch() -> list[dict[str, Any]]:
    if importlib.util.find_spec("torch") is None:
        return []
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        gib = 1024 ** 3
        gpus: list[dict[str, Any]] = []
        for idx in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(idx)
            used_b = total_b - free_b
            gpus.append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "vram_total_gb": round(total_b / gib, 2),
                    "vram_used_gb": round(used_b / gib, 2),
                    "vram_free_gb": round(free_b / gib, 2),
                    "utilization_pct": 0.0,
                    "source": "torch.cuda",
                }
            )
        return gpus
    except Exception:
        return []


def probe_gpus() -> list[dict[str, Any]]:
    gpus = _probe_gpus_nvidia_smi()
    if gpus is not None:
        return gpus
    return _probe_gpus_torch()


def compute_recommendations(
    cpu: dict[str, Any],
    ram: dict[str, Any],
    gpus: list[dict[str, Any]],
) -> dict[str, Any]:
    logical = cpu["logical_cores"]
    free_cores = cpu["effective_free_cores"]
    total_ram = ram["total_gb"]
    avail_ram = ram["available_gb"]

    # Reserve RAM for OS + active desktop/host apps
    if total_ram > 0:
        ram_reserve = max(4.0, total_ram * 0.15)
        usable_ram = max(0.0, avail_ram - ram_reserve)
    else:
        usable_ram = 8.0  # conservative fallback when RAM probe unavailable

    # 1. Extraction concurrency (CPU + RAM + per-GPU free VRAM & live util)
    if gpus:
        gpu_extract_slots = 0
        shared_vlm_likely = False
        for g in gpus:
            vtotal = g["vram_total_gb"]
            vfree = g["vram_free_gb"]
            gutil = g["utilization_pct"]
            reserve = max(2.0, vtotal * 0.15)
            usable_vram = max(0.0, vfree - reserve)
            if vtotal >= 16.0 and vfree < 10.0:
                shared_vlm_likely = True
            if gutil >= 85.0:
                # GPU already heavily loaded; avoid piling extra extraction jobs on it
                slots = 1 if usable_vram >= EXTRACT_VRAM_GB else 0
            else:
                slots = int(math.floor(usable_vram / EXTRACT_VRAM_GB))
            gpu_extract_slots += slots
        # Always allow at least 1 extraction job if any GPU has >= 4.5 GB free
        if gpu_extract_slots == 0 and any(g["vram_free_gb"] >= EXTRACT_VRAM_GB for g in gpus):
            gpu_extract_slots = 1
    else:
        shared_vlm_likely = False
        gpu_extract_slots = max(1, int(math.floor(free_cores / 4.0)))

    ram_extract_cap = max(1, int(math.floor(usable_ram / EXTRACT_RAM_GB))) if total_ram > 0 else 2
    cpu_extract_cap = max(1, int(math.floor(free_cores / EXTRACT_CPU_CORES)))
    extract_concurrency = max(1, min(gpu_extract_slots or 1, ram_extract_cap, cpu_extract_cap))

    # 2. Blender OptiX render concurrency (1 GPU job per GPU lock, workers scaled to headroom)
    if gpus:
        render_gpu_jobs = max(1, sum(1 for g in gpus if g["vram_free_gb"] >= RENDER_VRAM_MIN_GB))
        best_gpu = max(gpus, key=lambda g: (g["vram_free_gb"], -g["utilization_pct"]))
        best_reserve = max(2.0, best_gpu["vram_total_gb"] * 0.12)
        best_usable_vram = max(0.0, best_gpu["vram_free_gb"] - best_reserve)
        vram_worker_cap = max(1, int(math.floor(best_usable_vram / RENDER_VRAM_PER_WORKER_GB)))
        if best_gpu["utilization_pct"] >= 85.0:
            vram_worker_cap = 1
        elif best_gpu["utilization_pct"] >= 60.0:
            vram_worker_cap = min(vram_worker_cap, 2)
    else:
        render_gpu_jobs = 1
        vram_worker_cap = 2

    ram_worker_cap = max(1, int(math.floor(usable_ram / RENDER_RAM_PER_WORKER_GB))) if total_ram > 0 else 2
    cpu_worker_cap = max(1, int(math.floor(free_cores / 2.0)))
    render_workers_per_gpu = max(1, min(4, vram_worker_cap, ram_worker_cap, cpu_worker_cap))

    # 3. Agent coding / QA concurrency (CPU + RAM bound, lightly constrained by API limits)
    ram_agent_cap = max(1, int(math.floor(usable_ram / AGENT_TASK_RAM_GB))) if total_ram > 0 else 4
    cpu_agent_cap = max(1, int(math.floor(free_cores / AGENT_TASK_CPU_CORES)))
    max_agent_cap = max(4, min(12, logical // 2))
    agent_qa_concurrency = max(1, min(max_agent_cap, ram_agent_cap, cpu_agent_cap))

    return {
        "extract_concurrency": extract_concurrency,
        "render_gpu_jobs": render_gpu_jobs,
        "render_workers_per_gpu": render_workers_per_gpu,
        "agent_qa_concurrency": agent_qa_concurrency,
        "shared_vlm_likely": shared_vlm_likely,
        "usable_ram_gb": round(usable_ram, 2),
        "notes": _build_notes(cpu, ram, gpus, extract_concurrency, render_workers_per_gpu, agent_qa_concurrency, shared_vlm_likely),
    }


def _build_notes(
    cpu: dict[str, Any],
    ram: dict[str, Any],
    gpus: list[dict[str, Any]],
    extract_c: int,
    render_w: int,
    agent_c: int,
    shared_vlm: bool,
) -> list[str]:
    notes: list[str] = []
    if not gpus:
        notes.append("No NVIDIA GPU detected; running in CPU-only fallback mode.")
    elif shared_vlm:
        notes.append("High VRAM occupancy on a >=16 GB GPU (likely shared with a local VLM); extraction throttled accordingly.")
    if any(g["utilization_pct"] >= 85.0 for g in gpus):
        notes.append("GPU utilization >=85%; avoiding extra concurrent GPU workers until utilization drops.")
    if ram["total_gb"] > 0 and ram["used_pct"] >= 85.0:
        notes.append("System RAM usage >=85%; concurrency capped to avoid OOM/swapping.")
    if cpu["utilization_pct"] >= 80.0:
        notes.append("CPU utilization >=80%; concurrency capped to avoid contention.")
    notes.append(
        f"Recommended max safe concurrency: extract={extract_c}, render_workers={render_w}, agent_qa={agent_c}."
    )
    return notes


def probe_all() -> dict[str, Any]:
    cpu = probe_cpu()
    ram = probe_ram()
    gpus = probe_gpus()
    rec = compute_recommendations(cpu, ram, gpus)
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "ram": ram,
        "gpus": gpus,
        "recommendations": rec,
    }


def print_human(report: dict[str, Any]) -> None:
    cpu = report["cpu"]
    ram = report["ram"]
    gpus = report["gpus"]
    rec = report["recommendations"]

    print("=== Hardware Probe (Live) ===")
    print(f"CPU : {cpu['logical_cores']} logical cores | util={cpu['utilization_pct']}% | free~{cpu['effective_free_cores']} cores ({cpu['source']})")
    if ram["total_gb"] > 0:
        print(f"RAM : {ram['available_gb']:.2f} / {ram['total_gb']:.2f} GB free | used={ram['used_pct']}% | usable~{rec['usable_ram_gb']:.2f} GB ({ram['source']})")
    else:
        print("RAM : unavailable")
    if gpus:
        for g in gpus:
            print(
                f"GPU{g['index']}: {g['name']} | VRAM {g['vram_free_gb']:.2f} / {g['vram_total_gb']:.2f} GB free | util={g['utilization_pct']}% ({g['source']})"
            )
    else:
        print("GPU : none detected (CPU-only)")

    print("\n=== Recommended Max Safe Concurrency ===")
    print(f"  extract_concurrency    : {rec['extract_concurrency']} job(s)")
    print(f"  render_gpu_jobs        : {rec['render_gpu_jobs']} job(s) (per-GPU lock)")
    print(f"  render_workers_per_gpu : {rec['render_workers_per_gpu']} worker(s)")
    print(f"  agent_qa_concurrency   : {rec['agent_qa_concurrency']} job(s)")
    if rec["shared_vlm_likely"]:
        print("  shared_vlm_likely      : true")
    print("\nNotes:")
    for n in rec["notes"]:
        print(f"  - {n}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe live hardware utilization and recommend max safe concurrency.")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = ap.parse_args()
    report = probe_all()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_human(report)


if __name__ == "__main__":
    main()
