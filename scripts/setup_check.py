#!/usr/bin/env python3
"""Environment checker & optional model weight pre-downloader for hybrid-previz.

Usage:
  python scripts/setup_check.py
  python scripts/setup_check.py --download-models
  python scripts/setup_check.py --download-models --cache-dir /path/to/cache
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys

REQUIRED_PY_PACKAGES = (
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
    ("transformers", "transformers"),
    ("scipy", "scipy"),
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
)

YOLO_WEIGHTS = ("yolo11m-pose.pt", "yolo11m.pt")
HF_MODELS = (
    ("depth-anything/Depth-Anything-V2-Small-hf", "pipeline"),
    ("IDEA-Research/grounding-dino-tiny", "grounding_dino"),
    ("facebook/sam2.1-hiera-tiny", "sam2"),
)


def check_system_tools() -> list[str]:
    missing: list[str] = []
    blender_env = os.environ.get("WHITE_BLENDER") or os.environ.get("BLENDER")
    blender_ok = bool(
        (blender_env and (Path(blender_env).is_file() or shutil.which(blender_env)))
        or shutil.which("blender")
        or shutil.which("blender-launcher")
    )
    print(f"  [{'OK' if blender_ok else 'MISS'}] blender")
    if not blender_ok:
        missing.append("blender")
    for tool in ("ffmpeg", "ffprobe"):
        ok = bool(shutil.which(tool))
        print(f"  [{'OK' if ok else 'MISS'}] {tool}")
        if not ok:
            missing.append(tool)
    return missing


def check_python_packages() -> list[str]:
    missing: list[str] = []
    for mod, pkg in REQUIRED_PY_PACKAGES:
        ok = importlib.util.find_spec(mod) is not None
        print(f"  [{'OK' if ok else 'MISS'}] {pkg} (import {mod})")
        if not ok:
            missing.append(pkg)
    if importlib.util.find_spec("torch") is not None:
        import torch
        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        print(f"  [{'OK' if cuda_ok else 'WARN'}] CUDA: {dev}")
    return missing


def apply_cache_dir(cache_dir: str | None) -> None:
    if not cache_dir:
        return
    base = Path(cache_dir).resolve()
    (base / "hf").mkdir(parents=True, exist_ok=True)
    (base / "torch").mkdir(parents=True, exist_ok=True)
    (base / "yolo").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(base / "hf")
    os.environ["TORCH_HOME"] = str(base / "torch")
    os.environ["YOLO_CONFIG_DIR"] = str(base / "yolo")
    print(f"  Using cache root: {base}")


def download_models(cache_dir: str | None) -> None:
    apply_cache_dir(cache_dir)
    print("\n[Download] YOLO11 weights...")
    from ultralytics import YOLO
    yolo_target_dir = (Path(cache_dir).resolve() / "yolo") if cache_dir else None
    for wname in YOLO_WEIGHTS:
        wpath = str(yolo_target_dir / wname) if yolo_target_dir else wname
        print(f"  -> {wname}")
        YOLO(wpath)

    print("\n[Download] HuggingFace models (~0.9 GB total)...")
    from huggingface_hub import snapshot_download
    for repo_id, _ in HF_MODELS:
        print(f"  -> {repo_id}")
        snapshot_download(repo_id=repo_id)

    print("\n[DONE] All 5 model weights are cached locally.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check hybrid-previz dependencies and pre-download model weights.")
    ap.add_argument("--download-models", action="store_true", help="Pre-download all 5 extraction model weights (~0.95 GB)")
    ap.add_argument("--cache-dir", default=None, help="Optional base cache directory for HF/Torch/YOLO weights")
    args = ap.parse_args()

    print("=== System Tools ===")
    miss_sys = check_system_tools()
    print("\n=== Python Packages ===")
    miss_py = check_python_packages()

    if args.download_models:
        if miss_py:
            print(f"\n[ERROR] Install missing Python packages first: {' '.join(miss_py)}", file=sys.stderr)
            sys.exit(1)
        download_models(args.cache_dir)

    if miss_sys or miss_py:
        print("\n=== Action Needed ===")
        if miss_sys:
            print(f"  Install / add to PATH: {', '.join(miss_sys)}")
        if miss_py:
            print(f"  Install Python deps  : pip install {' '.join(miss_py)}")
            print("  (Tip: install CUDA-enabled torch first if using an NVIDIA GPU.)")
        if not args.download_models:
            sys.exit(1)
    elif not args.download_models:
        print("\nEnvironment looks ready. Run with --download-models to pre-fetch the ~0.95 GB model weights.")


if __name__ == "__main__":
    main()
