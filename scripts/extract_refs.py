#!/usr/bin/env python3
"""Portable Route 1 local CV/3D math reference extractor (0 LLM tokens).

Runs the 4 extract_*.py scripts bundled under scripts/extract/.
Zero hardcoded machine paths and no LOCAL_BAIMO_ROOT required.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

EXTRACT_DIR = Path(__file__).resolve().parent / "extract"

EXTRACT_SCRIPTS = (
    "extract_camera.py",
    "extract_humans.py",
    "extract_scene.py",
    "extract_props_sam2.py",
)

EXPECTED_JSONS = (
    "_local_camera.json",
    "_local_humans.json",
    "_local_scene.json",
)


def resolve_python(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Specified --python not found: {p}")
        return str(p.resolve())
    env_py = os.environ.get("LOCAL_BAIMO_PYTHON")
    if env_py and Path(env_py).is_file():
        return str(Path(env_py).resolve())
    which_py = shutil.which("python3") or shutil.which("python")
    if which_py:
        return which_py
    return sys.executable


def build_env(cache_dir: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    if cache_dir:
        base_cache = Path(cache_dir).resolve()
        env.setdefault("HF_HOME", str(base_cache / "hf"))
        env.setdefault("TORCH_HOME", str(base_cache / "torch"))
        env.setdefault("YOLO_CONFIG_DIR", str(base_cache / "yolo"))
    return env


def validate_outputs(job: Path) -> None:
    ok = True
    for name in EXPECTED_JSONS:
        fp = job / name
        if not fp.is_file() or fp.stat().st_size == 0:
            print(f"[FAIL] Missing or empty: {fp}", file=sys.stderr)
            ok = False
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            keys = ", ".join(data.keys()) if isinstance(data, dict) else type(data).__name__
            print(f"[OK] {name} ({fp.stat().st_size} bytes) | keys: {keys}")
        except Exception as exc:
            print(f"[FAIL] Invalid JSON in {fp}: {exc}", file=sys.stderr)
            ok = False
    if not ok:
        raise RuntimeError("Reference JSON validation failed.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run bundled Route 1 local CV/3D reference extraction (0 LLM tokens).")
    ap.add_argument("--job", required=True, type=Path, help="Job directory containing frames/ and source.json")
    ap.add_argument("--python", default=None, dest="python_exe", help="Python interpreter with CV/torch deps (or LOCAL_BAIMO_PYTHON)")
    ap.add_argument("--cache-dir", default=None, help="Optional base cache dir for HF/Torch/YOLO model weights")
    ap.add_argument("--skip-validate", action="store_true", help="Skip output JSON validation")
    args = ap.parse_args()

    job = args.job.resolve()
    if not (job / "frames").is_dir():
        raise FileNotFoundError(f"Job directory is missing frames/: {job / 'frames'}")

    src_json = job / "source.json"
    if not src_json.is_file():
        print(f"[WARN] source.json not found: {src_json}", file=sys.stderr)
    elif src_json.read_bytes().startswith(b"\xef\xbb\xbf"):
        print("[WARN] source.json contains UTF-8 BOM; strip BOM to avoid parser issues.", file=sys.stderr)

    for script in EXTRACT_SCRIPTS:
        if not (EXTRACT_DIR / script).is_file():
            raise FileNotFoundError(f"Bundled extract script missing: {EXTRACT_DIR / script}")

    python_exe = resolve_python(args.python_exe)
    env = build_env(args.cache_dir)

    print(f"[hybrid-previz] extract_dir : {EXTRACT_DIR}")
    print(f"[hybrid-previz] python      : {python_exe}")
    print(f"[hybrid-previz] job         : {job}")

    t0 = time.time()
    for script in EXTRACT_SCRIPTS:
        sp = EXTRACT_DIR / script
        print(f"[hybrid-previz] -> {script}", flush=True)
        res = subprocess.run([python_exe, str(sp), str(job)], env=env)
        if res.returncode != 0:
            raise RuntimeError(f"{script} exited with code {res.returncode}")

    print(f"[hybrid-previz] All 4 extract scripts completed in {time.time() - t0:.1f}s")
    if not args.skip_validate:
        validate_outputs(job)


if __name__ == "__main__":
    main()
