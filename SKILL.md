---
name: hybrid-previz
description: Route 1 hybrid 3D blockout (white-model / 白模) workflow: run local CV/3D math extraction (0 LLM tokens) to produce smoothed camera, human pose, and scene/prop reference JSONs, then write a clean Blender build.py from those JSONs + key source frames, verify with strict 3-role QA (visual/geometry/lead), and render final 1080p deliverables. Portable across Antigravity, Codex, and Claude Code with zero hardcoded paths or environment variables.
---

# Hybrid Previz Workflow (`hybrid-previz`)

> **Core principle**: Local CV/3D scripts compute **precise mathematical reference JSONs only** (never use rigid scene templates like `generate_build.py`). The coding agent reads the JSONs + key source frames to write a clean `build.py`, then completes strict 3-role independent QA (`visual` / `geometry` / `lead`) before final 1080p rendering.

## Prerequisites (No Hardcoded Paths)

Every path and runtime option is resolved dynamically in this order:
**CLI flag > optional environment variable > auto-detection on `PATH` / relative directory**.

| Purpose | CLI Flag | Optional Env Var | Auto-Detect Fallback |
| --- | --- | --- | --- |
| Extractor Python interpreter | `--python` | `LOCAL_BAIMO_PYTHON` | `python3` / `python` on `PATH` |
| Model cache dir (HF/Torch/YOLO) | `--cache-dir` | `HF_HOME` / `TORCH_HOME` / `YOLO_CONFIG_DIR` | Library default cache locations |
| Blender executable | `--blender` | `WHITE_BLENDER` / `BLENDER` | `blender` / `blender-launcher` on `PATH` |
| Shared GPU lock root | `--lock-dir` | `BAIMO_WORK_ROOT` | `<job>/..` |
| Delivery output directory | `--delivery-root` | `BAIMO_DELIVERY_ROOT` | `<job>/../delivery` |

This package is **fully self-contained**: both the 4 `extract_*.py` scripts (`scripts/extract/`) and the Blender pipeline scripts, QA prompts, and mannequin assets (`scripts/pipeline/`) are bundled inside — neither `LOCAL_BAIMO_ROOT` nor `BAIMO_PIPELINE_SCRIPTS` is needed. On first run, the Python interpreter used for extraction needs `torch`, `ultralytics`, `transformers`, `scipy`, `opencv-python`, and `pillow`.

Required input files inside `<job>`:
- `frames/` (sequential JPG frames `0000.jpg`, ...)
- `source.json` (**UTF-8 without BOM**)
- `incoming/01_original.mp4`, `original.m4a`, `reference_*.jpg`, `reference_camera.json` (as required by your downstream pipeline)

> **Hard constraint**: Never run `generate_build.py` to produce rigid template scenes, and never copy model weights, caches, or `.venv` into the skill package.

---

## First-Time Setup (Dependency Check & Model Download)

Before the first run on a new machine, verify external tools/packages and pre-download the 5 extraction model weights (~0.95 GB total, not bundled in this skill):

```bash
# 1. Check Blender, ffmpeg, ffprobe, Python packages, and CUDA
python scripts/setup_check.py

# 2. Pre-download all 5 model weights (yolo11m-pose, yolo11m, Depth-Anything-V2-Small, Grounding-DINO-tiny, SAM2.1-hiera-tiny)
python scripts/setup_check.py --download-models

# Optional: store weights in a custom directory
python scripts/setup_check.py --download-models --cache-dir "<path-to-model-cache>"
```

If HuggingFace downloads are slow on your network, set your preferred mirror via `HF_ENDPOINT` in your shell before running `--download-models`.

---

## Workflow (5 Steps)

### 1. Prepare Isolated `<job>` Directory
Keep deterministic source data isolated from older jobs. Ensure `source.json` has **no UTF-8 BOM**.

### 2. Local CV/3D Math Extraction (0 LLM tokens)
Run the portable wrapper from this skill directory (cross-platform Python recommended; works in bash, zsh, and PowerShell):

```bash
# Cross-platform (recommended for Claude Code / Codex / Antigravity)
python scripts/extract_refs.py --job "<abs-path-to-job>"

# With explicit overrides (optional)
python scripts/extract_refs.py \
  --job "<abs-path-to-job>" \
  --python "<path-to-extractor-python>" \
  --cache-dir "<optional-model-cache-dir>"
```

On Windows PowerShell, you may also use:
```powershell
& "<skill-dir>/scripts/extract_refs.ps1" -Job "<abs-path-to-job>"
```

It runs **only** these 4 scripts sequentially (one process at a time, freeing VRAM after each step):
1. `extract_camera.py` (CPU optical flow + SVD)
2. `extract_humans.py` (YOLO11m-pose + ByteTrack + Gaussian smoothing + tracklet stitching)
3. `extract_scene.py` (Depth Anything V2 Small FP16 + YOLO11m)
4. `extract_props_sam2.py` (Grounding DINO tiny + SAM2.1 hiera tiny)

Validated outputs in `<job>`:
- `_local_camera.json` — focal length & smoothed rotations (static tripod shots auto-locked `static_locked=True`).
- `_local_humans.json` — per-frame keypoints, `size`, `body_yaw`/`head_yaw`, `seated`, `walking`/`walk_mag`.
- `_local_scene.json` — scene type, floor height, doorway/carpet cues, open-vocab props.

### 3. Write Clean `build.py` & Render Preview
1. Read [scripts/pipeline/prompts/build.md](scripts/pipeline/prompts/build.md), [scripts/pipeline/prompts/验收基线.md](scripts/pipeline/prompts/验收基线.md), and [references/hard-redlines.md](references/hard-redlines.md).
2. Visually inspect key source frames for every shot (for long shots `>= 100` frames, inspect **start / 1/4 / mid / 3/4 / end**).
3. Write `<job>/build.py` using the 3 reference JSONs + visual inspection (do not copy rigid templates). **Mandatory actor-staging rules**:
   - Load and bind `_local_humans.json` directly (never substitute pure hand-guessed 3D coordinates or truncated `active` windows).
   - Call per-actor visibility windowing (`key_actor_window`) **after** `key_stage_visibility(g)` so stage-level keyframes do not overwrite actor active ranges.
4. Execute `build` and `preview` using the portable pipeline wrapper (do **not** use `uv run`):

```bash
python scripts/route1_pipeline.py build "<abs-path-to-job>"
python scripts/route1_pipeline.py preview "<abs-path-to-job>" --workers auto
```

### 4. Automated Alignment Gate + Real Multimodal 3-Role Strict QA (`visual` / `geometry` / `lead`)
- **Never auto-sign QA with hardcoded text.** Every job must pass the real 4-step gate before final rendering:
  1. **Automated alignment + camera-direction + facing-direction gate** (checks projected heads vs `_local_humans.json`, head-to-hip size ratio, `avg_bbox` vs `avg_size` inversion, **camera matrix `M.T` transpose / pan-tilt direction**, **and `shoulder.L.x - shoulder.R.x` vs `body_yaw` 180° front/back facing inversions**):

```bash
python scripts/align_gate.py "<abs-path-to-job>"
```

     Exit code `1` (`CRITICAL`: `camera_check.suspect`, `facing_check.suspect`, `zero_vis >= 10%`, `severe_missing (orig>=2, rend<=orig-2) >= 15%`, `mean_err >= 18%` / `bad_pos >= 35%`, or `logErr >= 0.55` / `bad_size >= 35%`) **blocks QA** until `build.py` is fixed and `preview` is re-run (only override for verified non-human CU/insert false positives or intentional `sz` fixes).
  2. **Generate per-shot multimodal comparison sheets** (top = original, bottom = previz; **start / 1/4 / mid / 3/4 / end** for shots `>= 100f` or `|yaw/pitch| > 10°`, plus **90%** for fast pans `|yaw| > 25°` or `|pitch| > 15°`):

```bash
python scripts/visual_qa_pack.py "<abs-path-to-job>"
```

     Outputs `audit/<latest>/vqa_shot_*.jpg`, `vqa_manifest.json`, and a `PENDING` `vqa_verdict.template.json`.
  3. **Real multimodal visual inspection**: Open **every** `vqa_shot_*.jpg` sheet with your multimodal image reader (e.g., `read_file` or a local VLM reviewer). Check pan/tilt direction, prop side/occlusion, ground/seat contact, and clipping. Write `<job>/vqa_verdict.json` with a real `reviewer` ID, matching `project_sha256` / `preview_sha256` / `audit_sha256`, per-shot `action` (`"pass" | "patch" | "rebuild_shot"`), `inspected_sheets`, concrete visual `summary` (`>= 8` chars), and integer `scores` (`motion` / `framing` / `camera` / `physics`, all `>= 90`).
  4. **Write & verify 3-role QA reports from the real verdict** (`pass_3qa.py` refuses silent auto-sign unless `--verdict` is provided):

```bash
python scripts/pass_3qa.py "<root-dir>" "<job-name>" --verdict "<abs-path-to-job>/vqa_verdict.json"
```

- Each role must pass `quality.review(Path(job), role, data) == True` and bind the latest `project_sha256` / `preview_sha256` / `audit_sha256`.
- Any shot marked `patch` or `rebuild_shot` rejects approval and routes back to `build.py` repair.
- Enforce all hard redlines in [references/hard-redlines.md](references/hard-redlines.md).
- For an optional token-saving local pre-check setup, see [references/lite-variant.md](references/lite-variant.md).

### 5. Final 1080p Render & Delivery
```bash
python scripts/route1_pipeline.py final "<abs-path-to-job>" --workers auto
python scripts/route1_pipeline.py publish "<abs-path-to-job>" --delivery-root "<abs-path-to-delivery>"
```

---

## Dynamic Hardware-Aware Concurrency (Maximize Safe Throughput)

Before launching a batch or scaling up concurrent jobs, **always probe the live hardware environment** (CPU cores/utilization, RAM usage, GPU VRAM & utilization) and maximize concurrency safely from actual headroom rather than using fixed guesses:

```bash
python scripts/hardware_probe.py --json
```

Use its `recommendations` to drive concurrency across each stage, and **re-probe between batch waves** when load changes (e.g. a local VLM starts/stops or another job finishes):

- **Extraction (`extract_concurrency`)**: Scales with per-GPU free VRAM (vs ~4.5 GB FP32 SAM2 peak + reserve), live GPU utilization, usable RAM (~3.5 GB/job), and free CPU cores. Automatically drops to `1` when sharing a GPU with a resident local VLM or when GPU utilization `>= 85%`, and scales up aggressively when GPU/RAM/CPU are idle.
- **Blender OptiX rendering (`render_gpu_jobs` / `render_workers_per_gpu`)**: `route1_pipeline.py` serializes GPU renders per `_gpu.lock` and defaults to `--workers auto`, which invokes `hardware_probe.py` at launch to pick `1–4` workers based on live VRAM, GPU utilization, RAM, and CPU headroom.
- **Agent code-writing / QA (`agent_qa_concurrency`)**: Scales up dynamically to the maximum safe count supported by live free CPU cores and usable RAM (respecting API rate limits). Keep pipelining: overlap extraction, `build.py` authoring/QA, and GPU rendering across different jobs to keep hardware busy.
