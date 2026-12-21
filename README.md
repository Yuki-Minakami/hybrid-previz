# hybrid-previz

A self-contained, cross-agent **Skill** that turns local reference videos into editable 10-part mannequin **Blender Cycles blockouts (white-model / 白模预演)** using a hybrid pipeline:

> **0-token local CV/3D math extraction → Agent-written clean `build.py` → 3-role independent QA → 1080p OptiX render & packaged delivery.**

Works out of the box across **Antigravity**, **Codex**, and **Claude Code** — with **zero hardcoded paths** and **zero required environment variables**.

---

## Why Hybrid?

- **Better than template-only local generators**: No rigid preset rooms, fake flat slabs, or brittle heuristics.
- **More reliable than pure LLM-from-scratch**: Feeds the agent smoothed camera rotations (static tripod shots auto-locked), stitched human tracklets, keypoints, and open-vocabulary prop hints so it doesn't guess flipped pitch angles or drop distant actors.
- **Strict quality gates**: Enforces independent `visual`, `geometry`, and `lead` QA reviews (all 4 lead scores `>= 90`) plus background semantics, large-pan 3-segment checks, and no-fake-plane redlines.

---

## Repository Structure

```text
hybrid-previz/
├── SKILL.md                          # Cross-agent Skill entrypoint
├── README.md
├── references/
│   ├── hard-redlines.md              # Background, pan, fake-plane, pose & stop-loss rules
│   └── lite-variant.md               # Optional local VLM pre-check variant
└── scripts/
    ├── setup_check.py                # Check external deps & pre-download ~0.95 GB model weights
    ├── extract_refs.py               # Cross-platform CV/3D reference extractor runner
    ├── extract_refs.ps1              # Windows PowerShell convenience wrapper
    ├── route1_pipeline.py            # Portable build / preview / final / publish runner
    ├── extract/                      # Bundled 0-token CV/3D extraction scripts
    │   ├── extract_camera.py         # CPU optical flow + SVD
    │   ├── extract_humans.py         # YOLO11m-pose + ByteTrack + smoothing/stitching
    │   ├── extract_scene.py          # Depth Anything V2 Small (FP16) + YOLO11m
    │   └── extract_props_sam2.py     # Grounding DINO tiny + SAM2.1 hiera tiny
    └── pipeline/                     # Bundled Blender pipeline, QA prompts & mannequin .blend assets
```

---

## Installation

Copy this folder into your agent's skills directory (exact path depends on your tool configuration):

- **Antigravity**: `<skills-dir>/hybrid-previz/`
- **Codex**: `<skills-dir>/hybrid-previz/`
- **Claude Code**: `<skills-dir>/hybrid-previz/`

No extra skill repositories need to be installed alongside it.

---

## External Requirements

Everything needed for orchestration, extraction code, QA prompts, and the mannequin `.blend` asset is already inside this repo. On the host machine you still need:

### 1. System Tools (on `PATH`)
- **Blender** (Cycles; OptiX support recommended for NVIDIA GPUs)
- **ffmpeg** & **ffprobe**

### 2. Python Packages
Install into the Python environment used for extraction and pipeline runs (CUDA-enabled `torch` recommended for NVIDIA GPUs):

```bash
pip install torch ultralytics transformers scipy opencv-python numpy Pillow
```

### 3. Model Weights (~0.95 GB total, not committed to Git)
Downloaded automatically on first run, or pre-fetched with `setup_check.py`:
- `yolo11m-pose.pt` (~40.5 MB)
- `yolo11m.pt` (~38.8 MB)
- `depth-anything/Depth-Anything-V2-Small-hf` (~94.6 MB)
- `IDEA-Research/grounding-dino-tiny` (~657.4 MB)
- `facebook/sam2.1-hiera-tiny` (~148.7 MB)

---

## First-Time Setup

```bash
# 1. Check Blender, ffmpeg, ffprobe, Python packages, and CUDA
python scripts/setup_check.py

# 2. Pre-download all 5 model weights (~0.95 GB)
python scripts/setup_check.py --download-models

# Optional: store weights in a custom cache directory
python scripts/setup_check.py --download-models --cache-dir /path/to/model-cache
```

If HuggingFace downloads are slow on your network, set your preferred mirror via `HF_ENDPOINT` in your shell before running `--download-models`.

---

## Optional Environment Variables

**None are required.** Every path resolves in order: **CLI flag > optional env var > `PATH` / sensible default**.

| Purpose | CLI Flag | Optional Env Var | Default |
| --- | --- | --- | --- |
| Python interpreter for extraction | `--python` | `LOCAL_BAIMO_PYTHON` | `python3` / `python` on `PATH` |
| Model cache directory | `--cache-dir` | `HF_HOME` / `TORCH_HOME` / `YOLO_CONFIG_DIR` | Library default |
| Blender executable | `--blender` | `WHITE_BLENDER` / `BLENDER` | `blender` / `blender-launcher` on `PATH` |
| Shared GPU lock directory | `--lock-dir` | `BAIMO_WORK_ROOT` | `<job>/..` |
| Delivery output directory | `--delivery-root` | `BAIMO_DELIVERY_ROOT` | `<job>/../delivery` |

---

## 5-Step Workflow

Prepare an isolated `<job>` directory containing `frames/`, UTF-8 (no BOM) `source.json`, `incoming/01_original.mp4`, `original.m4a`, `reference_*.jpg`, and `reference_camera.json`.

```bash
# 1. Local CV/3D math extraction (0 LLM tokens)
python scripts/extract_refs.py --job "<abs-path-to-job>"
# Windows PowerShell shortcut:
# & "./scripts/extract_refs.ps1" -Job "<abs-path-to-job>"

# 2. Agent reads _local_camera.json, _local_humans.json, _local_scene.json
#    + key source frames and writes <job>/build.py

# 3. Build scene & render preview
python scripts/route1_pipeline.py build "<abs-path-to-job>"
python scripts/route1_pipeline.py preview "<abs-path-to-job>" --workers 2

# 4. Run independent 3-role QA (visual / geometry / lead, all >= 90)
#    Enforce references/hard-redlines.md (max 2 patch rounds per shot before rebuild_shot)

# 5. Final 1080p OptiX render & delivery package
python scripts/route1_pipeline.py final "<abs-path-to-job>" --workers 2
python scripts/route1_pipeline.py publish "<abs-path-to-job>" --delivery-root "<delivery-dir>"
```

---

## Concurrency & Hardware Notes

On a single-GPU workstation (e.g. 8C/16T CPU, 32 GB RAM, 32 GB VRAM):

- **Extraction (`extract_refs.py`)**: Runs 4 separate sequential Python processes; VRAM is freed between steps. Peak is ~3–4.5 GB VRAM and ~2–3.5 GB RAM (`extract_props_sam2.py` in FP32). Keep **1 job at a time** if sharing the GPU with a local VLM; 2–3 jobs if GPU and RAM are free.
- **Blender rendering (`route1_pipeline.py`)**: Serialized via `_gpu.lock` so only **1 job uses OptiX at a time** (`--workers 2`).
- **Agent coding / QA**: **3–4 concurrent jobs** is typically optimal depending on API rate limits.

See [references/lite-variant.md](references/lite-variant.md) if you want to offload `visual` / `geometry` pre-checks to a local VLM.

---

## License

Choose and add a `LICENSE` file before publishing.
