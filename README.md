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
    ├── hardware_probe.py             # Live CPU/RAM/GPU probe & max safe concurrency planner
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

# 3. Build scene & render preview (--workers auto probes live GPU/CPU/RAM)
python scripts/route1_pipeline.py build "<abs-path-to-job>"
python scripts/route1_pipeline.py preview "<abs-path-to-job>" --workers auto

# 4. Run independent 3-role QA (visual / geometry / lead, all >= 90)
#    Enforce references/hard-redlines.md (max 2 patch rounds per shot before rebuild_shot)

# 5. Final 1080p OptiX render & delivery package
python scripts/route1_pipeline.py final "<abs-path-to-job>" --workers auto
python scripts/route1_pipeline.py publish "<abs-path-to-job>" --delivery-root "<delivery-dir>"
```

---

## Dynamic Hardware-Aware Concurrency

Instead of fixed concurrency numbers, probe live CPU, RAM, and GPU VRAM/utilization before launching batches:

```bash
python scripts/hardware_probe.py          # Human-readable report
python scripts/hardware_probe.py --json   # Machine-readable recommendations
```

- **Extraction (`extract_concurrency`)**: Scales up to the max safe count supported by per-GPU free VRAM (~4.5 GB peak/job), live GPU util, usable RAM (~3.5 GB/job), and free CPU cores (automatically throttles to `1` when sharing a GPU with a local VLM or at `>= 85%` GPU util).
- **Blender rendering (`route1_pipeline.py --workers auto`)**: Automatically invokes `hardware_probe.py` to select `1–4` OptiX workers per GPU lock based on live VRAM, GPU util, RAM, and CPU headroom.
- **Agent coding / QA (`agent_qa_concurrency`)**: Scales dynamically with live free CPU cores and RAM headroom (within API rate limits). Re-probe between batch waves as load changes.

See [references/lite-variant.md](references/lite-variant.md) if you want to offload `visual` / `geometry` pre-checks to a local VLM.

---

## License

Choose and add a `LICENSE` file before publishing.
