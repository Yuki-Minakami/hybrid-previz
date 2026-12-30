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
3. `extract_scene.py` (**Depth Pro 2 `depthpro2-h` metric depth + focal length** when installed, with automatic fallback to Depth Anything V2 Small FP16; + YOLO11m 3D-lifted props; saves `_local_depth/shotXX_*_metric.npz`)
4. `extract_props_sam2.py` (Grounding DINO tiny + SAM2.1 hiera tiny)

Validated outputs in `<job>`:
- `_local_camera.json` — focal length & smoothed rotations (static tripod shots auto-locked `static_locked=True`).
- `_local_humans.json` — per-frame keypoints, `size`, `body_yaw`/`head_yaw` (with pan-gated world-space torso denoising for foreground actors, plus world-space 3D velocity-heading stabilization `yaw_mode=world_velocity_heading` / `world_locked_median` for distant `<24px` actors so background walkers never spin under occlusion), 3D camera-rotation-compensated track stitching (prevents cross-person stitching during large pans), depth-independent unit-ray angular motion promotion (`motion_promoted=True` so aerial/distant runners are never falsely frozen as `stationary=True`), `seated`, `stationary` + `world_anchor`, `walking`/`walk_mag` (computed from camera-compensated 3D world speed so camera pans never falsely trigger walking), edge-crop `sz`/`y` freeze (`x < 0.12*W` or `x > 0.88*W`), and Depth Pro 2 `metric_depth_m` / `dp2_sz_calibrated` calibration when `_local_depth/*_metric.npz` is present.
- `_local_scene.json` — `depth_backend` (`depth_pro_2` or `depth_anything_v2`), `metric_background` (`dp2_focal_px`, `sky_ratio`, `horizon_y_norm`, `region_depths_m`, `left/right_close_structure`), floor height, doorway/carpet cues, and 3D-lifted props (`cam_xyz_m`, `size_wdh_m`).

**Local Qwen4 replacement / fusion for YOLO human extraction + 3D background & semantic layout (when `basalt.exe` / local VLM is running)**:
```bash
# Default endpoint: BAIMO_VLM_URL or http://127.0.0.1:8080/v1, model: BAIMO_VLM_MODEL or qwen4
# Recommended: Qwen4-led semantic/distant-facing + YOLO 30fps foreground arms fusion:
# - Keeps YOLO's 30fps (x, y, sz) smoothness and real 17-keypoint elbows/wrists for foreground actors
# - Uses 3D camera-rotation-compensated track stitching (eliminates pan cross-stitching on aerial/panning shots)
# - Stabilizes distant (<24px) walking actor yaws via smoothed 3D world velocity heading (>=0.35 m/s, <=3.5 deg/frame)
# - Uses multi-frame overlap distance + bbox IoU deduplication (eliminates duplicate overlapping ghost tracks)
# - Resilient dense-crowd JSON recovery (no dropped frames on 30+ person aerial shots)
# - Calibrates actor depths/sz against Depth Pro 2 metric depth maps (_local_depth/shotXX_*_metric.npz)
python scripts/qwen4_humans.py "<abs-path-to-job>" --merge-yolo

# Pure Qwen4 replacement (no YOLO tracks)
python scripts/qwen4_humans.py "<abs-path-to-job>"

# Per-shot 3D background & prop-interaction blueprint (_qwen4_layout.json):
# - Extracts structured background_objects (2D bbox + primitive shape + solid_obstacle), linear_landmarks (ordered 2D polylines capturing bends/elbows of roads/guardrails/curbs/wall bases), open_zones, vegetation_style
# - Automatically lifts every background_objects 2D box and linear_landmarks polyline into metric 3D (world_xyz_m / points_world_xyz_m) via Depth Pro 2
# - Emits obstacles_3d (solid tables, chairs, vehicles, retaining walls) for actor anti-clipping
python scripts/qwen4_extract.py "<abs-path-to-job>"
```
`qwen4_humans.py` outputs a schema-identical `_local_humans.json` (14-element smoothed rows, circular yaw interpolation, no `--max-people` cap, no short-track dropping). **`build.py` MUST bind these real per-frame trajectories** (applying unified ground-plane clamping and `cam_rel_rot()` on top) — never discard `_local_humans.json` to hand-place static standing proxies. `pass_3qa.py` rejects `uses_local_humans=false` and blanket `align_overrides` (`>= 3` core axes).

### 3. Write Clean `build.py` & Render Preview
1. Read [scripts/pipeline/prompts/build.md](scripts/pipeline/prompts/build.md), [scripts/pipeline/prompts/验收基线.md](scripts/pipeline/prompts/验收基线.md), and [references/hard-redlines.md](references/hard-redlines.md).
2. Visually inspect key source frames for every shot (for long shots `>= 100` frames or large pans `|yaw| > 10°`, inspect **start / 1/4 / mid / 3/4 / end**).
3. Write `<job>/build.py` using the 3 reference JSONs + `_qwen4_layout.json` (if present) + visual inspection (do not copy rigid templates). **5 Golden Layout & Staging Rules**:
   - **Rule 1 — Semantic groups + primary actors + distant crowd focus-orientation (never dump raw 2D bbox soup)**: Separate lead/interactive actors (accurate trajectories, actions, facing) from crowd queues/lines (modeled as cohesive 3D rows grounded on the same plane with clean full 10-part rigs). Never miss distant crowds (e.g. aerial shots or wall-side cheer rows) just because a 2D detector dropped them. For distant/aerial stationary crowd members (`avg_size < 16px` and `stationary=True`) where 10px crops cannot reliably resolve front/back/left/right yaw, **orient them toward the scene's primary action focal point or track centerline** (`world_yaw = atan2(fx - px, -(fy - py))` + subtle `±6°` natural variation) instead of binding noisy 10px VLM yaws.
   - **Rule 2 — Mandatory `prop_interactions` physical attachment, shared 3D anchor & lifecycle**: Every key interactive prop (umbrella, bag, stretched finish tape, held instrument) must be physically anchored to its owner's hand(s) or stretched between two actors' hands as a sagging/aligned mesh — never leave a prop floating independently beside a character. For crossing/contact interactions (breaking a finish tape, passing through a doorway, handing off a prop), **never project the prop and actor from different frames**: compute the prop's exact 3D contact anchor first (e.g. `p_mid = (p_tape_L + p_tape_R) * 0.5` from `ray_to_floor`), then derive the actor's approach and follow-through points directly from `p_mid` (`p_start = p_mid - dir * d1` → `p_mid` → `p_end`) so the trajectory mathematically passes through the prop. Every finite-duration/breakable prop MUST also have its visibility window (`key_prop_window`, setting `hide_render = True` after break/exit frame) applied **after** `key_stage_visibility(g)` so broken/finished props never remain frozen in frame.
   - **Rule 3 — Unified world ground plane + `ray_to_floor` placement + stationary world-anchor lock & fragment dedup**: Anchor every actor's feet strictly onto one shared floor plane (`pelvis.z = floor_z + 0.93 * scale`, seated `0.48 * scale`) with clear contact shadows (never rely solely on independent per-actor `0.43 * f / size` depth that causes floating midground figures). **NEVER hand-guess raw `(x, y)` world coordinates** for any supplemental visible actor or ground landmark (runners, tape holders, tents, vehicles): always measure their normalized source pixel `(x_norm, y_norm)` on key frames and project onto `floor_z` via `ray_to_floor(g, frame, x_norm, y_norm, floor_z)` (`core.ray()` plane intersection) so they land pixel-exact in frame. For dense shoulder-to-shoulder background cheer queues where a 2D VLM misses tight neighbors, project the row's start and end via `ray_to_floor` and interpolate evenly by real head count. For **stationary actors revealed by a camera pan** (`stationary=true` / `walking=false`), sample their world anchor ONLY over actual observed frames (`obs_lo..obs_hi`, never clamped extrapolations), **deduplicate/merge temporally disjoint broken stationary fragments** (`overlap <= 2` frames and `<= 1.5°` in `qwen4_humans.py` — NEVER merge two co-existing neighbors visible in the same frames, and never push duplicate fragments apart into phantom crowds), and lock their 3D world `(X, Y, Z)` in `build.py` (while still animating head/arm/torso motion) so the camera pan reveals them smoothly with zero entry/exit depth-pop, drift, or vertical bounce. Keep crowd rows uniformly colored by faction/group and keep lead actor colors stable across shots.
   - **Rule 3b — Multi-person duplicate-track audit & anti-clipping clearance**: Before binding tracks from a `--merge-yolo` `_local_humans.json` in `build.py`, print/check same-frame nearest-neighbor pairs between `s*_a*` (YOLO) and `s*_q*` (Qwen4) and skip confirmed ghost double-tracks or tiny short-lived hand/hair fragments so they never spawn overlapping double-heads. For non-contact multi-person interactions (walking side-by-side, talking, dancing in rows), enforce a minimum pelvis XY separation (`>= 0.55 * max(scale)`) and keep forearms/props clear of neighbors' torsos/heads; for shared furniture/stairs/props, establish the supporting world anchor first and constrain all participating actors relative to it.
   - **Rule 4 — No artificial actor caps or short-track filters**: Never impose `--max-people` caps or short-track (`a_hi - a_lo < N`) filters that erase subtle gestures, quick entries, clapping, or distant visible subjects.
   - **Rule 5 — Full-pan background continuity, `linear_landmarks` polylines & Depth Pro 2 3D discipline (`|yaw| > 10°`)**: Anchor large-pan environments (tents, bent/curved roads, retaining slopes, guardrails, hills, vehicles, tree lines) jointly across **start + mid + end** frames using the Depth Pro 2 3D-lifted `background_objects`, `linear_landmarks`, `obstacles_3d`, `open_zones`, and `vegetation_style` from `_qwen4_layout.json` + `_local_scene.json`. **NEVER invent synthetic polar circular arcs `r(theta)` for guardrails, roads, curbs, or coastlines** — construct them directly as 3D polylines from `_qwen4_layout.json`'s `linear_landmarks` (or 4–6 source pixels projected via `ray_to_floor()`, explicitly including every visible bend/inflection point). Strictly respect `open_zones` (never place giant spherical tree blobs or fake slabs over open sky/sea behind tents/roads), keep vehicles/tents/furniture at their real metric 3D coordinates, and enforce actor clearance against `obstacles_3d` and adjacent actors (no table/van/wall/arm clipping).
   - **Priority rule — Source video visual > `_local_*.json`**: Whenever visual inspection shows a conflict, override `build.py` to match the source video and record `override_reason` in `vqa_verdict.json` (and matching keyed reason in `<job>/align_overrides.json` when needed to unblock `align_gate.py`).
   - Call per-actor visibility windowing (`key_actor_window`) **after** `key_stage_visibility(g)` so stage-level keyframes do not overwrite actor active ranges.
4. Execute `build` and `preview` using the portable pipeline wrapper (do **not** use `uv run`):

```bash
python scripts/route1_pipeline.py build "<abs-path-to-job>"
python scripts/route1_pipeline.py preview "<abs-path-to-job>" --workers auto
```

### 4. Automated Alignment Gate + Real Multimodal 3-Role Strict QA (`visual` / `geometry` / `lead`)
- **Never auto-sign QA with hardcoded text.** Every job must pass the real 4-step gate before final rendering:
  1. **Automated alignment + camera-direction + facing-direction + temporal-jitter gate** (checks projected heads vs `_local_humans.json`, head-to-hip size ratio, `avg_bbox` vs `avg_size` inversion, **camera matrix `M.T` transpose / pan-tilt direction**, **shoulder-width vs `body_yaw` 180° front/back facing inversions**, **and `temporal_jitter_check` for edge-entry/exit depth/vertical pop and high-frequency lateral/torso sway**):

```bash
python scripts/align_gate.py "<abs-path-to-job>"
```

     Exit code `1` (`CRITICAL`: `camera_check.suspect`, `facing_check.suspect`, `zero_vis >= 10%`, `severe_missing (orig>=2, rend<=orig-2) >= 15%`, `mean_err >= 18%` / `bad_pos >= 35%`, or `logErr >= 0.55` / `bad_size >= 35%`) **blocks QA** until `build.py` is fixed and `preview` is re-run. If a `CRITICAL` trigger is caused by a **verified extractor defect** (e.g., non-human CU false positive, inverted `body_yaw`, flattened subtle motion, or wrong `sz`), add an explicit auditable entry (`{"<key>": {"reason": "<>=6 chars explaining source conflict>"}}`, keys: `missing`/`zero_vis`/`severe_missing`/`pos`/`size`/`facing`/`camera`/`roll`) to `<job>/align_overrides.json` or `vqa_verdict.json` (`align_overrides`) so the override is logged in `applied_overrides` instead of silently bypassing the gate.
  2. **Generate dense 0.4s / 0.2s per-shot multimodal comparison sheets** (top = original, bottom = previz; **0.4s** interval for normal/slow shots, **0.2s** interval for fast/large-pan shots `|yaw| > 25°` or `|pitch| > 15°`, auto-split into 6-column sheets `vqa_shot_XX_p01.jpg`, ...):

```bash
python scripts/visual_qa_pack.py "<abs-path-to-job>"
```

     Outputs `audit/<latest>/vqa_shot_*.jpg`, `vqa_manifest.json`, and a `PENDING` `vqa_verdict.template.json`.
     **Pre-BlindQA gate**: Run `python scripts/precheck_gate.py "<abs-path-to-job>"` to verify BOTH `align_gate.py` (exit 0 or audited `align_overrides.json`) AND zero severe persistent BVHTree actor-actor clipping (`>= 15` frames in `audit/<latest>/frames.json`) **before** spawning the blind reviewer subagent, so BlindQA rounds are never wasted on mechanical blockers that `pass_3qa.py` will reject.
  3. **Zero-Skipped-Sheets Independent Blind Multimodal QA (NEVER self-approve!)**:
     - The agent that wrote or patched `build.py` **MUST NOT** inspect and self-sign `vqa_verdict.json` in the same context. Always spawn a **fresh, read-only blind reviewer subagent** (Antigravity: `invoke_subagent` with `research` role; Codex/Claude Code: separate subagent or fresh session).
     - **Zero-skipping rule**: Provide **100% of the sheets listed in `vqa_manifest.json`** (NEVER omit parts). `pass_3qa.py` automatically rejects any verdict missing even a single sheet.
     - **Strict blind-isolation contract**:
       - **Provide ONLY**: ALL `audit/<latest>/vqa_shot_*.jpg` paths from `vqa_manifest.json`, [references/hard-redlines.md](references/hard-redlines.md), and the `project_sha256` / `preview_sha256` / `audit_sha256` values.
       - **NEVER provide**: `build.py` source code, prior patch notes/justifications, or `align_gate` pass scores (prevents automation bias and self-review leniency).
     - **Mandatory rejection triggers**: Any `major` defect (fake flat gray wall / missing architecture, floating or sunken feet, wrong pan/tilt direction, visor front/back inversion, **left-to-right actor order swap / wrong-side placement or premature crossing across `>= 2` sampled frames**, **missing live motion / static standing proxies where source actors are walking, running, hugging, or bending**, missing key actors/props, floating unattached held prop, or obvious torso/arm clipping) or any score `< 90` **must** return `"patch"` or `"rebuild_shot"` with concrete `frame + region + defect`.
     - **Anti-dilution batching & L→R ordering check**: For jobs with `> 10` sheets, split blind QA into focused batches (or per-shot passes). On multi-actor sheets, require the blind reviewer to explicitly compare **source L→R order vs previz L→R order** (including relative adult/child scale) before passing; isolate verified non-human extractor false positives per track in `track_exclusions.json` instead of writing job-wide `pos`/`facing`/`size` overrides.
     - **Shot-level re-review loop (with visual handoff & author self-probe)**:
       - Repair MUST operate at the **shot unit** (`action != "pass"`): pass the authoring agent ONLY the rejected shot indices/frame ranges AND the **exact absolute paths of the failing `vqa_shot_XX_*.jpg` sheets** so it inspects them visually before editing (never send text-only defect notes). Already-passed shots are frozen and MUST NOT be touched.
       - Before running a full 4-minute preview, the authoring agent MUST do a **fast single-frame visual self-probe inner loop (3–5 iterations allowed until visually aligned!)**: `blender -b 工程文件.blend -f <frame+1>` (~3–10 s/iter) → inspect PNG via `read_file` side-by-side with `frames/XXXX.jpg` → adjust boldly (do not make timid `0.1 m` nudges when an actor is clearly floating/misaligned by `> 0.5 m`!) → repeat 3–5 times until framing, upward/downward pitch, `core.rot` pitch/roll/lying sign convention, ground contact, and occlusion match visually. Only THEN run full `preview` + `visual_qa_pack.py`. Self-probing is strictly for authoring debug — never for signing `vqa_verdict.json`.
       - After full `preview` + `visual_qa_pack.py`, spawn a **new** blind reviewer subagent (do not reuse the previous reviewer context). Escalate to `rebuild_shot` after 2 consecutive failed `patch` rounds.
     - Only when every shot returns `"pass"` and all 4 integer scores (`motion` / `framing` / `camera` / `physics`) are `>= 90`, write `<job>/vqa_verdict.json` with a real `reviewer` ID, matching sha256 hashes, `inspected_sheets`, concrete visual `summary` (`>= 8` chars), and `override_reason` where applicable.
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
- **Always export QA comparison sheets after QA passes**: Copy every `audit/<latest>/vqa_shot_*.jpg` sheet (along with `probe_compare.jpg`, `vqa_manifest.json`, and `vqa_verdict.json`) into `<delivery-root>/qa_sheets/` so all final deliverables and visual QA evidence live together in one directory.

---

## Dynamic Hardware-Aware Concurrency (Maximize Safe Throughput)

Before launching a batch or scaling up concurrent jobs, **always probe the live hardware environment** (CPU cores/utilization, RAM usage, GPU VRAM & utilization) and maximize concurrency safely from actual headroom rather than using fixed guesses:

```bash
python scripts/hardware_probe.py --json
```

Use its `recommendations` to drive concurrency across each stage, and **re-probe between batch waves** when load changes (e.g. a local VLM starts/stops or another job finishes):

- **Extraction (`extract_concurrency`)**: Scales with per-GPU free VRAM (vs ~4.5 GB FP32 SAM2 peak + reserve), live GPU utilization, usable RAM (~3.5 GB/job), and free CPU cores. Automatically drops to `1` when sharing a GPU with a resident local VLM or when GPU utilization `>= 85%`, and scales up aggressively when GPU/RAM/CPU are idle.
- **Blender OptiX rendering (`render_gpu_jobs` / `render_workers_per_gpu`)**: `route1_pipeline.py` serializes GPU renders per `_gpu.lock` and defaults to `--workers auto`, which invokes `hardware_probe.py` at launch to pick `1–4` workers based on live VRAM, GPU utilization, RAM, and CPU headroom.
- **Agent code-writing / Blind QA (`agent_qa_concurrency`)**: Scales up dynamically to the maximum safe count supported by live free CPU cores and usable RAM (respecting API rate limits). **Recommended batch pipeline**: keep a lightweight coordinator dispatching 4 overlapping pools per isolated `<job>` directory: (1) **Extract** (`extract_camera.py` + `qwen4_humans.py` / `qwen4_extract.py`), (2) **Authoring** (`build.py` subagent), (3) **GPU Render** (`_gpu.lock` via `route1_pipeline.py preview --workers auto`), and (4) **Blind QA** (fresh read-only subagent inspecting `vqa_shot_*.jpg` — uses zero VRAM and overlaps freely with extraction and rendering). Jobs rejected by Blind QA loop back to Authoring (`rebuild_shot` after 2 failed `patch` rounds) and are re-checked by a **new** blind reviewer subagent; passed jobs proceed to final 1080p rendering.
