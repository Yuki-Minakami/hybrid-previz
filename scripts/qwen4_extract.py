#!/usr/bin/env python3
"""Optional local Qwen4 (OpenAI-compatible VLM, e.g. basalt.exe) scene, background-3D & actor layout extractor.

Reads key source frames per shot (start / 1/4 / mid / 3/4 / end) plus _local_camera.json,
_local_humans.json, and Depth Pro 2 metric depth maps (_local_depth/shotXX_*_metric.npz),
and writes <job>/_qwen4_layout.json with:
- Structured background_objects with 2D bboxes, primitive shapes, vegetation_style, and open_zones
- Automatic Depth Pro 2 3D lifting (world_xyz_m, size_wdh_m, dep_m) for every background object
- Automatic obstacles_3d list (solid tables, chairs, vehicles, retaining walls) for actor anti-clipping
- Actor groups, prop_interactions, pan_background_anchors, and spatial_redlines

Zero hardcoded personal paths. Configured via CLI flags or env vars:
  BAIMO_VLM_URL   (default: http://127.0.0.1:8080/v1)
  BAIMO_VLM_MODEL (default: qwen4)
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

CORE_W = 432.0
ROOT_CAMERA_BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
SIGN = np.diag([1.0, -1.0, -1.0])


def _b64_jpeg(img: Image.Image, quality: int = 88) -> str:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_shot_strip(frames_dir: Path, indices: list[int], width: int, height: int) -> Image.Image:
    """Build a labeled contact sheet with 432px coordinate ticks on start, mid, and end frames."""
    cols = 3 if len(indices) >= 5 else len(indices)
    rows = (len(indices) + cols - 1) // cols
    tw = 432
    th = max(180, round(tw * height / max(1, width)))
    sheet = Image.new("RGB", (cols * tw, rows * (th + 22)), (28, 30, 32))
    dr = ImageDraw.Draw(sheet)
    grid_positions = {0, len(indices) // 2, len(indices) - 1}
    for k, idx in enumerate(indices):
        fp = frames_dir / f"{idx:04d}.jpg"
        if not fp.is_file():
            continue
        im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        if k in grid_positions:
            gd = ImageDraw.Draw(im)
            for gx in range(0, tw, 72):
                gd.line([(gx, 0), (gx, th)], fill=(255, 255, 0), width=1)
                gd.text((gx + 2, 2), str(gx), fill=(255, 255, 0))
            for gy in range(0, th, 65):
                gd.line([(0, gy), (tw, gy)], fill=(0, 255, 255), width=1)
                gd.text((2, gy + 2), str(gy), fill=(0, 255, 255))
        x = (k % cols) * tw
        y = (k // cols) * (th + 22)
        sheet.paste(im, (x, y))
        dr.text((x + 6, y + th + 4), f"f{idx:04d}", fill=(255, 255, 255))
    return sheet


def _call_vlm(endpoint: str, model: str, system_prompt: str, user_text: str, image_b64: str, timeout: int, max_tokens: int) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image_b64}},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def _extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    raw = m.group(1) if m else text
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(raw[start : end + 1])
    raise ValueError(f"Model did not return valid JSON:\n{text[:600]}")


def _load_shot_metric_depths(job: Path, shot_idx: int) -> list[tuple[int, np.ndarray, float]]:
    """Load Depth Pro 2 metric .npz maps saved by extract_scene.py for this shot."""
    depth_dir = job / "_local_depth"
    if not depth_dir.is_dir():
        return []
    entries: list[tuple[int, np.ndarray, float]] = []
    for tag in ("start", "mid", "end"):
        fp = depth_dir / f"shot{shot_idx:02d}_{tag}_metric.npz"
        if not fp.is_file():
            continue
        try:
            d = np.load(fp)
            entries.append((int(d["frame"]), np.asarray(d["depth"], dtype=np.float32), float(d["focallength_px"])))
        except Exception:
            continue
    return entries


def _lift_background_objects_3d(
    bg_objs: list[dict],
    depth_entries: list[tuple[int, np.ndarray, float]],
    cam_mats: list | None,
    core_h: float,
) -> tuple[list[dict], list[dict]]:
    """Lift Qwen4 2D background_objects bboxes into metric 3D world coords using Depth Pro 2."""
    if not bg_objs or not depth_entries:
        return bg_objs, []

    obstacles_3d: list[dict] = []
    for obj in bg_objs:
        if not isinstance(obj, dict):
            continue
        bb = obj.get("bbox_px")
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in bb[:4]]
        except (TypeError, ValueError):
            continue
        if x1 <= x0 + 2.0 or y1 <= y0 + 2.0:
            continue

        # Pick nearest Depth Pro 2 keyframe for this object's frame_idx
        f_req = obj.get("frame_idx")
        if isinstance(f_req, (int, float)):
            fr, dmap, f_px = min(depth_entries, key=lambda e: abs(e[0] - int(f_req)))
        else:
            fr, dmap, f_px = depth_entries[len(depth_entries) // 2]

        dh, dw = dmap.shape[:2]
        # Sample inner 70% of bbox to avoid background bleed around edges
        cx_px = 0.5 * (x0 + x1)
        cy_px = 0.5 * (y0 + y1)
        bw_px = max(4.0, x1 - x0)
        bh_px = max(4.0, y1 - y0)
        ix0 = max(0, int((cx_px - bw_px * 0.35) * dw / CORE_W))
        ix1 = min(dw, max(ix0 + 1, int((cx_px + bw_px * 0.35) * dw / CORE_W)))
        iy0 = max(0, int((cy_px - bh_px * 0.35) * dh / core_h))
        iy1 = min(dh, max(iy0 + 1, int((cy_px + bh_px * 0.35) * dh / core_h)))

        patch = dmap[iy0:iy1, ix0:ix1]
        fin = patch[np.isfinite(patch) & (patch > 0.3) & (patch < 150.0)]
        if fin.size < 4:
            obj["is_sky_or_far"] = True
            continue

        dep_m = float(np.median(fin))
        dep_p25 = float(np.percentile(fin, 25))
        dep_p75 = float(np.percentile(fin, 75))
        depth_span_m = max(0.35, min(12.0, (dep_p75 - dep_p25) * 1.6))

        # Ray direction in shot-local world frame (applying core.optical convention: M already pre-transpose)
        ray_cam = np.array([(cx_px - CORE_W * 0.5) / f_px, (core_h * 0.5 - cy_px) / f_px, -1.0], dtype=float)
        if cam_mats and 0 <= fr < len(cam_mats):
            M = np.array(cam_mats[fr], dtype=float)
            op = ROOT_CAMERA_BASIS @ M @ SIGN
            world_pt = op @ (ray_cam * dep_m)
        else:
            world_pt = np.array([ray_cam[0] * dep_m, dep_m, ray_cam[1] * dep_m], dtype=float)

        w_m = bw_px / f_px * dep_m
        h_m = bh_px / f_px * dep_m
        obj["lifted_frame"] = fr
        obj["dep_m"] = round(dep_m, 2)
        obj["world_xyz_m"] = [round(float(world_pt[0]), 2), round(float(world_pt[1]), 2), round(float(world_pt[2]), 2)]
        obj["size_wdh_m"] = [round(w_m, 2), round(depth_span_m, 2), round(h_m, 2)]

        if obj.get("solid_obstacle"):
            obstacles_3d.append({
                "name": str(obj.get("name", "obstacle")),
                "category": str(obj.get("category", "prop")),
                "shape": str(obj.get("shape", "box")),
                "world_xyz_m": obj["world_xyz_m"],
                "size_wdh_m": obj["size_wdh_m"],
                "dep_m": obj["dep_m"],
            })

    return bg_objs, obstacles_3d


def _lift_linear_landmarks_3d(
    linear_landmarks: list[dict],
    depth_entries: list[tuple[int, np.ndarray, float]],
    cam_mats: list | None,
    core_h: float,
) -> list[dict]:
    """Lift Qwen4 2D polyline landmarks (guardrails, road edges, curbs, wall bases) into metric 3D polylines."""
    if not linear_landmarks or not depth_entries:
        return linear_landmarks

    for lm in linear_landmarks:
        if not isinstance(lm, dict):
            continue
        pts_px = lm.get("points_px")
        if not isinstance(pts_px, list) or len(pts_px) < 2:
            continue
        f_req = lm.get("frame_idx")
        if isinstance(f_req, (int, float)):
            fr, dmap, f_px = min(depth_entries, key=lambda e: abs(e[0] - int(f_req)))
        else:
            fr, dmap, f_px = depth_entries[len(depth_entries) // 2]
        dh, dw = dmap.shape[:2]
        pts_3d = []
        pts_norm = []
        for pt in pts_px:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                continue
            pts_norm.append([round(px / CORE_W, 4), round(py / max(1.0, core_h), 4)])
            ix = int(np.clip(px * dw / CORE_W, 0, dw - 1))
            iy = int(np.clip(py * dh / core_h, 0, dh - 1))
            patch = dmap[max(0, iy - 3):min(dh, iy + 4), max(0, ix - 3):min(dw, ix + 4)]
            fin = patch[np.isfinite(patch) & (patch > 0.3) & (patch < 150.0)]
            if fin.size < 2:
                continue
            dep_m = float(np.median(fin))
            ray_cam = np.array([(px - CORE_W * 0.5) / f_px, (core_h * 0.5 - py) / f_px, -1.0], dtype=float)
            if cam_mats and 0 <= fr < len(cam_mats):
                M = np.array(cam_mats[fr], dtype=float)
                op = ROOT_CAMERA_BASIS @ M @ SIGN
                wpt = op @ (ray_cam * dep_m)
            else:
                wpt = np.array([ray_cam[0] * dep_m, dep_m, ray_cam[1] * dep_m], dtype=float)
            pts_3d.append([round(float(wpt[0]), 2), round(float(wpt[1]), 2), round(float(wpt[2]), 2)])
        lm["lifted_frame"] = fr
        if pts_norm:
            lm["points_norm"] = pts_norm
        if len(pts_3d) >= 2:
            lm["points_world_xyz_m"] = pts_3d
    return linear_landmarks


SYSTEM_PROMPT = """You are a senior 3D previz / layout & environment supervisor analyzing film source frames for Blender blockout reconstruction.
Output ONLY a valid JSON object (no markdown commentary outside JSON).
Give EQUAL priority to accurate 3D BACKGROUND ARCHITECTURE / ENVIRONMENT and ACTORS:
1. Background geometry & negative space: list EVERY major background structure (tents, tables, chairs, vehicles, guardrails, retaining walls/slopes, buildings, roads, sea, trees) with its exact 2D bbox_px [x0,y0,x1,y1] in the 432px grid, geometric primitive shape (gable_tent|box|sloped_plane|slender_tree|low_shrub|box_van|guardrail|flat_plane), and whether it is a solid_obstacle that actors must NOT clip into.
2. Linear landmarks (CRITICAL for roads, guardrails, curbs, coastlines, retaining-wall bases): NEVER approximate bent or multi-segment roads/guardrails as a single circular arc! Trace their exact 2D polyline `points_px` (4 to 8 ordered [x, y] vertices in the 432px grid) explicitly capturing every visible bend, elbow, corner, or slope change.
3. Open zones & vegetation discipline: explicitly list open_zones (open sky, sea, clear road) where NO invented walls, billboards, or oversized green tree blobs may be placed, and specify vegetation_style (none|sparse_slender|low_shrubs|moderate_trees|dense_forest) + exact side placement.
4. Actors & props: separate lead/interactive actors from cohesive crowd queues; always specify prop_interactions ({prop, owner, hand, attach_mode}); impose NO upper count limit.
5. Large pans (|yaw| > 10 deg): anchor background structures across start + mid + end frames.
Use concise, concrete values. All ratios in [0, 1]."""


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract Qwen4 semantic + Depth Pro 2 3D background & actor layout blueprint.")
    ap.add_argument("job", type=Path, help="Path to job directory")
    ap.add_argument("--endpoint", default=os.environ.get("BAIMO_VLM_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("BAIMO_VLM_MODEL", "qwen4"))
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--shots", default="", help="Optional comma-separated shot indices to analyze")
    args = ap.parse_args()

    job = args.job.resolve()
    src = json.loads((job / "source.json").read_text("utf-8-sig"))
    frames_dir = job / "frames"
    w_src, h_src = int(src["width"]), int(src["height"])
    core_h = CORE_W * h_src / float(max(1, w_src))
    n_frames = int(src["num_frames"])
    starts = sorted(set(int(x) for x in src["starts"]))
    spans = []
    for k, lo in enumerate(starts):
        hi = (starts[k + 1] - 1) if k + 1 < len(starts) else (n_frames - 1)
        spans.append((k, lo, hi))

    cam_data = {}
    cam_shots = {}
    if (job / "_local_camera.json").is_file():
        cam_data = json.loads((job / "_local_camera.json").read_text("utf-8"))
        for sh in cam_data.get("shots", []):
            cam_shots[int(sh["index"])] = sh
    cam_mats = cam_data.get("matrices")

    hum_shots = {}
    if (job / "_local_humans.json").is_file():
        for sh in json.loads((job / "_local_humans.json").read_text("utf-8")).get("shots", []):
            hum_shots[int(sh["index"])] = sh

    scene_shots = {}
    if (job / "_local_scene.json").is_file():
        for sh in json.loads((job / "_local_scene.json").read_text("utf-8")).get("shots", []):
            scene_shots[int(sh["index"])] = sh

    selected = {int(x) for x in args.shots.split(",") if x.strip()} if args.shots.strip() else None

    out = {
        "provider": "local_qwen4_depthpro2",
        "endpoint": args.endpoint,
        "model": args.model,
        "shots": [],
    }

    print(f"[qwen4_extract] endpoint={args.endpoint} model={args.model} shots={len(spans)}", flush=True)
    for si, lo, hi in spans:
        if selected is not None and si not in selected:
            continue
        length = hi - lo + 1
        if length >= 80:
            idxs = sorted({lo, lo + length // 4, lo + length // 2, lo + (3 * length) // 4, hi})
        else:
            idxs = sorted({lo, (lo + hi) // 2, hi})
        strip = _build_shot_strip(frames_dir, idxs, w_src, h_src)
        b64 = _b64_jpeg(strip)

        cam_info = cam_shots.get(si, {})
        hum_info = hum_shots.get(si, {})
        sc_info = scene_shots.get(si, {})
        mb = sc_info.get("metric_background", {})
        yolo_count = len(hum_info.get("actors", []))

        dp2_hint = ""
        if mb:
            dp2_hint = (
                f"Depth Pro 2 prior — dp2_focal_px={mb.get('dp2_focal_px')}, sky_ratio={mb.get('sky_ratio')}, "
                f"horizon_y={mb.get('horizon_y_norm')}, region_depths_m={mb.get('region_depths_m')}.\n"
            )

        user_text = (
            f"Shot {si}: frames {lo}..{hi} ({length}f). Sampled frames in sheet: {idxs} "
            f"(start/mid/end frames have yellow/cyan 432x{round(core_h)} pixel grid).\n"
            f"CV prior — camera yaw_span={cam_info.get('yaw_span_deg')}, pitch_span={cam_info.get('pitch_span_deg')}, "
            f"static_locked={cam_info.get('static_locked')}; YOLO detected {yolo_count} actor tracklets.\n"
            f"{dp2_hint}"
            "Return JSON with keys:\n"
            '{"shot_index": int, "environment_type": str, "camera_angle": str, "camera_motion": str, '
            '"horizon_y_ratio": float, "floor_coverage_ratio": float, "sky_or_sea_ratio": float, '
            '"road_or_floor_direction": str, "left_background": str, "right_background": str, "far_background": str, '
            '"vegetation_style": "none|sparse_slender|low_shrubs|moderate_trees|dense_forest", '
            '"vegetation_placement": str, '
            '"open_zones": [str], '
            '"background_objects": [{"name": str, "category": "tent|table|chair|vehicle|wall|slope|guardrail|road|tree|building|sea|sky|prop", '
            '"shape": "gable_tent|box|sloped_plane|slender_tree|low_shrub|box_van|guardrail|flat_plane", '
            '"frame_idx": int, "bbox_px": [x0, y0, x1, y1], "solid_obstacle": bool, "note": str}], '
            '"linear_landmarks": [{"name": str, "kind": "guardrail|road_edge|curb|wall_base|coastline|fence", '
            '"frame_idx": int, "points_px": [[x, y], ...], "has_bend": bool, "note": str}], '
            '"key_landmarks": [{"name": str, "x_px": int, "y_px": int, "depth_tier": "near|mid|far", "note": str}], '
            '"actor_groups": [{"group": str, "faction_color": str, "approx_count": int, "depth_tier": "near|mid|far", "facing": str, "action": str, "x_range_norm": [float, float], "y_foot_norm": float, "likely_missed_by_yolo": bool}], '
            '"prop_interactions": [{"prop": str, "owner": str, "hand": "L|R|both|between_actors", "attach_mode": "hold|carry|stretch_between", "visible_frames": str}], '
            '"pan_background_anchors": [{"structure": str, "start_frame_pos": str, "end_frame_pos": str}], '
            '"spatial_redlines": [str]}'
        )
        print(f"  -> Shot {si} [{lo}..{hi}] (yolo={yolo_count})...", flush=True)
        try:
            raw = _call_vlm(args.endpoint, args.model, SYSTEM_PROMPT, user_text, b64, args.timeout, args.max_tokens)
            parsed = _extract_json(raw)
            parsed.setdefault("shot_index", si)
            parsed["start"] = lo
            parsed["end"] = hi
            parsed["yolo_track_count"] = yolo_count

            # Lift Qwen4 2D background_objects & linear_landmarks polylines into true metric 3D using Depth Pro 2!
            depth_entries = _load_shot_metric_depths(job, si)
            bg_objs = parsed.get("background_objects") or []
            lifted_objs, obstacles_3d = _lift_background_objects_3d(bg_objs, depth_entries, cam_mats, core_h)
            lin_lms = _lift_linear_landmarks_3d(parsed.get("linear_landmarks") or [], depth_entries, cam_mats, core_h)
            parsed["background_objects"] = lifted_objs
            parsed["linear_landmarks"] = lin_lms
            parsed["obstacles_3d"] = obstacles_3d
            parsed["depth_pro_2_lifted"] = bool(depth_entries)

            out["shots"].append(parsed)
            n_lifted = sum(1 for o in lifted_objs if isinstance(o, dict) and "world_xyz_m" in o)
            print(
                f"     OK env={parsed.get('environment_type')} veg={parsed.get('vegetation_style')} "
                f"bg_objs={len(lifted_objs)} (3d_lifted={n_lifted}) obstacles={len(obstacles_3d)} "
                f"open_zones={len(parsed.get('open_zones', []))}",
                flush=True,
            )
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"     ERROR Shot {si}: {exc}", file=sys.stderr, flush=True)
            return 1

    out_path = job / "_qwen4_layout.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qwen4_extract] SAVED {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
