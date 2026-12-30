#!/usr/bin/env python3
"""Drop-in replacement for YOLO (extract_humans.py) using local Qwen4 vision (e.g. basalt.exe).

Detects and tracks all visible actors (including distant aerial crowds, tape holders, runners,
and partially occluded foreground figures) across keyframed samples per shot, stitches tracks
across frames, interpolates + Gaussian-smooths per-frame 14-element rows, and writes a schema-
identical <job>/_local_humans.json compatible with build.py, core.animated(), and align_gate.py.

Zero hardcoded personal paths. Configured via CLI flags or env vars:
  BAIMO_VLM_URL   (default: http://127.0.0.1:8080/v1)
  BAIMO_VLM_MODEL (default: qwen4)
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d


COLORS = [
    "red", "blue", "green", "yellow", "pink", "stone", "orange", "white",
]

FACING_TO_YAW = {
    "front": 0.0,
    "front_right": 42.0,
    "side_right": 90.0,
    "back_right": 135.0,
    "back": 180.0,
    "back_left": -135.0,
    "side_left": -90.0,
    "front_left": -42.0,
}

SYSTEM_PROMPT = """You are a precise 2D/3D human detector and tracker for film previz blockout.
Detect EVERY real visible person in the image (including distant runners, people pulling a finish tape, officials, and foreground back-view people). Do NOT invent people who are not visible.
All coordinates MUST be normalized floats in [0.0, 1.0] relative to the image width/height.
For facing relative to the camera, choose one exact value:
  front | front_right | side_right | back_right | back | back_left | side_left | front_left
Output ONLY valid JSON."""


def _b64_frame(frame_path: Path, quality: int = 85) -> str:
    im = Image.open(frame_path).convert("RGB")
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_vlm(endpoint: str, model: str, user_text: str, image_b64: str, timeout: int, max_tokens: int) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.05,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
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
    return (data["choices"][0]["message"].get("content") or "").strip()


def _extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*)\s*```", text, re.DOTALL)
    raw = m.group(1) if m else text
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e != -1 and e > s:
        try:
            return json.loads(raw[s : e + 1])
        except json.JSONDecodeError:
            pass
    # Resilient recovery for truncated dense-crowd JSON: salvage complete objects inside "people": [...]
    if s != -1 and '"people"' in raw[s:]:
        arr_start = raw.find("[", raw.find('"people"', s))
        if arr_start != -1:
            people = []
            depth = 0
            obj_start = -1
            in_str = False
            esc = False
            for idx in range(arr_start + 1, len(raw)):
                ch = raw[idx]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    if depth == 0:
                        obj_start = idx
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and obj_start != -1:
                        try:
                            people.append(json.loads(raw[obj_start : idx + 1]))
                        except json.JSONDecodeError:
                            pass
                        obj_start = -1
            if people:
                return {"people": people}
    raise ValueError(f"Invalid JSON from VLM: {text[:400]}")


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1])) + max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1e-6, ua)


def _calibrate_actors_with_depthpro2(job: Path, shot_idx: int, actors: list[dict], core_w: float, core_h: float, cam_focal: float) -> int:
    """Attach Depth Pro 2 metric_depth_m to each actor and fix extreme sz/depth inversions."""
    depth_dir = job / "_local_depth"
    if not depth_dir.is_dir():
        return 0
    entries: list[tuple[int, np.ndarray, float]] = []
    for tag in ("start", "mid", "end"):
        fp = depth_dir / f"shot{shot_idx:02d}_{tag}_metric.npz"
        if fp.is_file():
            try:
                d = np.load(fp)
                entries.append((int(d["frame"]), np.asarray(d["depth"], dtype=np.float32), float(d["focallength_px"])))
            except Exception:
                continue
    if not entries:
        return 0

    calibrated = 0
    for a in actors:
        rows = a.get("rows") or {}
        if not rows:
            continue
        fks = sorted(int(k) for k in rows)
        mid_f = fks[len(fks) // 2]
        # Sample metric depth across all available keyframes that overlap this actor's active span
        dep_samples = []
        f_used = entries[0][2]
        for fr, dmap, f_px in entries:
            if not (fks[0] - 8 <= fr <= fks[-1] + 8):
                continue
            near_fk = str(min(fks, key=lambda k: abs(k - fr)))
            rv = rows[near_fk]
            dh, dw = dmap.shape[:2]
            hx, hy, sz = float(rv[0]), float(rv[1]), float(rv[2])
            # Sample upper torso/chest area below head center (robust against background bleed)
            cx = int(np.clip(hx * dw / core_w, 0, dw - 1))
            cy = int(np.clip((hy + sz * 1.1) * dh / core_h, 0, dh - 1))
            rad = max(2, int(round(sz * 0.45 * dw / core_w)))
            patch = dmap[max(0, cy - rad):min(dh, cy + rad + 1), max(0, cx - rad):min(dw, cx + rad + 1)]
            fin = patch[np.isfinite(patch) & (patch > 0.5) & (patch < 120.0)]
            if fin.size >= 4:
                dep_samples.append(float(np.median(fin)))
                f_used = f_px
        if not dep_samples:
            continue
        dep_m = float(np.median(dep_samples))
        a["metric_depth_m"] = round(dep_m, 2)
        a["dp2_focal_px"] = round(f_used, 1)
        # Gently calibrate distorted sz when heuristic 0.43*scale*f_used/sz disagrees with Depth Pro 2,
        # guarded against foreground occlusion (clamp scale_mult and respect 2D bbox height consistency)
        sc = float(a.get("scale", 1.0))
        avg_sz = float(a.get("avg_size", 20.0) or 20.0)
        heur_dep = 0.43 * sc * f_used / max(4.0, avg_sz)
        ratio = heur_dep / max(0.5, dep_m)
        if ratio > 1.45 or ratio < 0.68:
            target_sz = float(np.clip(0.43 * sc * f_used / dep_m, 4.5, 110.0))
            # Guard against foreground occlusion blowing up a distant actor's sz: cap sz by 0.42 * bbox_h
            bb = a.get("avg_bbox")
            if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                bh = max(12.0, float(bb[3]) - float(bb[1]))
                target_sz = min(target_sz, bh * 0.42)
            scale_mult = float(np.clip(0.50 + 0.50 * (target_sz / max(4.0, avg_sz)), 0.72, 1.38))
            if abs(scale_mult - 1.0) >= 0.06:
                for fk, rv in rows.items():
                    rv[2] = round(float(np.clip(rv[2] * scale_mult, 4.5, 115.0)), 2)
                a["avg_size"] = round(float(np.mean([r[2] for r in rows.values()])), 2)
                a["dp2_sz_calibrated"] = True
                calibrated += 1
    return calibrated


def _yaw_interp(frames_obs: list[int], yaws: list[float], frames_all: np.ndarray) -> np.ndarray:
    """Unwrapped circular interpolation so -179..+179 doesn't spin through 0."""
    rad = np.unwrap(np.radians(np.asarray(yaws, dtype=float)))
    interp_rad = np.interp(frames_all, np.asarray(frames_obs, dtype=float), rad)
    if len(interp_rad) >= 5:
        interp_rad = gaussian_filter1d(interp_rad, sigma=1.4)
    deg = np.degrees(interp_rad)
    return ((deg + 180.0) % 360.0) - 180.0


def _synth_arms(hx: float, hy: float, sz: float, body_yaw: float) -> list[float]:
    """Generate clean relaxed 2D elbow/wrist hints consistent with head_x, head_y, head_size, and facing."""
    sh_y = hy + sz * 1.15
    sh_half = sz * 0.62 * max(0.35, abs(math.cos(math.radians(body_yaw))))
    sgn = 1.0 if math.cos(math.radians(body_yaw)) >= 0 else -1.0
    r_ex = hx - sgn * sh_half * 1.15
    l_ex = hx + sgn * sh_half * 1.15
    r_wx = hx - sgn * sh_half * 1.05
    l_wx = hx + sgn * sh_half * 1.05
    e_y = sh_y + sz * 1.25
    w_y = sh_y + sz * 2.25
    return [r_ex, e_y, r_wx, w_y, l_ex, e_y, l_wx, w_y]


ROOT_B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
SIGN_B = np.diag([1.0, -1.0, -1.0])


def _optical_basis(cam_mats: list | None, frame_idx: int) -> np.ndarray | None:
    if not cam_mats or frame_idx < 0 or frame_idx >= len(cam_mats):
        return None
    return ROOT_B @ np.asarray(cam_mats[frame_idx], dtype=np.float64) @ SIGN_B


def _cam_yaw_deg(op_mat: np.ndarray) -> float:
    look = -op_mat[:, 2]
    return math.degrees(math.atan2(float(look[0]), float(look[1])))


def _predict_cam_compensated_xy(
    hx_norm: float,
    hy_norm: float,
    f_prev: int,
    f_curr: int,
    cam_mats: list | None,
    core_w: float,
    core_h: float,
    f_cam: float,
) -> tuple[float, float]:
    """Reproject a normalized 2D point from f_prev to f_curr using exact 3D camera rotation."""
    op1 = _optical_basis(cam_mats, f_prev)
    op2 = _optical_basis(cam_mats, f_curr)
    if op1 is None or op2 is None:
        return hx_norm, hy_norm
    px = hx_norm * core_w
    py = hy_norm * core_h
    v_cam1 = np.array([(px - core_w * 0.5) / f_cam, (core_h * 0.5 - py) / f_cam, -1.0], dtype=np.float64)
    v_w = op1 @ v_cam1
    v_cam2 = op2.T @ v_w
    if v_cam2[2] >= -0.15:
        return hx_norm, hy_norm
    pred_px = core_w * 0.5 + (v_cam2[0] / (-v_cam2[2])) * f_cam
    pred_py = core_h * 0.5 - (v_cam2[1] / (-v_cam2[2])) * f_cam
    return float(pred_px / core_w), float(pred_py / core_h)


def _detect_world_moving_actors(
    actors: list[dict],
    cam_mats: list | None,
    core_w: float,
    core_h: float,
    f_cam: float,
    fps: float,
    min_rel_ang_deg_s: float = 4.5,
    min_rel_ang_deg: float = 3.2,
) -> int:
    """Promote distant/aerial actors to walking=True when their unit-ray angular motion exceeds background crowd drift.

    Using unit-sphere ray angular velocity (deg/s) is depth-independent, so stationary spectators at 10m and 20m
    share the exact same residual camera-pitch drift, while true runners/walkers stand out cleanly.
    """
    if not cam_mats or len(actors) < 2:
        return 0
    vel_records = []
    for a in actors:
        rows = a.get("rows") or {}
        fks = sorted(int(k) for k in rows)
        if len(fks) < 10:
            vel_records.append(None)
            continue
        rays = []
        for fr in fks:
            op = _optical_basis(cam_mats, fr)
            if op is None:
                continue
            rv = rows[str(fr)]
            px, py = float(rv[0]), float(rv[1])
            ray = op @ np.array([(px - core_w * 0.5) / f_cam, (core_h * 0.5 - py) / f_cam, -1.0], dtype=np.float64)
            n = float(np.linalg.norm(ray))
            if n > 1e-9:
                rays.append((fr, ray / n))
        if len(rays) < 10:
            vel_records.append(None)
            continue
        dt_tot = max(0.2, (rays[-1][0] - rays[0][0]) / max(1.0, fps))
        dr = (rays[-1][1] - rays[0][1]) / dt_tot
        vel_records.append((dr, dt_tot))

    valid_vs = [v[0] for v in vel_records if v is not None]
    if len(valid_vs) < 3:
        return 0
    med_dr = np.median(np.asarray(valid_vs, dtype=np.float64), axis=0)
    promoted = 0
    for a, rec in zip(actors, vel_records):
        if rec is None or a.get("walking") or a.get("seated"):
            continue
        dr, dt_tot = rec
        rel_ang_deg_s = math.degrees(float(np.linalg.norm(dr - med_dr)))
        rel_ang_deg = rel_ang_deg_s * dt_tot
        if rel_ang_deg_s >= min_rel_ang_deg_s and rel_ang_deg >= min_rel_ang_deg:
            a["walking"] = True
            a["stationary"] = False
            a["walk_mag"] = round(float(np.clip(rel_ang_deg_s / 10.0, 0.55, 0.95)), 2)
            a["motion_promoted"] = True
            promoted += 1
    return promoted


def _dedup_world_stationary_fragments(
    actors: list[dict],
    cam_mats: list | None,
    core_w: float,
    core_h: float,
    f_cam: float,
    merge_ang_deg: float = 1.5,
    max_overlap_frames: int = 2,
) -> tuple[list[dict], int]:
    """Merge temporally disjoint broken stationary crowd fragments projecting to the same 3D world ray.

    STRICT TEMPORAL-OVERLAP GUARD: Two tracks that co-exist in >= 3 frames are two distinct real
    shoulder-to-shoulder neighbors and are NEVER merged. Only disjoint broken fragments (overlap <= 2)
    within <= 1.5 deg are merged into the primary track.
    """
    if not cam_mats or len(actors) < 2:
        return actors, 0

    def _med_world_ray(a: dict) -> np.ndarray | None:
        rows = a.get("rows") or {}
        fks = sorted(int(k) for k in rows)
        if not fks:
            return None
        rays = []
        for fr in fks:
            op = _optical_basis(cam_mats, fr)
            if op is None:
                continue
            rv = rows[str(fr)]
            ray = op @ np.array([(float(rv[0]) - core_w * 0.5) / f_cam, (core_h * 0.5 - float(rv[1])) / f_cam, -1.0], dtype=np.float64)
            n = float(np.linalg.norm(ray))
            if n > 1e-9:
                rays.append(ray / n)
        if not rays:
            return None
        m = np.median(np.asarray(rays, dtype=np.float64), axis=0)
        mn = float(np.linalg.norm(m))
        return (m / mn) if mn > 1e-9 else None

    cos_thresh = math.cos(math.radians(merge_ang_deg))
    # Keep longest tracks first so fragments merge cleanly into the primary track
    ordered = sorted(actors, key=lambda a: (-len(a.get("rows") or {}), -float(a.get("avg_size", 0.0) or 0.0)))
    kept: list[dict] = []
    kept_rays: list[np.ndarray | None] = []
    merged_cnt = 0

    for a in ordered:
        is_stat = bool(a.get("stationary", not a.get("walking", False))) and not bool(a.get("walking", False))
        r_cur = _med_world_ray(a) if is_stat else None
        a_keys = set((a.get("rows") or {}).keys())
        if is_stat and r_cur is not None:
            matched_idx = None
            best_dot = cos_thresh
            for idx, (ka, kr) in enumerate(zip(kept, kept_rays)):
                if kr is None:
                    continue
                if not (bool(ka.get("stationary", not ka.get("walking", False))) and not bool(ka.get("walking", False))):
                    continue
                # Never merge two real neighbors who co-exist simultaneously in >= 3 frames
                if len(a_keys & set((ka.get("rows") or {}).keys())) > max_overlap_frames:
                    continue
                dot = float(np.dot(r_cur, kr))
                if dot >= best_dot:
                    best_dot = dot
                    matched_idx = idx
            if matched_idx is not None:
                ka = kept[matched_idx]
                k_rows = ka["rows"]
                for fk, rv in (a.get("rows") or {}).items():
                    if fk not in k_rows:
                        k_rows[fk] = rv
                all_fs = sorted(int(k) for k in k_rows)
                if all_fs:
                    ka["active"] = [all_fs[0], all_fs[-1]]
                merged_cnt += 1
                continue
        kept.append(a)
        kept_rays.append(r_cur)
    return kept, merged_cnt


def _normalize_qwen4_head_y(actors: list[dict], core_h: float) -> int:
    """Shift Qwen4 body-center y up to head/shoulder level when avg_bbox is a tall full-body box."""
    adjusted = 0
    for qa in actors:
        bb = qa.get("avg_bbox")
        rows = qa.get("rows") or {}
        if not isinstance(bb, (list, tuple)) or len(bb) < 4 or not rows:
            continue
        y1, y2 = float(bb[1]), float(bb[3])
        bh = y2 - y1
        asz = max(4.0, float(qa.get("avg_size") or 0.0))
        if bh < max(40.0, asz * 2.2):
            continue
        med_y = float(np.median([float(r[1]) for r in rows.values() if isinstance(r, list) and len(r) >= 3]))
        rel_y = (med_y - y1) / max(1.0, bh)
        if rel_y > 0.36:
            target_y = y1 + min(0.22 * bh, max(0.55 * asz, 0.14 * bh))
            dy = med_y - target_y
            if dy > 6.0:
                for r in rows.values():
                    if isinstance(r, list) and len(r) >= 3:
                        r[1] = round(max(0.0, min(core_h, float(r[1]) - dy)), 2)
                adjusted += 1
    return adjusted


def _suppress_cross_source_duplicates(actors: list[dict], yolo_count: int) -> tuple[list[dict], int]:
    """Suppress unmatched Qwen4 (s*_q*) ghost duplicates overlapping YOLO (s*_a*) tracks and tiny short fragments."""
    if yolo_count <= 0 or len(actors) <= yolo_count:
        return actors, 0
    yolos = actors[:yolo_count]
    kept = list(yolos)
    dropped = 0
    for qa in actors[yolo_count:]:
        q_act = qa.get("active") or [0, 0]
        q_lo, q_hi = int(q_act[0]), int(q_act[1])
        q_dur = max(1, q_hi - q_lo + 1)
        q_sz = float(qa.get("avg_size") or 0.0)
        q_bb = qa.get("avg_bbox")
        q_rows = qa.get("rows") or {}
        # Drop tiny isolated short-lived fragments (e.g. hand/hair false positives)
        if q_sz < 32.0 and q_dur < 8:
            dropped += 1
            continue
        is_dup = False
        for ya in yolos:
            y_act = ya.get("active") or [0, 0]
            ov_lo = max(q_lo, int(y_act[0]))
            ov_hi = min(q_hi, int(y_act[1]))
            ov = ov_hi - ov_lo + 1
            if ov <= 0:
                continue
            ov_ratio = ov / max(1, min(q_dur, int(y_act[1]) - int(y_act[0]) + 1))
            y_bb = ya.get("avg_bbox")
            iou = _bbox_iou(q_bb, y_bb)
            if iou >= 0.25 and ov_ratio >= 0.35:
                is_dup = True
                break
            # Check torso/head column overlap across shared frames
            y_rows = ya.get("rows") or {}
            probe_fs = sorted({ov_lo, ov_lo + ov // 3, ov_lo + (2 * ov) // 3, ov_hi})
            hits = 0
            checked = 0
            for pf in probe_fs:
                qr = q_rows.get(str(pf))
                yr = y_rows.get(str(pf))
                if not (qr and yr):
                    continue
                checked += 1
                dx = abs(float(qr[0]) - float(yr[0]))
                dy = abs(float(qr[1]) - float(yr[1]))
                max_sz = max(6.0, float(qr[2]), float(yr[2]))
                # Same vertical column within torso height (handles head vs body-center offsets)
                if dx < max_sz * 0.85 and dy < max_sz * 2.6:
                    hits += 1
            if checked > 0 and (hits / checked) >= 0.50 and ov_ratio >= 0.35:
                is_dup = True
                break
        if is_dup:
            dropped += 1
        else:
            kept.append(qa)
    return kept, dropped


def _stabilize_distant_actor_yaws(
    actors: list[dict],
    cam_mats: list | None,
    core_w: float,
    core_h: float,
    f_cam: float,
    fps: float,
    max_avg_size: float = 24.0,
    min_speed_mps: float = 0.35,
    max_deg_per_frame: float = 3.5,
) -> int:
    """Stabilize yaw for distant/background small actors (<24px) using camera-compensated world 3D velocity.

    - Foreground/midground actors (avg_size >= 24px) are NEVER modified (preserve side/back/turn poses).
    - Seated or stationary distant actors lock to their circular-median world yaw.
    - Walking distant actors align to their smoothed 3D world velocity heading atan2(vx, -vy) when
      world speed >= min_speed_mps, holding heading during slow frames, with per-frame angular rate limit.
    """
    if not cam_mats:
        return 0
    fixed = 0
    for a in actors:
        avg_sz = float(a.get("avg_size", 30.0) or 30.0)
        if avg_sz >= max_avg_size:
            continue
        rows = a.get("rows") or {}
        fks = sorted(int(k) for k in rows)
        if len(fks) < 4:
            continue
        sc = float(a.get("scale", 1.0) or 1.0)
        dep_hint = a.get("metric_depth_m")
        f_used = float(a.get("dp2_focal_px") or f_cam)
        cyaws = []
        wpts = []
        raw_wyaws = []
        for fr in fks:
            op = _optical_basis(cam_mats, fr)
            if op is None:
                cyaws.append(0.0)
                wpts.append(np.zeros(3, dtype=np.float64))
                raw_wyaws.append(float(rows[str(fr)][3]))
                continue
            cy = _cam_yaw_deg(op)
            cyaws.append(cy)
            rv = rows[str(fr)]
            px, py, sz = float(rv[0]), float(rv[1]), max(4.5, float(rv[2]))
            dep = float(dep_hint) if dep_hint is not None else (0.43 * sc * f_used / sz)
            ray = op @ np.array([(px - core_w * 0.5) / f_cam, (core_h * 0.5 - py) / f_cam, -1.0], dtype=np.float64)
            wpts.append(ray * dep)
            raw_wyaws.append(float(rv[3]) - cy)

        cyaws_arr = np.asarray(cyaws, dtype=np.float64)
        wp = np.asarray(wpts, dtype=np.float64)
        sig = min(8.0, max(3.0, len(fks) / 6.0))
        wx = gaussian_filter1d(wp[:, 0], sigma=sig, mode="nearest")
        wy = gaussian_filter1d(wp[:, 1], sigma=sig, mode="nearest")
        dt_arr = np.gradient(np.asarray(fks, dtype=np.float64))
        dt_arr = np.where(np.abs(dt_arr) < 1e-6, 1.0, dt_arr)
        vx = (np.gradient(wx) / dt_arr) * fps
        vy = (np.gradient(wy) / dt_arr) * fps
        spd = np.hypot(vx, vy)
        moving_mask = spd >= min_speed_mps

        is_walking = bool(a.get("walking", False)) and not bool(a.get("seated", False))
        if is_walking and int(np.sum(moving_mask)) >= max(3, int(0.20 * len(fks))):
            # Compute world velocity heading: core.rot(yaw) @ (0, -1, 0) = (sin(yaw), -cos(yaw), 0)
            vel_wyaw = np.degrees(np.arctan2(vx, -vy))
            # Fill slow frames from nearest valid moving frame (no jitter on pauses)
            valid_idx = np.where(moving_mask)[0]
            target_wyaw = np.empty(len(fks), dtype=np.float64)
            for idx in range(len(fks)):
                if moving_mask[idx]:
                    target_wyaw[idx] = vel_wyaw[idx]
                else:
                    nearest = valid_idx[int(np.argmin(np.abs(valid_idx - idx)))]
                    target_wyaw[idx] = vel_wyaw[nearest]
            # Unwrap, smooth, and apply per-frame angular rate limit (<= max_deg_per_frame)
            unw = np.degrees(np.unwrap(np.radians(target_wyaw)))
            if len(unw) >= 5:
                unw = gaussian_filter1d(unw, sigma=4.0, mode="nearest")
            limited = np.empty_like(unw)
            limited[0] = unw[0]
            for idx in range(1, len(unw)):
                step = float(unw[idx] - limited[idx - 1])
                step = max(-max_deg_per_frame, min(max_deg_per_frame, step))
                limited[idx] = limited[idx - 1] + step
            for idx, fr in enumerate(fks):
                rel_yaw = ((limited[idx] + cyaws_arr[idx] + 180.0) % 360.0) - 180.0
                rv = rows[str(fr)]
                rv[3] = round(float(rel_yaw), 2)
                rv[4] = round(float(rel_yaw), 2)
            a["yaw_mode"] = "world_velocity_heading"
            fixed += 1
        elif (not is_walking) or int(np.sum(moving_mask)) < max(3, int(0.20 * len(fks))):
            # Stationary or negligible world speed: lock to circular-median world yaw (zero spin)
            rad_w = np.radians(np.asarray(raw_wyaws, dtype=np.float64))
            med_wy = math.degrees(math.atan2(float(np.mean(np.sin(rad_w))), float(np.mean(np.cos(rad_w)))))
            for idx, fr in enumerate(fks):
                rel_yaw = ((med_wy + cyaws_arr[idx] + 180.0) % 360.0) - 180.0
                rv = rows[str(fr)]
                rv[3] = round(float(rel_yaw), 2)
                rv[4] = round(float(rel_yaw), 2)
            a["yaw_mode"] = "world_locked_median"
            fixed += 1
    return fixed


def _stitch_tracks(
    samples: list[tuple[int, list[dict]]],
    max_dist: float = 0.16,
    max_gap: int = 48,
    cam_mats: list | None = None,
    core_w: float = 432.0,
    core_h: float = 260.0,
    f_cam: float = 440.0,
) -> list[dict]:
    """Associate detected people across sampled frames into continuous tracks (with 3D camera-rotation compensation)."""
    tracks: list[dict] = []
    next_tid = 1
    has_cam = bool(cam_mats)
    eff_max_dist = min(max_dist, 0.105) if has_cam else max_dist
    for frame_idx, dets in samples:
        used_tracks = set()
        dets_sorted = sorted(dets, key=lambda d: float(d.get("head_size", 0.05)), reverse=True)
        for d in dets_sorted:
            hx, hy = float(d["hx"]), float(d["hy"])
            hs = float(d["head_size"])
            best_t = None
            best_cost = 1e9
            for tr in tracks:
                if tr["tid"] in used_tracks:
                    continue
                last = tr["obs"][-1]
                dt = frame_idx - last["frame"]
                if dt <= 0 or dt > max_gap:
                    continue
                pred_hx, pred_hy = _predict_cam_compensated_xy(
                    float(last["hx"]), float(last["hy"]),
                    int(last["frame"]), frame_idx,
                    cam_mats, core_w, core_h, f_cam,
                )
                dist = math.hypot(hx - pred_hx, hy - pred_hy)
                size_diff = abs(hs - last["head_size"]) / max(0.02, last["head_size"])
                if dist > eff_max_dist * (1.0 + 0.015 * dt) or size_diff > 0.80:
                    continue
                cost = dist + 0.15 * size_diff
                if cost < best_cost:
                    best_cost = cost
                    best_t = tr
            if best_t is not None:
                best_t["obs"].append({"frame": frame_idx, **d})
                used_tracks.add(best_t["tid"])
            else:
                tr = {"tid": next_tid, "obs": [{"frame": frame_idx, **d}]}
                next_tid += 1
                tracks.append(tr)
                used_tracks.add(tr["tid"])
    return tracks


def _sample_indices(lo: int, hi: int, eff_step: int) -> list[int]:
    length = hi - lo + 1
    if length <= 1:
        return [lo]
    idxs = list(range(lo, hi, max(1, eff_step)))
    if idxs[-1] != hi:
        idxs.append(hi)
    return idxs


def _build_shot_actors(
    si: int,
    lo: int,
    hi: int,
    tracks: list[dict],
    core_w: float,
    core_h: float,
    min_obs: int = 1,
    head_scale: float = 1.30,
) -> list[dict]:
    actors = []
    valid = [
        tr for tr in tracks
        if len(tr["obs"]) >= min_obs or max(o["head_size"] for o in tr["obs"]) >= 0.10
    ]
    valid.sort(key=lambda tr: (-len(tr["obs"]), -float(np.mean([o["head_size"] for o in tr["obs"]]))))

    for ai, tr in enumerate(valid):
        obs = sorted(tr["obs"], key=lambda o: o["frame"])
        f_obs = [int(o["frame"]) for o in obs]
        a_lo, a_hi = max(lo, f_obs[0]), min(hi, f_obs[-1])
        if a_lo == a_hi and len(obs) == 1:
            a_lo = max(lo, f_obs[0] - 8)
            a_hi = min(hi, f_obs[0] + 8)
        f_all = np.arange(a_lo, a_hi + 1, dtype=float)

        hxs = [float(o["hx"]) * core_w for o in obs]
        hys = [float(o["hy"]) * core_h for o in obs]
        hsz = [max(6.0, float(o["head_size"]) * core_h * head_scale) for o in obs]
        b_yaws = [float(FACING_TO_YAW.get(o["facing"], 0.0)) for o in obs]
        fys = [float(o["foot_y"]) * core_h for o in obs]

        if len(obs) >= 2:
            ix = np.interp(f_all, f_obs, hxs)
            iy = np.interp(f_all, f_obs, hys)
            isz = np.interp(f_all, f_obs, hsz)
            # Edge-crop safeguard: freeze leading/trailing border frames' sz & anomalous y jumps
            edge_margin = 0.12 * core_w
            in_idx = np.where((ix >= edge_margin) & (ix <= core_w - edge_margin))[0]
            if len(in_idx) >= 2:
                first_in, last_in = int(in_idx[0]), int(in_idx[-1])
                if first_in > 0:
                    e_sl = in_idx[:min(6, len(in_idx))]
                    e_sz, e_y = float(np.median(isz[e_sl])), float(np.median(iy[e_sl]))
                    isz[:first_in] = e_sz
                    yj = np.abs(iy[:first_in] - e_y) > max(10.0, 0.32 * e_sz)
                    if np.any(yj):
                        iy[:first_in] = np.where(yj, e_y, iy[:first_in])
                if last_in < len(ix) - 1:
                    x_sl = in_idx[max(0, len(in_idx) - 6):]
                    x_sz, x_y = float(np.median(isz[x_sl])), float(np.median(iy[x_sl]))
                    isz[last_in + 1:] = x_sz
                    yj = np.abs(iy[last_in + 1:] - x_y) > max(10.0, 0.32 * x_sz)
                    if np.any(yj):
                        iy[last_in + 1:] = np.where(yj, x_y, iy[last_in + 1:])
            if len(ix) >= 5:
                ix = gaussian_filter1d(ix, sigma=1.6)
                iy = gaussian_filter1d(iy, sigma=1.6)
                isz = gaussian_filter1d(isz, sigma=1.6)
            iyaw = _yaw_interp(f_obs, b_yaws, f_all)
        else:
            ix = np.full_like(f_all, hxs[0])
            iy = np.full_like(f_all, hys[0])
            isz = np.full_like(f_all, hsz[0])
            iyaw = np.full_like(f_all, b_yaws[0])

        rows = {}
        for k, fr in enumerate(range(a_lo, a_hi + 1)):
            hx_v, hy_v, sz_v, yw_v = float(ix[k]), float(iy[k]), float(isz[k]), float(iyaw[k])
            arms = _synth_arms(hx_v, hy_v, sz_v, yw_v)
            rows[str(fr)] = [
                round(hx_v, 2), round(hy_v, 2), round(sz_v, 2),
                round(yw_v, 2), round(yw_v, 2), 0.0,
                *(round(v, 2) for v in arms),
            ]

        avg_sz = float(np.mean(isz))
        avg_foot_y = float(np.mean(fys))
        full_body = all(bool(o.get("full_body", True)) for o in obs)
        seated = sum(1 for o in obs if o.get("seated")) > len(obs) / 2
        walking = sum(1 for o in obs if o.get("walking")) > len(obs) / 2
        # For tiny/distant stationary crowd actors (<18px), lock yaw to circular median to prevent 180-deg spinning!
        if (not walking) and avg_sz < 18.0 and len(b_yaws) >= 2:
            rad_y = np.radians(np.asarray(b_yaws, dtype=float))
            med_yaw = round(float(np.degrees(math.atan2(float(np.mean(np.sin(rad_y))), float(np.mean(np.cos(rad_y)))))), 2)
            for rv in rows.values():
                rv[3] = med_yaw
                rv[4] = med_yaw
        boxes = np.array([o["bbox"] for o in obs], dtype=float)
        avg_bbox = [
            round(float(np.mean(boxes[:, 0]) * core_w), 2),
            round(float(np.mean(boxes[:, 1]) * core_h), 2),
            round(float(np.mean(boxes[:, 2]) * core_w), 2),
            round(float(np.mean(boxes[:, 3]) * core_h), 2),
        ]
        label = obs[len(obs) // 2].get("label", f"person_{ai}")
        area = float((avg_bbox[2] - avg_bbox[0]) * (avg_bbox[3] - avg_bbox[1]))
        tier = "primary" if (avg_sz >= 18.0 or len(obs) >= 3) else "background"
        flags = []
        if not full_body:
            flags.append("partial_body")
        if len(obs) < 2:
            flags.append("sparse_qwen4")

        actors.append({
            "id": f"s{si}_a{ai}",
            "track_id": int(tr["tid"]),
            "label": str(label)[:40],
            "color": COLORS[ai % len(COLORS)],
            "tier": tier,
            "pose_reliable": True,
            "avg_conf": 0.90,
            "avg_area": round(area, 1),
            "quality_flags": flags,
            "active": [int(a_lo), int(a_hi)],
            "scale": 1.0,
            "seated": bool(seated),
            "stationary": bool(not walking),
            "walking": bool(walking),
            "walk_mag": 0.65 if walking else 0.0,
            "full_body": bool(full_body),
            "avg_size": round(avg_sz, 2),
            "avg_foot_y": round(avg_foot_y, 2),
            "avg_bbox": avg_bbox,
            "rows": rows,
        })
    return actors


def main() -> int:
    ap = argparse.ArgumentParser(description="Replace YOLO extract_humans.py with local Qwen4 vision tracking.")
    ap.add_argument("job", type=Path, help="Path to job directory")
    ap.add_argument("--endpoint", default=os.environ.get("BAIMO_VLM_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("BAIMO_VLM_MODEL", "qwen4"))
    ap.add_argument("--slow-sec", type=float, default=0.6, help="Sampling interval (sec) for normal/slow shots (prevents track breaks)")
    ap.add_argument("--fast-sec", type=float, default=0.3, help="Sampling interval (sec) for fast/large-pan shots (|yaw|>25 or |pitch|>15)")
    ap.add_argument("--head-scale", type=float, default=1.30, help="Calibration multiplier for Qwen4 head_size -> Blender rig scale")
    ap.add_argument("--max-people", type=int, default=0, help="Max people per frame (0 = NO limit, detect every visible person)")
    ap.add_argument("--shots", default="", help="Optional comma-separated shot indices to extract")
    ap.add_argument("--merge-yolo", action="store_true", help="Fuse Qwen4 detections with existing YOLO tracks (keeps 30fps YOLO smoothness + adds Qwen4 missed/aerial actors)")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", type=Path, default=None, help="Output JSON (default: <job>/_local_humans.json)")
    ap.add_argument("--no-backup", action="store_true", help="Do not back up existing YOLO _local_humans.json")
    args = ap.parse_args()

    job = args.job.resolve()
    src = json.loads((job / "source.json").read_text("utf-8-sig"))
    w_src, h_src = int(src["width"]), int(src["height"])
    n_frames = int(src["num_frames"])
    fps_raw = str(src.get("fps", "30"))
    fps = (float(fps_raw.split("/")[0]) / max(1e-6, float(fps_raw.split("/")[1]))) if "/" in fps_raw else float(fps_raw)
    core_w = 432.0
    core_h = core_w * h_src / max(1, w_src)
    starts = sorted(set(int(x) for x in src["starts"]))
    spans = [(k, lo, (starts[k + 1] - 1) if k + 1 < len(starts) else (n_frames - 1)) for k, lo in enumerate(starts)]
    frames_dir = job / "frames"

    cam_shots = {}
    cam_mats = None
    if (job / "_local_camera.json").is_file():
        cam_json = json.loads((job / "_local_camera.json").read_text("utf-8-sig"))
        cam_mats = cam_json.get("matrices")
        for sh in cam_json.get("shots", []):
            cam_shots[int(sh["index"])] = sh

    yolo_shots = {}
    yolo_bak = job / "_local_humans_yolo.json"
    out_path = args.out or (job / "_local_humans.json")
    if out_path.resolve() == (job / "_local_humans.json").resolve() and out_path.is_file() and not args.no_backup:
        if not yolo_bak.exists():
            shutil.copyfile(out_path, yolo_bak)
            print(f"[qwen4_humans] Backed up previous YOLO output -> {yolo_bak.name}", flush=True)
    if args.merge_yolo and yolo_bak.is_file():
        for sh in json.loads(yolo_bak.read_text("utf-8-sig")).get("shots", []):
            yolo_shots[int(sh["index"])] = sh.get("actors", [])

    result = {"provider": f"qwen4_vision:{args.model}" + ("+yolo_merge" if args.merge_yolo else ""), "shots": []}
    selected = {int(x) for x in args.shots.split(",") if x.strip()} if args.shots.strip() else None
    print(f"[qwen4_humans] endpoint={args.endpoint} model={args.model} shots={len(spans)} fps={fps:.2f}", flush=True)

    for si, lo, hi in spans:
        if selected is not None and si not in selected:
            continue
        csh = cam_shots.get(si, {})
        is_fast = abs(float(csh.get("yaw_span_deg", 0.0) or 0.0)) > 25.0 or abs(float(csh.get("pitch_span_deg", 0.0) or 0.0)) > 15.0
        eff_step = max(1, int(round(fps * (args.fast_sec if is_fast else args.slow_sec))))
        max_gap = max(48, int(round(eff_step * 2.6)))
        idxs = _sample_indices(lo, hi, eff_step)
        samples: list[tuple[int, list[dict]]] = []
        print(f"  -> Shot {si} [{lo}..{hi}] step={eff_step}f (max_gap={max_gap}f) sampling {len(idxs)} frames", flush=True)
        for fr in idxs:
            fp = frames_dir / f"{fr:04d}.jpg"
            if not fp.is_file():
                continue
            b64 = _b64_frame(fp)
            count_clause = (
                "Detect EVERY real visible person in the image (all foreground, midground, background, distant runners, officials, and crowd members) with NO upper count limit."
                if args.max_people <= 0
                else f"Detect up to {args.max_people} real visible people (all foreground, midground, and key distant actors like runners/officials)."
            )
            user_text = (
                f"Shot {si}, frame {fr}. {count_clause}\n"
                "Return JSON ONLY:\n"
                '{"people": [{"label": str, "hx": float, "hy": float, "head_size": float, '
                '"foot_y": float, "bbox": [x0, y0, x1, y1], '
                '"facing": "front|front_right|side_right|back_right|back|back_left|side_left|front_left", '
                '"seated": bool, "walking": bool, "full_body": bool}]}'
            )
            dets = []
            last_err = None
            for attempt in range(3):
                try:
                    raw = _call_vlm(args.endpoint, args.model, user_text, b64, args.timeout, args.max_tokens)
                    parsed = _extract_json(raw)
                    for p in parsed.get("people", []):
                        try:
                            hx = float(np.clip(p["hx"], 0.0, 1.0))
                            hy = float(np.clip(p["hy"], 0.0, 1.0))
                            hs = float(np.clip(p.get("head_size", 0.08), 0.015, 0.45))
                            fy = float(np.clip(p.get("foot_y", min(1.0, hy + hs * 5.0)), 0.0, 1.0))
                            bb = p.get("bbox") or [max(0.0, hx - hs), max(0.0, hy - hs * 0.6), min(1.0, hx + hs), fy]
                            dets.append({
                                "label": str(p.get("label", "person")),
                                "hx": hx, "hy": hy, "head_size": hs, "foot_y": fy,
                                "bbox": [float(np.clip(v, 0.0, 1.0)) for v in bb[:4]],
                                "facing": str(p.get("facing", "front")).strip().lower(),
                                "seated": bool(p.get("seated", False)),
                                "walking": bool(p.get("walking", False)),
                                "full_body": bool(p.get("full_body", True)),
                            })
                        except (KeyError, TypeError, ValueError):
                            continue
                    last_err = None
                    break
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    last_err = exc
            if last_err is not None:
                print(f"     WARN f{fr:04d} skipped after 3 tries: {last_err}", file=sys.stderr, flush=True)
                continue
            samples.append((fr, dets))
            print(f"     f{fr:04d}: {len(dets)} people", flush=True)

        cam_f = float(csh.get("focal", 440.0) or 440.0)
        tracks = _stitch_tracks(
            samples, max_gap=max_gap,
            cam_mats=cam_mats, core_w=core_w, core_h=core_h, f_cam=cam_f,
        )
        actors = _build_shot_actors(si, lo, hi, tracks, core_w, core_h, min_obs=1, head_scale=args.head_scale)
        if args.merge_yolo and si in yolo_shots and yolo_shots[si]:
            # Qwen4-led semantic/distant-facing + YOLO 30fps foreground displacement & arms fusion:
            # - Keep YOLO's 30fps (x, y, sz) smoothness and real 17-keypoint elbows/wrists
            # - For matched distant/small actors (avg_size < 24px): override noisy YOLO yaws with Qwen4 semantic facing
            #   (preserves true side profiles and kills 0/180 keypoint wobble!)
            # - For matched foreground actors (avg_size >= 24px): keep YOLO 30fps arms/motion, but correct 180-deg
            #   front/back inversions (>=115 deg disagreement) using Qwen4 semantic facing + inherit semantic label
            # - Append all Qwen4-only actors missed by YOLO (aerial/wall-side/occluded crowds)
            merged = [dict(ya, rows={k: list(v) for k, v in ya.get("rows", {}).items()}) for ya in yolo_shots[si]]
            # Global 1-to-1 size-compatible matching so distant background heads (sz~14px) are NEVER
            # swallowed by foreground dancers (sz~80px) and never hijack foreground labels/yaws.
            cand_pairs: list[tuple[float, int, int]] = []
            for qi, qa in enumerate(actors):
                q_lo, q_hi = int(qa["active"][0]), int(qa["active"][1])
                q_bb = qa.get("avg_bbox")
                for yi, ya in enumerate(merged):
                    y_lo, y_hi = int(ya["active"][0]), int(ya["active"][1])
                    ov_lo, ov_hi = max(q_lo, y_lo), min(q_hi, y_hi)
                    if ov_hi < ov_lo:
                        continue
                    probe_fs = sorted({
                        ov_lo,
                        ov_lo + (ov_hi - ov_lo) // 4,
                        (ov_lo + ov_hi) // 2,
                        ov_lo + (3 * (ov_hi - ov_lo)) // 4,
                        ov_hi,
                    })
                    dists = []
                    q_szs = []
                    y_szs = []
                    for pf in probe_fs:
                        qr = qa["rows"].get(str(pf))
                        yr = ya["rows"].get(str(pf))
                        if qr and yr:
                            dists.append(math.hypot(qr[0] - yr[0], qr[1] - yr[1]))
                            q_szs.append(max(4.0, float(qr[2])))
                            y_szs.append(max(4.0, float(yr[2])))
                    if not dists:
                        continue
                    med_d = float(np.median(dists))
                    med_q_sz = float(np.median(q_szs))
                    med_y_sz = float(np.median(y_szs))
                    size_ratio = max(med_q_sz, med_y_sz) / max(4.0, min(med_q_sz, med_y_sz))
                    iou = _bbox_iou(q_bb, ya.get("avg_bbox"))
                    max_ratio = 2.5 if (med_d < 22.0 and iou >= 0.40) else 2.0
                    if size_ratio > max_ratio:
                        continue
                    geom_sz = math.sqrt(med_q_sz * med_y_sz)
                    thresh = min(55.0, max(22.0, geom_sz * 1.15))
                    if med_d < thresh or iou >= 0.35:
                        cand_pairs.append((med_d, qi, yi))
            cand_pairs.sort(key=lambda t: t[0])
            used_q: set[int] = set()
            used_y: set[int] = set()
            matched_map: dict[int, int] = {}
            for _d, qi, yi in cand_pairs:
                if qi in used_q or yi in used_y:
                    continue
                used_q.add(qi)
                used_y.add(yi)
                matched_map[qi] = yi
            for qi, qa in enumerate(actors):
                yi = matched_map.get(qi)
                if yi is not None:
                    best_ya = merged[yi]
                    # Inherit Qwen4 semantic label
                    q_lbl = str(qa.get("label", "")).strip()
                    if q_lbl and not q_lbl.startswith("person_"):
                        best_ya["label"] = q_lbl
                    best_ya["qwen4_fused"] = True
                    y_avg_sz = float(best_ya.get("avg_size", 30.0) or 30.0)
                    y_rows = best_ya["rows"]
                    q_rows = qa["rows"]
                    for fk, qr in q_rows.items():
                        if fk not in y_rows:
                            continue
                        yr = y_rows[fk]
                        q_by, q_hy = float(qr[3]), float(qr[4])
                        y_by = float(yr[3])
                        ang_diff = abs(((y_by - q_by + 180.0) % 360.0) - 180.0)
                        if y_avg_sz < 24.0:
                            yr[3] = round(q_by, 2)
                            yr[4] = round(q_hy, 2)
                        elif ang_diff >= 115.0:
                            yr[3] = round(q_by, 2)
                            yr[4] = round(q_hy, 2)
                else:
                    qa_new = dict(qa)
                    qa_new["id"] = f"s{si}_q{len(merged)}"
                    merged.append(qa_new)
            yolo_cnt = len(yolo_shots[si])
            actors = merged
            n_hy = _normalize_qwen4_head_y(actors[yolo_cnt:], core_h)
            actors, n_xdup = _suppress_cross_source_duplicates(actors, yolo_cnt)
            if n_hy or n_xdup:
                print(f"     Shot {si} cross-source cleanup: head_y_adj={n_hy}, xdup_dropped={n_xdup}", flush=True)
        n_cal = _calibrate_actors_with_depthpro2(job, si, actors, core_w, core_h, cam_f)
        n_mov = _detect_world_moving_actors(actors, cam_mats, core_w, core_h, cam_f, fps)
        actors, n_dedup = _dedup_world_stationary_fragments(actors, cam_mats, core_w, core_h, cam_f)
        n_yaw = _stabilize_distant_actor_yaws(actors, cam_mats, core_w, core_h, cam_f, fps)
        print(f"     Shot {si} stitched -> {len(actors)} actors (dp2_cal={n_cal}, mov_prom={n_mov}, dedup={n_dedup}, yaw_stab={n_yaw})", flush=True)
        result["shots"].append({"index": si, "start": lo, "end": hi, "actors": actors})

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qwen4_humans] SAVED {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
