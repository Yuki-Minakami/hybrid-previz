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
        "reasoning_effort": "low",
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
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    raw = m.group(1) if m else text
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e != -1 and e > s:
        return json.loads(raw[s : e + 1])
    raise ValueError(f"Invalid JSON from VLM: {text[:400]}")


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


def _stitch_tracks(samples: list[tuple[int, list[dict]]], max_dist: float = 0.16, max_gap: int = 48) -> list[dict]:
    """Associate detected people across sampled frames into continuous tracks."""
    tracks: list[dict] = []
    next_tid = 1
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
                dist = math.hypot(hx - last["hx"], hy - last["hy"])
                size_diff = abs(hs - last["head_size"]) / max(0.02, last["head_size"])
                if dist > max_dist * (1.0 + 0.015 * dt) or size_diff > 0.80:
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
    ap.add_argument("--max-tokens", type=int, default=4096)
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
    if (job / "_local_camera.json").is_file():
        for sh in json.loads((job / "_local_camera.json").read_text("utf-8-sig")).get("shots", []):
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

        tracks = _stitch_tracks(samples, max_gap=max_gap)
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
            for qa in actors:
                q_lo, q_hi = int(qa["active"][0]), int(qa["active"][1])
                best_ya = None
                best_dist = 1e9
                for ya in merged:
                    y_lo, y_hi = int(ya["active"][0]), int(ya["active"][1])
                    ov_lo, ov_hi = max(q_lo, y_lo), min(q_hi, y_hi)
                    if ov_hi < ov_lo:
                        continue
                    ov_mid = str((ov_lo + ov_hi) // 2)
                    q_row = qa["rows"].get(ov_mid)
                    y_row = ya["rows"].get(ov_mid)
                    if not q_row or not y_row:
                        continue
                    d = math.hypot(q_row[0] - y_row[0], q_row[1] - y_row[1])
                    thresh = max(26.0, float(q_row[2]) * 1.15)
                    if d < thresh and d < best_dist:
                        best_dist = d
                        best_ya = ya
                if best_ya is not None:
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
                            # Distant/small actor: trust Qwen4 semantic facing (kills wobble, keeps side profiles!)
                            yr[3] = round(q_by, 2)
                            yr[4] = round(q_hy, 2)
                        elif ang_diff >= 115.0:
                            # Foreground actor: fix sustained 180-deg front/back YOLO inversion
                            yr[3] = round(q_by, 2)
                            yr[4] = round(q_hy, 2)
                else:
                    qa_new = dict(qa)
                    qa_new["id"] = f"s{si}_q{len(merged)}"
                    merged.append(qa_new)
            actors = merged
        print(f"     Shot {si} stitched -> {len(actors)} actors", flush=True)
        result["shots"].append({"index": si, "start": lo, "end": hi, "actors": actors})

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qwen4_humans] SAVED {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
