#!/usr/bin/env python3
"""Optional local Qwen4 (OpenAI-compatible VLM, e.g. basalt.exe) scene & actor layout extractor.

Reads key source frames per shot (start / 1/4 / mid / 3/4 / end) plus summary stats from
_local_camera.json / _local_humans.json, and writes <job>/_qwen4_layout.json with structured
3D spatial descriptions, landmark pixel anchors, missing-actor alerts, facing cues, and
ground-contact requirements for build.py authoring.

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

from PIL import Image, ImageDraw


def _b64_jpeg(img: Image.Image, quality: int = 88) -> str:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_shot_strip(frames_dir: Path, indices: list[int], width: int, height: int) -> Image.Image:
    """Build a labeled horizontal/2-row contact sheet with 40px coordinate ticks on the middle frame."""
    cols = 3 if len(indices) >= 5 else len(indices)
    rows = (len(indices) + cols - 1) // cols
    tw = 432
    th = max(180, round(tw * height / max(1, width)))
    sheet = Image.new("RGB", (cols * tw, rows * (th + 22)), (28, 30, 32))
    dr = ImageDraw.Draw(sheet)
    for k, idx in enumerate(indices):
        fp = frames_dir / f"{idx:04d}.jpg"
        if not fp.is_file():
            continue
        im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        # Overlay subtle coordinate grid on the middle frame for landmark reading
        if k == len(indices) // 2:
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


SYSTEM_PROMPT = """You are a senior 3D previz / layout supervisor analyzing film source frames for Blender blockout reconstruction.
Output ONLY a valid JSON object (no markdown commentary outside JSON).
Follow the 5 Golden Previz Rules:
1. Separate lead/interactive actors from cohesive crowd queues (with uniform faction color and facing).
2. Always specify prop_interactions ({prop, owner, hand: L|R|both, attach_mode: hold|carry|stretch_between}) — never leave held props floating.
3. Enforce ONE shared world ground plane with grounded feet and contact shadows.
4. Impose NO upper count limit and NO short-track dropping — report every visible group and action.
5. For large pans (|yaw| > 10 deg), describe continuous background geometry anchored across start + mid + end frames (no flat gray slabs).
Use concise, concrete values. All ratios in [0, 1]."""


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract Qwen4 semantic 3D layout blueprint per shot.")
    ap.add_argument("job", type=Path, help="Path to job directory")
    ap.add_argument("--endpoint", default=os.environ.get("BAIMO_VLM_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("BAIMO_VLM_MODEL", "qwen4"))
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--shots", default="", help="Optional comma-separated shot indices to analyze")
    args = ap.parse_args()

    job = args.job.resolve()
    src = json.loads((job / "source.json").read_text("utf-8-sig"))
    frames_dir = job / "frames"
    w_src, h_src = int(src["width"]), int(src["height"])
    n_frames = int(src["num_frames"])
    starts = sorted(set(int(x) for x in src["starts"]))
    spans = []
    for k, lo in enumerate(starts):
        hi = (starts[k + 1] - 1) if k + 1 < len(starts) else (n_frames - 1)
        spans.append((k, lo, hi))

    cam_shots = {}
    if (job / "_local_camera.json").is_file():
        for sh in json.loads((job / "_local_camera.json").read_text("utf-8")).get("shots", []):
            cam_shots[int(sh["index"])] = sh
    hum_shots = {}
    if (job / "_local_humans.json").is_file():
        for sh in json.loads((job / "_local_humans.json").read_text("utf-8")).get("shots", []):
            hum_shots[int(sh["index"])] = sh

    selected = {int(x) for x in args.shots.split(",") if x.strip()} if args.shots.strip() else None

    out = {
        "provider": "local_qwen4",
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
        yolo_count = len(hum_info.get("actors", []))
        user_text = (
            f"Shot {si}: frames {lo}..{hi} ({length}f). Sampled frames in sheet: {idxs} (middle frame has yellow/cyan pixel grid, width=432, height={round(432*h_src/max(1,w_src))}).\n"
            f"CV prior — camera yaw_span={cam_info.get('yaw_span_deg')}, pitch_span={cam_info.get('pitch_span_deg')}, static_locked={cam_info.get('static_locked')}; YOLO detected {yolo_count} actor tracklets.\n"
            "Return JSON with keys:\n"
            '{"shot_index": int, "environment_type": str, "camera_angle": str, "camera_motion": str, '
            '"horizon_y_ratio": float, "floor_coverage_ratio": float, "sky_or_sea_ratio": float, '
            '"road_or_floor_direction": str, "left_background": str, "right_background": str, "far_background": str, '
            '"key_landmarks": [{"name": str, "x_px": int, "y_px": int, "depth_tier": "near|mid|far", "note": str}], '
            '"actor_groups": [{"group": str, "faction_color": str, "approx_count": int, "depth_tier": "near|mid|far", "facing": str, "action": str, "x_range_norm": [float, float], "y_foot_norm": float, "likely_missed_by_yolo": bool}], '
            '"prop_interactions": [{"prop": str, "owner": str, "hand": "L|R|both|between_actors", "attach_mode": "hold|carry|stretch_between", "visible_frames": str}], '
            '"key_props": [{"name": str, "owner_or_zone": str, "visible_frames": str}], '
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
            out["shots"].append(parsed)
            print(
                f"     OK env={parsed.get('environment_type')} horizon={parsed.get('horizon_y_ratio')} "
                f"groups={len(parsed.get('actor_groups', []))} landmarks={len(parsed.get('key_landmarks', []))}",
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
