"""Prepare genuine multimodal Visual QA contact sheets and manifest for a Route 1 job.

Reads the rendered preview video (or preview/shot*/*.png) and original frames/,
generates high-clarity per-shot comparison sheets (top=original, bottom=previz)
covering start/mid/end (plus 1/4 and 3/4 for shots >= 100f or |yaw/pitch| > 10°),
and writes vqa_manifest.json + vqa_verdict.template.json.

NEVER modifies .blend, preview, source.json, or delivery ZIPs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR / "pipeline"
for _p in (str(PIPELINE_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import white  # noqa: E402
import align_gate  # noqa: E402


def _read_bgr(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _sample_shot_frames(lo: int, hi: int, yaw_span: float, pitch_span: float, fps: float = 30.0, slow_sec: float = 0.4, fast_sec: float = 0.2) -> list[int]:
    """Time-based dense sampling: slow_sec (0.4s) for normal/slow shots, fast_sec (0.2s) for fast/large-pan shots."""
    length = hi - lo + 1
    if length <= 1:
        return [lo]
    is_fast = abs(yaw_span) > 25.0 or abs(pitch_span) > 15.0
    step_sec = fast_sec if is_fast else slow_sec
    eff_step = max(1, int(round(fps * step_sec)))
    pts = set(range(lo, hi + 1, eff_step))
    pts.update({lo, lo + (hi - lo) // 2, hi})
    return sorted(p for p in pts if lo <= p <= hi)


def _load_preview_frame(cap: cv2.VideoCapture | None, job: Path, frame_idx: int) -> Image.Image | None:
    # Prefer direct PNG if present for crispest quality
    matches = list((job / "preview").glob(f"shot*/{frame_idx:04d}.png"))
    if matches:
        with Image.open(matches[0]) as im:
            return im.convert("RGB")
    if cap is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            h = bgr.shape[0]
            bottom = bgr[h // 2 :, :, ::-1]
            return Image.fromarray(bottom)
    return None


def _load_orig_frame(cap: cv2.VideoCapture | None, job: Path, frame_idx: int) -> Image.Image | None:
    p = job / "frames" / f"{frame_idx:04d}.jpg"
    bgr = _read_bgr(p)
    if bgr is not None:
        return Image.fromarray(bgr[:, :, ::-1])
    if cap is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            h = bgr.shape[0]
            top = bgr[: h // 2, :, ::-1]
            return Image.fromarray(top)
    return None


def build_vqa_pack(job: Path, tile_w: int = 420, slow_sec: float = 0.4, fast_sec: float = 0.2, per_sheet: int = 6) -> dict[str, Any]:
    job = job.resolve()
    aud_path = job / "audit.json"
    if not aud_path.exists():
        raise FileNotFoundError(f"Missing audit.json in {job}")
    aud = json.loads(aud_path.read_text(encoding="utf-8"))
    src = json.loads((job / "source.json").read_text(encoding="utf-8-sig"))
    num_frames = int(src["num_frames"])
    fps_raw = str(src.get("fps", "30"))
    if "/" in fps_raw:
        n, d = fps_raw.split("/", 1)
        fps = float(n) / max(1e-6, float(d))
    else:
        fps = float(fps_raw)
    shots_path = job / "shots.json"
    shots_data = json.loads(shots_path.read_text(encoding="utf-8-sig")) if shots_path.exists() else None
    if isinstance(shots_data, list) and shots_data and isinstance(shots_data[0], dict):
        shot_ranges = [(int(sh["start"]), int(sh["end"])) for sh in shots_data]
    elif isinstance(shots_data, dict) and shots_data.get("shots"):
        shot_ranges = [(int(sh["start"]), int(sh["end"])) for sh in shots_data["shots"]]
    else:
        starts = [int(x) for x in src.get("starts", [0])]
        ends = starts[1:] + [num_frames]
        shot_ranges = [(lo, max(lo, end_excl - 1)) for lo, end_excl in zip(starts, ends)]
    cam_path = job / "_local_camera.json"
    cam_shots: dict[int, dict[str, Any]] = {}
    if cam_path.exists():
        cj = json.loads(cam_path.read_text(encoding="utf-8-sig"))
        for idx, sh in enumerate(cj.get("shots", [])):
            cam_shots[int(sh.get("index", idx))] = sh

    folder = job / aud["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    preview_mp4 = job / "preview" / "完整上下对比_低画质.mp4"
    cap = cv2.VideoCapture(str(preview_mp4)) if preview_mp4.exists() else None

    _, align_rep = align_gate.gate_job(job)

    sheets: list[dict[str, Any]] = []
    try:
        for s_idx, (lo, hi) in enumerate(shot_ranges):
            hi = max(lo, hi)
            csh = cam_shots.get(s_idx, {})
            yaw_span = float(csh.get("yaw_span_deg", 0.0) or 0.0)
            pitch_span = float(csh.get("pitch_span_deg", 0.0) or 0.0)
            frames = _sample_shot_frames(lo, hi, yaw_span, pitch_span, fps=fps, slow_sec=slow_sec, fast_sec=fast_sec)

            pairs: list[tuple[int, Image.Image, Image.Image]] = []
            for fi in frames:
                orig = _load_orig_frame(cap, job, fi)
                prev = _load_preview_frame(cap, job, fi)
                if orig is None or prev is None:
                    continue
                aspect = orig.height / max(1, orig.width)
                th = max(120, int(round(tile_w * aspect)))
                pairs.append((
                    fi,
                    orig.resize((tile_w, th), Image.Resampling.LANCZOS),
                    prev.resize((tile_w, th), Image.Resampling.LANCZOS),
                ))
            if not pairs:
                continue

            th = pairs[0][1].height
            hdr_h = 34
            pad = 6
            chunks = [pairs[i : i + max(1, per_sheet)] for i in range(0, len(pairs), max(1, per_sheet))]
            for ci, chunk in enumerate(chunks):
                sheet_w = len(chunk) * tile_w + (len(chunk) - 1) * pad
                sheet_h = hdr_h + th * 2 + pad
                sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
                draw = ImageDraw.Draw(sheet)

                part_tag = f"  [part {ci+1}/{len(chunks)}]" if len(chunks) > 1 else ""
                title = (
                    f"Shot {s_idx} [{lo}..{hi}]{part_tag}  |  yaw={yaw_span:+.1f} deg  pitch={pitch_span:+.1f} deg"
                    f"  |  TOP=Original  BOTTOM=Previz"
                )
                draw.text((8, 9), title, fill=(245, 245, 245))

                for col, (fi, im_o, im_p) in enumerate(chunk):
                    x = col * (tile_w + pad)
                    sheet.paste(im_o, (x, hdr_h))
                    sheet.paste(im_p, (x, hdr_h + th + pad))
                    draw.rectangle((x, hdr_h, x + 78, hdr_h + 22), fill=(0, 0, 0))
                    draw.text((x + 6, hdr_h + 5), f"f{fi:04d}", fill=(255, 230, 120))

                fname = f"vqa_shot_{s_idx:02d}.jpg" if len(chunks) == 1 else f"vqa_shot_{s_idx:02d}_p{ci+1:02d}.jpg"
                dest = folder / fname
                sheet.save(dest, quality=92)
                rel = dest.relative_to(job).as_posix()
                sheets.append(dict(
                    shot_index=s_idx,
                    part=ci + 1,
                    parts=len(chunks),
                    start=lo,
                    end=hi,
                    yaw_span_deg=round(yaw_span, 2),
                    pitch_span_deg=round(pitch_span, 2),
                    frames=[p[0] for p in chunk],
                    file=rel,
                    path=str(dest),
                    first=chunk[0][0],
                    last=chunk[-1][0],
                    sha256=white.digest(dest),
                ))
    finally:
        if cap is not None:
            cap.release()

    proj_sha = white.digest(job / "工程文件.blend")
    prev_sha = white.digest(preview_mp4) if preview_mp4.exists() else ""
    aud_sha = white.digest(aud_path)

    manifest = dict(
        job=job.name,
        job_dir=str(job),
        num_frames=num_frames,
        project_sha256=proj_sha,
        preview_sha256=prev_sha,
        audit_sha256=aud_sha,
        align_gate=align_rep,
        sheets=sheets,
    )
    manifest_path = job / "vqa_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write a PENDING template that _pass_3qa.py refuses until a real reviewer fills it in.
    template = dict(
        reviewer="PENDING_MULTIMODAL_REVIEWER",
        project_sha256=proj_sha,
        preview_sha256=prev_sha,
        audit_sha256=aud_sha,
        overall_passed=False,
        scores=dict(motion=0, framing=0, camera=0, physics=0),
        checklist=dict(
            arms_natural=False,
            no_floating_props=False,
            bg_not_flat_gray=False,
            crowd_facing_ok=False,
            no_actor_clipping=False,
            pan_3seg_ok=False,
        ),
        track_exclusions=[],
        collision_waivers=[],
        summary="",
        findings=[],
        shots=[
            dict(
                index=s["shot_index"],
                start=s["start"],
                end=s["end"],
                action="PENDING",
                inspected_sheets=[s["file"]],
                summary="",
                defects=[],
            )
            for s in sheets
        ],
    )
    tpl_path = job / "vqa_verdict.template.json"
    tpl_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--tile-w", type=int, default=420)
    ap.add_argument("--slow-sec", type=float, default=0.4, help="Sampling interval (sec) for normal/slow shots")
    ap.add_argument("--fast-sec", type=float, default=0.2, help="Sampling interval (sec) for fast/large-pan shots")
    ap.add_argument("--per-sheet", type=int, default=6, help="Columns per comparison sheet")
    args = ap.parse_args()
    manifest = build_vqa_pack(args.job_dir, tile_w=args.tile_w, slow_sec=args.slow_sec, fast_sec=args.fast_sec, per_sheet=args.per_sheet)
    print(f"VQA_PACK_READY {manifest['job']} | sheets={len(manifest['sheets'])} | align={manifest['align_gate']['status']}")
    for s in manifest["sheets"]:
        print(f"  shot {s['shot_index']:02d} [{s['start']}..{s['end']}] yaw={s['yaw_span_deg']:+.1f} pitch={s['pitch_span_deg']:+.1f} -> {s['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
