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

sys.path.insert(0, r"c:\Users\1\Desktop\baimo\video-to-baimo\scripts")
import white  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _align_gate  # noqa: E402


def _read_bgr(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _sample_shot_frames(lo: int, hi: int, yaw_span: float, pitch_span: float) -> list[int]:
    length = hi - lo + 1
    if length <= 1:
        return [lo]
    if length <= 15:
        return sorted({lo, (lo + hi) // 2, hi})
    is_long = length >= 100 or abs(yaw_span) > 10.0 or abs(pitch_span) > 10.0
    if is_long:
        pts = [
            lo,
            lo + round((hi - lo) * 0.25),
            lo + round((hi - lo) * 0.50),
            lo + round((hi - lo) * 0.75),
            hi,
        ]
        # Extra midpoint near 0.90 for fast action pans (catches end-of-shot issues like f136)
        if abs(yaw_span) > 25.0 or abs(pitch_span) > 15.0:
            pts.append(lo + round((hi - lo) * 0.90))
        return sorted(set(pts))
    return sorted({lo, (lo + hi) // 2, hi})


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


def build_vqa_pack(job: Path, tile_w: int = 480) -> dict[str, Any]:
    job = job.resolve()
    aud_path = job / "audit.json"
    if not aud_path.exists():
        raise FileNotFoundError(f"Missing audit.json in {job}")
    aud = json.loads(aud_path.read_text(encoding="utf-8"))
    src = json.loads((job / "source.json").read_text(encoding="utf-8-sig"))
    num_frames = int(src["num_frames"])
    starts = [int(x) for x in src.get("starts", [0])]
    cam_path = job / "_local_camera.json"
    cam_shots: dict[int, dict[str, Any]] = {}
    if cam_path.exists():
        cj = json.loads(cam_path.read_text(encoding="utf-8-sig"))
        for idx, sh in enumerate(cj.get("shots", [])):
            cam_shots[int(sh.get("index", idx))] = sh

    ends = starts[1:] + [num_frames]
    folder = job / aud["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    preview_mp4 = job / "preview" / "完整上下对比_低画质.mp4"
    cap = cv2.VideoCapture(str(preview_mp4)) if preview_mp4.exists() else None

    _, align_rep = _align_gate.gate_job(job)

    sheets: list[dict[str, Any]] = []
    try:
        for s_idx, (lo, end_excl) in enumerate(zip(starts, ends)):
            hi = max(lo, end_excl - 1)
            csh = cam_shots.get(s_idx, {})
            yaw_span = float(csh.get("yaw_span_deg", 0.0) or 0.0)
            pitch_span = float(csh.get("pitch_span_deg", 0.0) or 0.0)
            frames = _sample_shot_frames(lo, hi, yaw_span, pitch_span)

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
            sheet_w = len(pairs) * tile_w + (len(pairs) - 1) * pad
            sheet_h = hdr_h + th * 2 + pad
            sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
            draw = ImageDraw.Draw(sheet)

            title = (
                f"Shot {s_idx} [{lo}..{hi}]  |  yaw={yaw_span:+.1f} deg  pitch={pitch_span:+.1f} deg"
                f"  |  TOP=Original  BOTTOM=Previz"
            )
            draw.text((8, 9), title, fill=(245, 245, 245))

            for col, (fi, im_o, im_p) in enumerate(pairs):
                x = col * (tile_w + pad)
                sheet.paste(im_o, (x, hdr_h))
                sheet.paste(im_p, (x, hdr_h + th + pad))
                draw.rectangle((x, hdr_h, x + 78, hdr_h + 22), fill=(0, 0, 0))
                draw.text((x + 6, hdr_h + 5), f"f{fi:04d}", fill=(255, 230, 120))

            dest = folder / f"vqa_shot_{s_idx:02d}.jpg"
            sheet.save(dest, quality=92)
            rel = dest.relative_to(job).as_posix()
            sheets.append(dict(
                shot_index=s_idx,
                start=lo,
                end=hi,
                yaw_span_deg=round(yaw_span, 2),
                pitch_span_deg=round(pitch_span, 2),
                frames=[p[0] for p in pairs],
                file=rel,
                path=str(dest),
                first=pairs[0][0],
                last=pairs[-1][0],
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
    ap.add_argument("--tile-w", type=int, default=480)
    args = ap.parse_args()
    manifest = build_vqa_pack(args.job_dir, tile_w=args.tile_w)
    print(f"VQA_PACK_READY {manifest['job']} | sheets={len(manifest['sheets'])} | align={manifest['align_gate']['status']}")
    for s in manifest["sheets"]:
        print(f"  shot {s['shot_index']:02d} [{s['start']}..{s['end']}] yaw={s['yaw_span_deg']:+.1f} pitch={s['pitch_span_deg']:+.1f} -> {s['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
