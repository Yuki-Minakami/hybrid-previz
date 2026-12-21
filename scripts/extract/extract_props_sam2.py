"""Phase 2+ Upgrade: Open-vocabulary Grounding DINO + SAM2.1 silhouette/axis extraction (zero LLM)."""
from pathlib import Path
import json
import math
import cv2
import numpy as np
from PIL import Image


CORE_W, CORE_H = 432.0, 243.0

OPEN_VOCAB_PROMPT = (
    "broom. flower bouquet. bouquet. potted plant. vase. table lamp. "
    "painting. chair. bench. wooden door."
)


def _imread(path: Path, flags=cv2.IMREAD_COLOR):
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def _avg_color_masked(rgb_img, mask):
    if mask is None or int(mask.sum()) < 10:
        return [140, 134, 124]
    pixels = rgb_img[mask]
    med = np.median(pixels, axis=0)
    return [int(np.clip(med[0], 30, 235)), int(np.clip(med[1], 30, 235)), int(np.clip(med[2], 30, 235))]


def _mask_pca_endpoints(mask):
    """Return (top_xy_norm, bot_xy_norm, angle_deg) of an elongated binary mask using PCA."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    h, w = mask.shape[:2]
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    p_lo = mean + axis * float(np.percentile(proj, 3))
    p_hi = mean + axis * float(np.percentile(proj, 97))
    # Order so top (smaller Y) is first
    if p_lo[1] > p_hi[1]:
        p_lo, p_hi = p_hi, p_lo
    ang = math.degrees(math.atan2(p_hi[1] - p_lo[1], p_hi[0] - p_lo[0]))
    return (
        [round(float(p_lo[0]) / w, 4), round(float(p_lo[1]) / h, 4)],
        [round(float(p_hi[0]) / w, 4), round(float(p_hi[1]) / h, 4)],
        round(ang, 1),
    )


def _match_nearest_actor(cx_n, cy_n, frame_idx, actors):
    best_id = None
    best_dist = 0.28
    for a in actors:
        row = a["rows"].get(str(frame_idx))
        if not row:
            continue
        # Check distance to actor torso center (~hx, hy + 1.4*sz) in normalized coords
        ax = float(row[0]) / CORE_W
        ay = float(row[1] + row[2] * 1.35) / CORE_H
        d = math.hypot(cx_n - ax, (cy_n - ay) * 0.7)
        if d < best_dist:
            best_dist = d
            best_id = a["id"]
    return best_id


def _normalize_label(raw_label: str):
    s = raw_label.lower().strip()
    if "broom" in s:
        return "broom"
    if "bouquet" in s or "flower" in s:
        return "bouquet"
    if "plant" in s:
        return "potted_plant"
    if "vase" in s:
        return "vase"
    if "lamp" in s:
        return "lamp"
    if "painting" in s:
        return "painting"
    if "bench" in s:
        return "bench"
    if "chair" in s:
        return "chair"
    if "door" in s:
        return "door"
    return s.replace(" ", "_")


def extract_props_sam2(job: Path, camera_data: dict, humans_data: dict, scene_data: dict):
    import torch
    from transformers import (
        AutoProcessor,
        AutoModelForZeroShotObjectDetection,
        Sam2Model,
        Sam2Processor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames_dir = job / "frames"
    depth_dir = job / "_local_depth"

    print("Loading Grounding-DINO-tiny...", flush=True)
    dino_id = "IDEA-Research/grounding-dino-tiny"
    dino_proc = AutoProcessor.from_pretrained(dino_id)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device)
    dino_model.eval()

    print("Loading SAM2.1-hiera-tiny...", flush=True)
    sam_id = "facebook/sam2.1-hiera-tiny"
    sam_proc = None
    sam_model = None
    try:
        sam_proc = Sam2Processor.from_pretrained(sam_id)
        sam_model = Sam2Model.from_pretrained(sam_id).to(device)
        sam_model.eval()
    except Exception as e:
        print(f"SAM2 load fallback (bbox mode): {e}", flush=True)

    for sh_cam, sh_hum, sh_scn in zip(camera_data["shots"], humans_data["shots"], scene_data["shots"]):
        si, lo, hi = sh_cam["index"], sh_cam["start"], sh_cam["end"]
        mid_f = (lo + hi) // 2
        sample_frames = sorted(set([mid_f, min(hi, lo + int((hi - lo) * 0.78)), hi]))
        d_path = depth_dir / f"shot{si:02d}_mid_depth.png"
        d_mid = _imread(d_path, cv2.IMREAD_GRAYSCALE)
        d_norm = (d_mid.astype(np.float32) / 255.0) if d_mid is not None else np.full((243, 432), 0.5, dtype=np.float32)

        actors = sh_hum["actors"]
        merged = {}

        for sf in sample_frames:
            im_bgr = _imread(frames_dir / f"{sf:04d}.jpg")
            if im_bgr is None:
                continue
            im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            h, w = im_rgb.shape[:2]
            pil_img = Image.fromarray(im_rgb)

            inputs = dino_proc(images=pil_img, text=OPEN_VOCAB_PROMPT, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = dino_model(**inputs)
            res = dino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.26,
                text_threshold=0.24,
                target_sizes=[(h, w)],
            )[0]

            boxes = res["boxes"].cpu().numpy() if len(res["boxes"]) else np.zeros((0, 4))
            scores = res["scores"].cpu().numpy() if len(res["scores"]) else np.zeros((0,))
            labels = res.get("text_labels", res.get("labels", []))

            # Run SAM2 mask refinement on all boxes for this frame
            masks = [None] * len(boxes)
            if sam_model is not None and len(boxes) > 0:
                try:
                    sam_inputs = sam_proc(
                        images=pil_img,
                        input_boxes=[boxes.tolist()],
                        return_tensors="pt",
                    ).to(device)
                    with torch.no_grad():
                        sam_out = sam_model(**sam_inputs)
                    pred = sam_proc.post_process_masks(
                        sam_out.pred_masks.cpu(),
                        sam_inputs["original_sizes"],
                        sam_inputs["reshaped_input_sizes"],
                    )[0]
                    # Pick best mask channel (index 0) per box
                    for bi in range(min(len(boxes), pred.shape[0])):
                        m = pred[bi, 0].numpy() > 0.0
                        masks[bi] = m
                except Exception as e:
                    print(f"  SAM2 mask skipped on shot {si} f{sf}: {e}", flush=True)

            for bi, (box, sc, raw_lbl) in enumerate(zip(boxes, scores, labels)):
                lbl = _normalize_label(str(raw_lbl))
                x1, y1, x2, y2 = [float(v) for v in box]
                bw_n = (x2 - x1) / w
                bh_n = (y2 - y1) / h
                if bw_n * bh_n < 0.0015 or bw_n * bh_n > 0.68:
                    continue
                cx_n = 0.5 * (x1 + x2) / w
                cy_n = 0.5 * (y1 + y2) / h

                # Depth using clean SAM2 mask when available
                m_full = masks[bi]
                if m_full is not None and int(m_full.sum()) > 20:
                    m_small = cv2.resize(m_full.astype(np.uint8), (432, 243), interpolation=cv2.INTER_NEAREST) > 0
                    d_val = float(np.median(d_norm[m_small])) if int(m_small.sum()) > 5 else 0.5
                    rgb = _avg_color_masked(im_rgb, m_full)
                    pca = _mask_pca_endpoints(m_full) if lbl == "broom" else None
                else:
                    dx1, dx2 = max(0, int(x1 / w * 432)), min(432, max(int(x1 / w * 432) + 1, int(x2 / w * 432)))
                    dy1, dy2 = max(0, int(y1 / h * 243)), min(243, max(int(y1 / h * 243) + 1, int(y2 / h * 243)))
                    d_val = float(np.median(d_norm[dy1:dy2, dx1:dx2]))
                    rgb = _avg_color_masked(im_rgb, None)
                    pca = None

                # Keep highest-confidence instance per semantic bucket
                bucket = (lbl, int(cx_n * 5))
                if lbl in ("broom", "bouquet"):
                    bucket = (lbl, 0)
                if bucket in merged and merged[bucket]["conf"] >= float(sc):
                    continue

                owner = _match_nearest_actor(cx_n, cy_n, sf, actors) if lbl in ("broom", "bouquet") else None
                dep_m = (2.6 + (1.0 - d_val) * 3.4) if sh_scn["scene_type"] == "closeup" else (3.0 + (1.0 - d_val) * 9.0)
                merged[bucket] = {
                    "class": lbl,
                    "label": lbl,
                    "frame": sf,
                    "conf": round(float(sc), 3),
                    "cx_norm": round(cx_n, 4),
                    "cy_norm": round(cy_n, 4),
                    "bw_norm": round(bw_n, 4),
                    "bh_norm": round(bh_n, 4),
                    "bbox_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                    "dep_m": round(dep_m, 2),
                    "rgb": rgb,
                    "mask_used": bool(m_full is not None and int(m_full.sum()) > 20),
                    "owner_actor": owner,
                    "pca": pca,
                }

        # Combine cleanly with existing YOLO props (prefer Grounding DINO + SAM2 detections)
        sh_scn["props_open_vocab"] = sorted(merged.values(), key=lambda x: x["conf"], reverse=True)[:12]
        print(
            f"  shot {si}: open_vocab={len(sh_scn['props_open_vocab'])} -> "
            + ", ".join(f"{p['class']}({p['conf']:.2f}{'★' if p['owner_actor'] else ''})" for p in sh_scn["props_open_vocab"]),
            flush=True,
        )

    del dino_model, dino_proc
    if sam_model is not None:
        del sam_model, sam_proc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scene_data


if __name__ == "__main__":
    import sys
    job_path = Path(sys.argv[1]).resolve()
    cam = json.loads((job_path / "_local_camera.json").read_text(encoding="utf-8"))
    hum = json.loads((job_path / "_local_humans.json").read_text(encoding="utf-8"))
    scn = json.loads((job_path / "_local_scene.json").read_text(encoding="utf-8"))
    updated = extract_props_sam2(job_path, cam, hum, scn)
    (job_path / "_local_scene.json").write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
    print("OPEN_VOCAB_SAM2_OK")
