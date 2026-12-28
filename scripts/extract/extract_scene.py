"""Phase 2: Depth Pro 2 (preferred, metric depth + focal) / Depth Anything V2 + YOLO11 scene geometry & 3D props (zero LLM).

Upgraded to use Apple Depth Pro 2 (depthpro2-h) when installed in the extractor Python environment:
- Saves per-shot start/mid/end metric depth maps (.npz, meters in 432px canonical space) + estimated focal length.
- Measures true open-sky ratio, horizon height, metric ground plane z_floor, left/center/right metric depth profiles,
  and retaining-wall / slope cues.
- Projects YOLO11m props into true metric 3D coordinates (x_m, y_m, z_m) and metric size (w_m, h_m).
Falls back seamlessly to Depth-Anything-V2-Small if depth_pro_2 is unavailable.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import cv2
import numpy as np


CORE_W = 432.0

# COCO object classes relevant to architectural/interior/outdoor blocking
PROP_CLASSES = {
    "chair": ("椅子", "brown"),
    "couch": ("沙发", "brown"),
    "potted plant": ("盆栽", "green"),
    "bed": ("床铺", "white"),
    "dining table": ("桌子", "brown"),
    "bench": ("长椅", "brown"),
    "vase": ("花瓶", "brown"),
    "bottle": ("瓶子", "brown"),
    "cup": ("杯子", "white"),
    "laptop": ("电脑", "stone"),
    "tv": ("屏幕", "stone"),
    "car": ("车辆", "stone"),
    "truck": ("货车", "white"),
    "bus": ("车辆", "white"),
    "umbrella": ("雨伞", "white"),
    "handbag": ("包袋", "blue"),
    "backpack": ("背包", "brown"),
    "suitcase": ("行李箱", "brown"),
    "clock": ("时钟", "white"),
}


def _avg_color_rgb(bgr_img, x1, y1, x2, y2):
    h, w = bgr_img.shape[:2]
    xa, xb = max(0, int(x1)), min(w, int(x2))
    ya, yb = max(0, int(y1)), min(h, int(y2))
    if xb <= xa or yb <= ya:
        return [140, 134, 124]
    patch = bgr_img[ya:yb, xa:xb]
    med = np.median(patch.reshape(-1, 3), axis=0)
    return [int(np.clip(med[2], 32, 225)), int(np.clip(med[1], 32, 225)), int(np.clip(med[0], 32, 225))]


def _detect_doorway_opening(rgb_img, depth_norm):
    """Detect tall bright central/near-central vertical doorway seam in an interior shot."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    x_lo, x_hi = int(w * 0.25), int(w * 0.78)
    y_lo, y_hi = int(h * 0.12), int(h * 0.78)
    roi = gray[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    bright_col = np.percentile(roi, 85, axis=0)
    base = float(np.median(bright_col))
    peak_idx = int(np.argmax(bright_col))
    peak_val = float(bright_col[peak_idx])
    if peak_val < max(175.0, base + 65.0):
        return None
    left_side = float(np.median(bright_col[max(0, peak_idx - 60):max(1, peak_idx - 8)])) if peak_idx > 10 else 255.0
    right_side = float(np.median(bright_col[min(len(bright_col) - 1, peak_idx + 8):min(len(bright_col), peak_idx + 60)])) if peak_idx < len(bright_col) - 10 else 255.0
    if peak_val - left_side < 45.0 or peak_val - right_side < 45.0:
        return None
    thresh = 0.55 * (peak_val + max(left_side, right_side))
    lx = peak_idx
    while lx > 0 and bright_col[lx] > thresh:
        lx -= 1
    rx = peak_idx
    while rx < len(bright_col) - 1 and bright_col[rx] > thresh:
        rx += 1
    seam_w = max(2, rx - lx)
    if seam_w > int(w * 0.18):
        return None
    cx = (x_lo + 0.5 * (lx + rx)) / float(w)
    dh, dw = depth_norm.shape[:2]
    d_xl = int((x_lo + lx) * dw / w)
    d_xr = max(d_xl + 1, int((x_lo + rx) * dw / w))
    d_yl, d_yh = int(y_lo * dh / h), max(1, int(y_hi * dh / h))
    return {
        "center_x_norm": round(float(cx), 3),
        "seam_w_norm": round(float(seam_w) / float(w), 3),
        "peak_brightness": round(peak_val, 1),
        "depth_hint": round(float(np.median(depth_norm[d_yl:d_yh, d_xl:d_xr])), 3),
    }


def _classify_scene_type(bgr_img, depth_norm, actors, yaw_span_deg=0.0, sky_ratio=0.0):
    """Classify shot into 'closeup', 'corridor_interior', or 'outdoor_street'."""
    h, w = bgr_img.shape[:2]
    max_actor_sz = max((a["avg_size"] for a in actors), default=0.0)
    if max_actor_sz >= 72.0:
        return "closeup"
    if sky_ratio >= 0.08 or abs(float(yaw_span_deg)) > 12.0:
        return "outdoor_street"
    b, g, r = cv2.split(bgr_img[: int(h * 0.55), :].astype(np.float32))
    green_frac = float(np.mean((g > r + 4.0) & (g > b + 6.0)))
    if green_frac > 0.14:
        return "outdoor_street"
    dh, dw = depth_norm.shape[:2]
    top_slice = depth_norm[: int(dh * 0.28), :]
    bot_slice = depth_norm[int(dh * 0.72):, :]
    left_slice = depth_norm[int(dh * 0.25): int(dh * 0.75), : int(dw * 0.22)]
    right_slice = depth_norm[int(dh * 0.25): int(dh * 0.75), int(dw * 0.78):]
    center_slice = depth_norm[int(dh * 0.25): int(dh * 0.70), int(dw * 0.35): int(dw * 0.65)]
    side_closer = (0.5 * (float(np.median(left_slice)) + float(np.median(right_slice))) - float(np.median(center_slice))) > 0.08
    top_mean_luma = float(cv2.cvtColor(bgr_img[: int(h * 0.25), :], cv2.COLOR_BGR2GRAY).mean())
    if side_closer and top_mean_luma < 145.0:
        return "corridor_interior"
    if top_mean_luma >= 120.0 and float(np.median(top_slice)) < float(np.median(bot_slice)) - 0.10:
        return "outdoor_street"
    return "corridor_interior"


def _estimate_floor_z(actors, focal, core_h, metric_depth=None):
    """Estimate ground-plane z_floor using Depth Pro 2 metric ground band + standing actors."""
    actor_vals = []
    for a in actors:
        if not a.get("full_body") or a.get("seated"):
            continue
        sc = float(a.get("scale", 1.0))
        rows = list(a["rows"].values())
        if not rows:
            continue
        mid_row = rows[len(rows) // 2]
        hy = float(mid_row[1])
        sz = float(mid_row[2])
        dep = 0.43 * sc * focal / max(10.0, sz)
        if metric_depth is not None:
            dh, dw = metric_depth.shape[:2]
            px = int(np.clip(mid_row[0] * dw / CORE_W, 0, dw - 1))
            py = int(np.clip((hy + sz * 1.4) * dh / core_h, 0, dh - 1))
            patch = metric_depth[max(0, py - 4):min(dh, py + 5), max(0, px - 4):min(dw, px + 5)]
            fin = patch[np.isfinite(patch) & (patch > 0.5) & (patch < 80.0)]
            if fin.size >= 4:
                dep = float(np.median(fin))
        z_head = (core_h * 0.5 - hy) / focal * dep
        actor_vals.append(z_head - 1.78 * sc)

    if metric_depth is not None:
        dh, dw = metric_depth.shape[:2]
        # Sample lower-center road/floor band (76%..95% height, 25%..75% width)
        ys = np.arange(int(dh * 0.76), int(dh * 0.95))
        xs = np.arange(int(dw * 0.25), int(dw * 0.75))
        band = metric_depth[np.ix_(ys, xs)]
        mask = np.isfinite(band) & (band > 1.2) & (band < 60.0)
        if int(mask.sum()) >= 40:
            yy = np.broadcast_to(ys[:, None], band.shape)[mask]
            dd = band[mask]
            y_canon = yy * (core_h / float(dh))
            z_ground = (core_h * 0.5 - y_canon) / focal * dd
            z_med = float(np.median(z_ground))
            if actor_vals:
                return round(float(min(z_med, min(actor_vals))), 3)
            return round(z_med, 3)

    if actor_vals:
        return round(float(min(actor_vals)), 3)
    return -1.42


def _analyze_metric_background(metric_depth: np.ndarray, focal_px: float, core_h: float) -> dict:
    """Extract real metric 3D background cues (sky ratio, horizon, region depths, slope cues) from Depth Pro 2."""
    dh, dw = metric_depth.shape[:2]
    sky_mask = (~np.isfinite(metric_depth)) | (metric_depth > 150.0)
    sky_ratio = float(np.mean(sky_mask))

    # Estimate horizon y from lowest row where >= 25% of pixels are sky/very far (>80m)
    far_mask = (~np.isfinite(metric_depth)) | (metric_depth > 80.0)
    row_far = far_mask.mean(axis=1)
    sky_rows = np.where(row_far >= 0.25)[0]
    horizon_y_norm = round(float(sky_rows[-1]) / float(dh), 3) if sky_rows.size > 0 else 0.15

    def _med_finite(patch):
        fin = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 150.0)]
        return round(float(np.median(fin)), 2) if fin.size >= 10 else None

    regions = {
        "left_mid_m": _med_finite(metric_depth[int(dh * 0.20):int(dh * 0.72), :int(dw * 0.28)]),
        "center_mid_m": _med_finite(metric_depth[int(dh * 0.25):int(dh * 0.70), int(dw * 0.35):int(dw * 0.65)]),
        "right_mid_m": _med_finite(metric_depth[int(dh * 0.20):int(dh * 0.72), int(dw * 0.72):]),
        "bottom_ground_m": _med_finite(metric_depth[int(dh * 0.76):int(dh * 0.96), int(dw * 0.20):int(dw * 0.80)]),
        "upper_bg_m": _med_finite(metric_depth[int(dh * 0.05):int(dh * 0.30), int(dw * 0.20):int(dw * 0.80)]),
    }

    # Check if upper-left / mid-left is a nearby sloped retaining wall (closer than center & monotonically increasing depth)
    left_close_wall = bool(
        regions["left_mid_m"] is not None
        and regions["center_mid_m"] is not None
        and regions["left_mid_m"] < regions["center_mid_m"] * 0.78
    )
    right_close_wall = bool(
        regions["right_mid_m"] is not None
        and regions["center_mid_m"] is not None
        and regions["right_mid_m"] < regions["center_mid_m"] * 0.78
    )

    return {
        "sky_ratio": round(sky_ratio, 3),
        "horizon_y_norm": horizon_y_norm,
        "region_depths_m": regions,
        "left_close_structure": left_close_wall,
        "right_close_structure": right_close_wall,
        "dp2_focal_px": round(float(focal_px), 1),
    }


def _extract_vertical_bands(bgr_img, depth_norm):
    """Detect repetitive vertical architectural segments (pillars/trees/windows) from edges + depth."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    gx = np.abs(cv2.Sobel(gray[int(h * 0.08): int(h * 0.72), :], cv2.CV_32F, 1, 0, ksize=3))
    col_energy = gx.mean(axis=0)
    col_smooth = cv2.GaussianBlur(col_energy.reshape(1, -1), (15, 1), 0).ravel()
    peaks = []
    thr = float(np.percentile(col_smooth, 80))
    for x in range(8, w - 8):
        if col_smooth[x] >= thr and col_smooth[x] == np.max(col_smooth[x - 8: x + 9]):
            if not peaks or x - peaks[-1] > int(w * 0.07):
                peaks.append(x)
    return [round(p / float(w), 3) for p in peaks[:8]]


def _imread(path: Path, flags=cv2.IMREAD_COLOR):
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def _imwrite(path: Path, img):
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def _depth_to_vis_norm(d_arr: np.ndarray, is_metric: bool) -> np.ndarray:
    """Convert metric depth (meters) or disparity to normalized [0..1] where 1=near, 0=far."""
    if is_metric:
        inv = np.where(np.isfinite(d_arr) & (d_arr > 0.2), 1.0 / np.clip(d_arr, 0.2, 200.0), 0.0)
        lo = float(np.percentile(inv, 2))
        hi = float(np.percentile(inv, 98))
        return np.clip((inv - lo) / max(1e-5, hi - lo), 0.0, 1.0).astype(np.float32)
    d_min, d_max = float(d_arr.min()), float(d_arr.max())
    return ((d_arr - d_min) / max(1e-5, d_max - d_min)).astype(np.float32)


def _load_depth_backend(torch_mod):
    """Try loading Apple Depth Pro 2 (depthpro2-h, bf16 on CUDA); fallback to Depth-Anything-V2-Small."""
    try:
        from depth_pro_2 import create_model_and_transforms
        prec = torch_mod.bfloat16 if torch_mod.cuda.is_available() else torch_mod.float32
        print("Loading Depth Pro 2 (depthpro2-h, metric depth + focal)...", flush=True)
        model, transform = create_model_and_transforms("depthpro2-h", precision=prec)
        return ("depth_pro_2", model, transform)
    except Exception as exc:
        print(f"[WARN] Depth Pro 2 unavailable ({exc}); falling back to Depth-Anything-V2-Small...", flush=True)
        from transformers import pipeline
        device = 0 if torch_mod.cuda.is_available() else -1
        pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=device,
            dtype=torch_mod.float16 if device == 0 else torch_mod.float32,
        )
        return ("depth_anything_v2", pipe, None)


def extract_scene(job: Path, camera_data: dict, humans_data: dict):
    import torch
    from PIL import Image
    from ultralytics import YOLO

    source = json.loads((job / "source.json").read_text(encoding="utf-8-sig"))
    src_w, src_h = int(source["width"]), int(source["height"])
    core_h = CORE_W * src_h / float(src_w)
    canon_w, canon_h = int(round(CORE_W)), int(round(core_h))

    frames_dir = job / "frames"
    depth_dir = job / "_local_depth"
    depth_dir.mkdir(exist_ok=True)

    backend_name, depth_model, depth_transform = _load_depth_backend(torch)
    is_metric = (backend_name == "depth_pro_2")

    # Stage 1: run depth on all shot keyframes FIRST, then free depth VRAM before YOLO11m
    shot_depth_cache: dict[int, dict] = {}
    for sh_cam in camera_data["shots"]:
        si, lo, hi = sh_cam["index"], sh_cam["start"], sh_cam["end"]
        mid_f = (lo + hi) // 2
        tagged = [("start", lo), ("mid", mid_f), ("end", hi)]
        seen_f: dict[int, tuple[np.ndarray, float]] = {}
        focals_432: list[float] = []
        d_norms: list[np.ndarray] = []
        mid_metric: np.ndarray | None = None

        for tag, sf in tagged:
            if sf in seen_f:
                d_arr, f_432 = seen_f[sf]
            else:
                im_bgr = _imread(frames_dir / f"{sf:04d}.jpg")
                if im_bgr is None:
                    continue
                im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
                if is_metric:
                    res = depth_model.infer(depth_transform(im_rgb), f_px=None)
                    d_raw = res["depth"].detach().float().cpu().numpy()
                    f_raw = float(res["focallength_px"].item() if hasattr(res["focallength_px"], "item") else res["focallength_px"])
                    # Resize metric depth to canonical (canon_h, canon_w) and scale focal to 432px width
                    d_arr = cv2.resize(d_raw, (canon_w, canon_h), interpolation=cv2.INTER_LINEAR)
                    f_432 = f_raw * (CORE_W / float(d_raw.shape[1]))
                else:
                    out = depth_model(Image.fromarray(im_rgb))
                    d_raw = np.asarray(out["depth"], dtype=np.float32)
                    d_arr = cv2.resize(d_raw, (canon_w, canon_h), interpolation=cv2.INTER_LINEAR)
                    f_432 = float(sh_cam["focal"])
                seen_f[sf] = (d_arr, f_432)

            focals_432.append(f_432)
            d_norm = _depth_to_vis_norm(d_arr, is_metric)
            d_norms.append(d_norm)
            if is_metric:
                np.savez_compressed(
                    depth_dir / f"shot{si:02d}_{tag}_metric.npz",
                    depth=d_arr.astype(np.float32),
                    focallength_px=np.float32(f_432),
                    frame=np.int32(sf),
                )
            if tag == "mid":
                mid_metric = d_arr if is_metric else None
                _imwrite(depth_dir / f"shot{si:02d}_mid_depth.png", (d_norm * 255.0).astype(np.uint8))

        shot_depth_cache[si] = {
            "d_mid_norm": d_norms[1] if len(d_norms) >= 2 else (d_norms[0] if d_norms else np.zeros((canon_h, canon_w), np.float32)),
            "mid_metric": mid_metric,
            "dp2_focal_px": float(np.median(focals_432)) if focals_432 else float(sh_cam["focal"]),
            "keyframes": {"start": lo, "mid": mid_f, "end": hi},
        }

    # Free Depth Pro 2 VRAM before loading YOLO11m
    del depth_model, depth_transform
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Loading YOLO11m detector...", flush=True)
    det_model = YOLO("yolo11m.pt")
    device_arg = 0 if torch.cuda.is_available() else "cpu"

    shots_scene = []
    for sh_cam, sh_hum in zip(camera_data["shots"], humans_data["shots"]):
        si, lo, hi = sh_cam["index"], sh_cam["start"], sh_cam["end"]
        dc = shot_depth_cache[si]
        d_mid = dc["d_mid_norm"]
        mid_metric = dc["mid_metric"]
        focal = dc["dp2_focal_px"] if is_metric else float(sh_cam["focal"])
        actors = sh_hum["actors"]
        mid_f = (lo + hi) // 2

        mid_bgr = _imread(frames_dir / f"{mid_f:04d}.jpg")
        mid_rgb = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2RGB)
        h, w = mid_bgr.shape[:2]

        metric_bg = _analyze_metric_background(mid_metric, focal, core_h) if mid_metric is not None else {}
        sky_ratio = float(metric_bg.get("sky_ratio", 0.0))
        scene_type = _classify_scene_type(mid_bgr, d_mid, actors, yaw_span_deg=sh_cam.get("yaw_span_deg", 0.0), sky_ratio=sky_ratio)
        z_floor = _estimate_floor_z(actors, focal, core_h, metric_depth=mid_metric)
        doorway = _detect_doorway_opening(mid_rgb, d_mid) if scene_type == "corridor_interior" else None
        vert_bands = _extract_vertical_bands(mid_bgr, d_mid)

        col_floor = _avg_color_rgb(mid_bgr, w * 0.25, h * 0.80, w * 0.75, h * 0.98)
        col_left = _avg_color_rgb(mid_bgr, 0, h * 0.20, w * 0.18, h * 0.65)
        col_right = _avg_color_rgb(mid_bgr, w * 0.82, h * 0.20, w, h * 0.65)
        col_back = _avg_color_rgb(mid_bgr, w * 0.30, h * 0.15, w * 0.70, h * 0.55)
        col_ceil = _avg_color_rgb(mid_bgr, w * 0.25, 0, w * 0.75, h * 0.15)

        carpet_patch = mid_bgr[int(h * 0.68): int(h * 0.98), int(w * 0.38): int(w * 0.62)]
        cp_med = np.median(carpet_patch.reshape(-1, 3), axis=0)
        has_carpet = bool(cp_med[2] > cp_med[1] + 28 and cp_med[2] > cp_med[0] + 18)
        carpet_rgb = [int(cp_med[2]), int(cp_med[1]), int(cp_med[0])] if has_carpet else None

        # Detect props via YOLO11m and lift to true 3D metric coordinates using Depth Pro 2
        props = []
        seen_keys = set()
        for sf in (mid_f, hi):
            im_bgr = _imread(frames_dir / f"{sf:04d}.jpg")
            if im_bgr is None:
                continue
            det_res = det_model.predict(im_bgr, conf=0.22, verbose=False, device=device_arg)
            if not det_res or det_res[0].boxes is None:
                continue
            names = det_res[0].names
            for b in det_res[0].boxes:
                cls_name = str(names[int(b.cls.item())])
                if cls_name not in PROP_CLASSES:
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
                cx_n = 0.5 * (x1 + x2) / w
                cy_n = 0.5 * (y1 + y2) / h
                bw_n = (x2 - x1) / w
                bh_n = (y2 - y1) / h
                if bw_n * bh_n < 0.002 or bw_n * bh_n > 0.60:
                    continue
                bucket = (cls_name, int(cx_n * 8), int(cy_n * 8))
                if bucket in seen_keys:
                    continue
                seen_keys.add(bucket)

                dx1, dx2 = max(0, int((cx_n - bw_n * 0.35) * canon_w)), min(canon_w, int((cx_n + bw_n * 0.35) * canon_w))
                dy1, dy2 = max(0, int((cy_n - bh_n * 0.35) * canon_h)), min(canon_h, int((cy_n + bh_n * 0.35) * canon_h))
                if mid_metric is not None:
                    patch = mid_metric[dy1:max(dy1 + 1, dy2), dx1:max(dx1 + 1, dx2)]
                    fin = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 120.0)]
                    dep_m = float(np.median(fin)) if fin.size >= 4 else 8.0
                else:
                    d_val = float(np.median(d_mid[dy1:max(dy1 + 1, dy2), dx1:max(dx1 + 1, dx2)]))
                    dep_m = (2.6 + (1.0 - d_val) * 3.4) if scene_type == "closeup" else (3.2 + (1.0 - d_val) * 9.5)

                # Metric 3D camera-space position & physical size
                cx_px, cy_px = cx_n * CORE_W, cy_n * core_h
                x_cam = (cx_px - CORE_W * 0.5) / focal * dep_m
                z_cam = (core_h * 0.5 - cy_px) / focal * dep_m
                w_m = (bw_n * CORE_W) / focal * dep_m
                h_m = (bh_n * core_h) / focal * dep_m

                label_cn, col_name = PROP_CLASSES[cls_name]
                props.append({
                    "class": cls_name,
                    "label": label_cn,
                    "color": col_name,
                    "rgb": _avg_color_rgb(im_bgr, x1, y1, x2, y2),
                    "cx_norm": round(cx_n, 3),
                    "cy_norm": round(cy_n, 3),
                    "bw_norm": round(bw_n, 3),
                    "bh_norm": round(bh_n, 3),
                    "dep_m": round(dep_m, 2),
                    "cam_xyz_m": [round(x_cam, 2), round(dep_m, 2), round(z_cam, 2)],
                    "size_wh_m": [round(w_m, 2), round(h_m, 2)],
                    "conf": round(float(b.conf.item()), 3),
                })

        back_y = (
            float(metric_bg["region_depths_m"].get("center_mid_m") or 14.0)
            if is_metric and metric_bg.get("region_depths_m")
            else (5.2 if scene_type == "closeup" else (11.8 if scene_type == "corridor_interior" else 18.0))
        )
        entry = {
            "index": si,
            "start": lo,
            "end": hi,
            "depth_backend": backend_name,
            "scene_type": scene_type,
            "z_floor": z_floor,
            "back_y": round(back_y, 2),
            "colors": {
                "floor": col_floor,
                "left": col_left,
                "right": col_right,
                "back": col_back,
                "ceiling": col_ceil,
            },
            "has_carpet": has_carpet,
            "carpet_rgb": carpet_rgb,
            "doorway": doorway,
            "vertical_bands": vert_bands,
            "props": props[:12],
        }
        if metric_bg:
            entry["metric_background"] = metric_bg
        shots_scene.append(entry)

    del det_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"depth_backend": backend_name, "shots": shots_scene}


if __name__ == "__main__":
    import sys
    job_path = Path(sys.argv[1]).resolve()
    cam = json.loads((job_path / "_local_camera.json").read_text(encoding="utf-8"))
    hum = json.loads((job_path / "_local_humans.json").read_text(encoding="utf-8"))
    res = extract_scene(job_path, cam, hum)
    out = job_path / "_local_scene.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SCENE_OK backend={res['depth_backend']}")
    for sh in res["shots"]:
        mb = sh.get("metric_background", {})
        print(
            f"  shot {sh['index']}: type={sh['scene_type']} z_floor={sh['z_floor']} back_y={sh['back_y']} "
            f"dp2_f={mb.get('dp2_focal_px')} sky={mb.get('sky_ratio')} props={len(sh['props'])}"
        )
