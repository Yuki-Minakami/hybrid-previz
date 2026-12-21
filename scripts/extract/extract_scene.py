"""Phase 2: Depth Anything V2 + YOLO11 scene geometry, corridor/room planes, pillars & props (zero LLM)."""
from pathlib import Path
import json
import math
import cv2
import numpy as np


CORE_W, CORE_H = 432.0, 243.0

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
    "umbrella": ("雨伞", "blue"),
    "handbag": ("包袋", "brown"),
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
    # BGR -> RGB, keep tasteful desaturated architectural range
    rgb = [int(np.clip(med[2], 32, 225)), int(np.clip(med[1], 32, 225)), int(np.clip(med[0], 32, 225))]
    return rgb


def _detect_doorway_opening(rgb_img, depth_norm):
    """Detect tall bright central/near-central vertical doorway seam in an interior shot."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    # Look in middle band for a tall narrow bright strip flanked by darker vertical panels (door leaves)
    x_lo, x_hi = int(w * 0.25), int(w * 0.78)
    y_lo, y_hi = int(h * 0.12), int(h * 0.78)
    roi = gray[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    col_med = np.median(roi, axis=0)
    col_p85 = np.percentile(roi, 85, axis=0)
    bright_col = col_p85
    base = float(np.median(bright_col))
    peak_idx = int(np.argmax(bright_col))
    peak_val = float(bright_col[peak_idx])
    if peak_val < max(175.0, base + 65.0):
        return None
    # Check that region has darker door panels on both sides
    left_side = float(np.median(bright_col[max(0, peak_idx - 60):max(1, peak_idx - 8)])) if peak_idx > 10 else 255.0
    right_side = float(np.median(bright_col[min(len(bright_col) - 1, peak_idx + 8):min(len(bright_col), peak_idx + 60)])) if peak_idx < len(bright_col) - 10 else 255.0
    if peak_val - left_side < 45.0 or peak_val - right_side < 45.0:
        return None
    # Measure bright seam width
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
    return {
        "center_x_norm": round(float(cx), 3),
        "seam_w_norm": round(float(seam_w) / float(w), 3),
        "peak_brightness": round(peak_val, 1),
        "depth_hint": round(float(np.median(depth_norm[y_lo:y_hi, x_lo + lx:x_lo + rx + 1])), 3),
    }


def _classify_scene_type(bgr_img, depth_norm, actors, yaw_span_deg=0.0):
    """Classify shot into 'closeup', 'corridor_interior', or 'outdoor_street'."""
    h, w = bgr_img.shape[:2]
    max_actor_sz = max((a["avg_size"] for a in actors), default=0.0)
    if max_actor_sz >= 72.0:
        return "closeup"
    # Wide camera pans (>12 deg) are overwhelmingly outdoor street / wide tracking shots
    if abs(float(yaw_span_deg)) > 12.0:
        return "outdoor_street"
    # Detect green foliage ratio in upper half
    b, g, r = cv2.split(bgr_img[: int(h * 0.55), :].astype(np.float32))
    green_frac = float(np.mean((g > r + 4.0) & (g > b + 6.0)))
    if green_frac > 0.14:
        return "outdoor_street"
    # Check vertical depth gradient & top-region brightness
    top_slice = depth_norm[: int(h * 0.28), :]
    bot_slice = depth_norm[int(h * 0.72) :, :]
    left_slice = depth_norm[int(h * 0.25) : int(h * 0.75), : int(w * 0.22)]
    right_slice = depth_norm[int(h * 0.25) : int(h * 0.75), int(w * 0.78) :]
    center_slice = depth_norm[int(h * 0.25) : int(h * 0.70), int(w * 0.35) : int(w * 0.65)]
    side_closer_than_center = (0.5 * (float(np.median(left_slice)) + float(np.median(right_slice))) - float(np.median(center_slice))) > 0.08
    top_mean_luma = float(cv2.cvtColor(bgr_img[: int(h * 0.25), :], cv2.COLOR_BGR2GRAY).mean())
    if side_closer_than_center and top_mean_luma < 145.0:
        return "corridor_interior"
    if top_mean_luma >= 120.0 and float(np.median(top_slice)) < float(np.median(bot_slice)) - 0.10:
        return "outdoor_street"
    return "corridor_interior"


def _estimate_floor_z(actors, focal):
    """Compute floor height strictly below all standing actors so nobody sinks into the floor."""
    vals = []
    for a in actors:
        if not a.get("full_body") or a.get("seated"):
            continue
        sc = a["scale"]
        rows = list(a["rows"].values())
        if not rows:
            continue
        mid_row = rows[len(rows) // 2]
        hy = mid_row[1]
        sz = mid_row[2]
        dep = 0.43 * sc * focal / max(10.0, sz)
        z_head = (CORE_H * 0.5 - hy) / focal * dep
        z_feet = z_head - 1.82 * sc
        vals.append(z_feet)
    if vals:
        # Use minimum (lowest) standing foot plane so closer foreground actors never sink
        return round(float(min(vals)), 3)
    return -1.42


def _extract_vertical_bands(bgr_img, depth_norm):
    """Detect repetitive vertical architectural segments (pillars/trees/windows) from edges + depth."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # Strong vertical gradients
    gx = np.abs(cv2.Sobel(gray[int(h * 0.08) : int(h * 0.72), :], cv2.CV_32F, 1, 0, ksize=3))
    col_energy = gx.mean(axis=0)
    col_smooth = cv2.GaussianBlur(col_energy.reshape(1, -1), (15, 1), 0).ravel()
    peaks = []
    thr = float(np.percentile(col_smooth, 80))
    for x in range(8, w - 8):
        if col_smooth[x] >= thr and col_smooth[x] == np.max(col_smooth[x - 8 : x + 9]):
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


def extract_scene(job: Path, camera_data: dict, humans_data: dict):
    import torch
    from transformers import pipeline
    from ultralytics import YOLO

    frames_dir = job / "frames"
    depth_dir = job / "_local_depth"
    depth_dir.mkdir(exist_ok=True)

    device = 0 if torch.cuda.is_available() else -1
    print("Loading Depth-Anything-V2-Small...", flush=True)
    depth_pipe = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Small-hf",
        device=device,
        torch_dtype=torch.float16 if device == 0 else torch.float32,
    )
    print("Loading YOLO11m detector...", flush=True)
    det_model = YOLO("yolo11m.pt")

    shots_scene = []
    for sh_cam, sh_hum in zip(camera_data["shots"], humans_data["shots"]):
        si, lo, hi = sh_cam["index"], sh_cam["start"], sh_cam["end"]
        focal = sh_cam["focal"]
        actors = sh_hum["actors"]
        mid_f = (lo + hi) // 2
        sample_frames = sorted(set([lo, mid_f, hi]))

        # Use midpoint frame for primary layout, average depth stats across 3 samples
        mid_bgr = _imread(frames_dir / f"{mid_f:04d}.jpg")
        mid_rgb = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2RGB)
        h, w = mid_bgr.shape[:2]

        from PIL import Image
        depth_maps = []
        for sf in sample_frames:
            im_bgr = _imread(frames_dir / f"{sf:04d}.jpg")
            if im_bgr is None:
                continue
            im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            out = depth_pipe(Image.fromarray(im_rgb))
            d_arr = np.asarray(out["depth"], dtype=np.float32)
            d_arr = cv2.resize(d_arr, (432, 243), interpolation=cv2.INTER_LINEAR)
            d_min, d_max = float(d_arr.min()), float(d_arr.max())
            d_norm = (d_arr - d_min) / max(1e-5, d_max - d_min)
            depth_maps.append(d_norm)
            if sf == mid_f:
                vis = (d_norm * 255.0).astype(np.uint8)
                _imwrite(depth_dir / f"shot{si:02d}_mid_depth.png", vis)

        d_mid = depth_maps[len(depth_maps) // 2] if depth_maps else np.zeros((243, 432), dtype=np.float32)
        scene_type = _classify_scene_type(mid_bgr, d_mid, actors, yaw_span_deg=sh_cam.get("yaw_span_deg", 0.0))
        z_floor = _estimate_floor_z(actors, focal)
        doorway = _detect_doorway_opening(mid_rgb, d_mid) if scene_type == "corridor_interior" else None
        vert_bands = _extract_vertical_bands(mid_bgr, d_mid)

        # Sample ambient colors from real source frame
        col_floor = _avg_color_rgb(mid_bgr, w * 0.25, h * 0.80, w * 0.75, h * 0.98)
        col_left = _avg_color_rgb(mid_bgr, 0, h * 0.20, w * 0.18, h * 0.65)
        col_right = _avg_color_rgb(mid_bgr, w * 0.82, h * 0.20, w, h * 0.65)
        col_back = _avg_color_rgb(mid_bgr, w * 0.30, h * 0.15, w * 0.70, h * 0.55)
        col_ceil = _avg_color_rgb(mid_bgr, w * 0.25, 0, w * 0.75, h * 0.15)
        # Detect red-ish carpet along lower-center strip (common corridor leading line)
        carpet_patch = mid_bgr[int(h * 0.68) : int(h * 0.98), int(w * 0.38) : int(w * 0.62)]
        cp_med = np.median(carpet_patch.reshape(-1, 3), axis=0)
        has_carpet = bool(cp_med[2] > cp_med[1] + 28 and cp_med[2] > cp_med[0] + 18)
        carpet_rgb = [int(cp_med[2]), int(cp_med[1]), int(cp_med[0])] if has_carpet else None

        # Detect props via YOLO11m on midpoint & end frame
        props = []
        seen_keys = set()
        for sf in (mid_f, hi):
            im_bgr = _imread(frames_dir / f"{sf:04d}.jpg")
            if im_bgr is None:
                continue
            det_res = det_model.predict(im_bgr, conf=0.22, verbose=False, device=0 if device == 0 else "cpu")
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
                # Deduplicate roughly overlapping detections across frames
                bucket = (cls_name, int(cx_n * 8), int(cy_n * 8))
                if bucket in seen_keys:
                    continue
                seen_keys.add(bucket)
                # Map depth disparity [0..1] to reasonable world depth (closer=larger disparity)
                dx1, dx2 = max(0, int(cx_n * 432 - bw_n * 216)), min(432, int(cx_n * 432 + bw_n * 216))
                dy1, dy2 = max(0, int(cy_n * 243 - bh_n * 121)), min(243, int(cy_n * 243 + bh_n * 121))
                d_val = float(np.median(d_mid[dy1:max(dy1 + 1, dy2), dx1:max(dx1 + 1, dx2)]))
                # Heuristic metric depth: closeup 2.0-5.0m, normal 3.0-11.0m
                if scene_type == "closeup":
                    dep_m = 2.6 + (1.0 - d_val) * 3.4
                else:
                    dep_m = 3.2 + (1.0 - d_val) * 9.5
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
                    "conf": round(float(b.conf.item()), 3),
                })

        # Compute shot depth span for walls/pillars
        back_y = 5.2 if scene_type == "closeup" else (11.8 if scene_type == "corridor_interior" else 18.0)
        shots_scene.append({
            "index": si,
            "start": lo,
            "end": hi,
            "scene_type": scene_type,
            "z_floor": z_floor,
            "back_y": back_y,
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
            "props": props[:10],
        })

    del depth_pipe, det_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"shots": shots_scene}


if __name__ == "__main__":
    import sys
    job_path = Path(sys.argv[1]).resolve()
    cam = json.loads((job_path / "_local_camera.json").read_text(encoding="utf-8"))
    hum = json.loads((job_path / "_local_humans.json").read_text(encoding="utf-8"))
    res = extract_scene(job_path, cam, hum)
    out = job_path / "_local_scene.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SCENE_OK")
    for sh in res["shots"]:
        print(f"  shot {sh['index']}: type={sh['scene_type']} z_floor={sh['z_floor']} back_y={sh['back_y']} carpet={sh['has_carpet']} doorway={bool(sh['doorway'])} props={len(sh['props'])}")
