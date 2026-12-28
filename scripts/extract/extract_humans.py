"""Phase 1: Local YOLO11-pose + ByteTrack 3D-ready human tracking (zero LLM)."""
from pathlib import Path
import json
import math
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


# COCO 17 keypoint indices
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16

CORE_W, CORE_H = 432.0, 243.0


def _smooth_series(vals, sigma=2.5, deadzone=0.0, is_angle=False):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n < 3:
        if is_angle:
            return ((arr + 180.0) % 360.0) - 180.0
        return arr
    if is_angle:
        arr = np.degrees(np.unwrap(np.radians(arr)))
    # Gaussian low-pass eliminates high-frequency YOLO jitter without SavGol ringing
    sm = gaussian_filter1d(arr, sigma=float(sigma), mode="nearest")
    if deadzone > 0.0:
        # Adaptive static deadzone: suppress sub-pixel micro-tremor when actor is essentially still
        out = sm.copy()
        for k in range(1, n):
            diff = abs(out[k] - out[k - 1])
            if diff < deadzone:
                out[k] = out[k - 1] * 0.85 + out[k] * 0.15
        sm = out
    if is_angle:
        sm = ((sm + 180.0) % 360.0) - 180.0
    return sm


def _estimate_yaws(kps, conf):
    """Estimate (body_yaw, head_yaw, head_down) degrees from 2D COCO keypoints."""
    # In core.py: body=0 faces camera (-Y), +90 faces right, -90 faces left, 180 faces away
    body_yaw = 0.0
    if conf[L_SH] > 0.3 and conf[R_SH] > 0.3:
        # Subject's left shoulder is at higher image X when facing camera
        dx = float(kps[L_SH, 0] - kps[R_SH, 0])
        dy = abs(float(kps[L_SH, 1] - kps[R_SH, 1]))
        sh_span = math.hypot(dx, dy)
        if conf[L_HIP] > 0.25 and conf[R_HIP] > 0.25:
            torso_h = max(
                6.0,
                abs(float((kps[L_HIP, 1] + kps[R_HIP, 1] - kps[L_SH, 1] - kps[R_SH, 1]) * 0.5)),
            )
            front_ratio = np.clip(abs(dx) / max(1.0, 0.72 * torso_h), 0.0, 1.0)
        else:
            front_ratio = 0.85
        # Determine facing front vs back using nose/eyes visibility & shoulder order
        face_vis = max(float(conf[NOSE]), float(conf[L_EYE]), float(conf[R_EYE]))
        nose_c = float(conf[NOSE])
        if face_vis < 0.38:
            # Facing away (back view)
            body_yaw = 180.0
        elif dx < 0 and nose_c < 0.62:
            # Reversed shoulder order without strong frontal nose => back view
            body_yaw = 180.0
        else:
            # Subtle angle off frontal
            turn = math.degrees(math.acos(float(np.clip(front_ratio, 0.2, 1.0))))
            # Use nose offset vs shoulder midpoint for sign; add small deadzone on wide-open frontal
            # shoulders so 1px nose jitter never flips +45/-45 while narrow side profiles keep their turn
            mid_sh_x = 0.5 * float(kps[L_SH, 0] + kps[R_SH, 0])
            sh_w_px = max(4.0, abs(dx))
            if nose_c > 0.32:
                nose_dx = float(kps[NOSE, 0]) - mid_sh_x
                if front_ratio > 0.65 and abs(nose_dx) < 0.08 * sh_w_px:
                    body_yaw = 0.0
                else:
                    sign = 1.0 if nose_dx >= 0.0 else -1.0
                    body_yaw = sign * min(55.0, turn * 0.75)
            else:
                body_yaw = 0.0

    head_yaw = body_yaw
    head_down = 0.0
    if abs(body_yaw) >= 150.0:
        # Decouple back-view head yaw using L/R ear visibility so head turns naturally (e.g. glancing right at window)
        ear_diff = float(conf[R_EAR] - conf[L_EAR])
        if ear_diff > 0.16:
            # Right ear visible -> turning head right toward +90 deg
            head_yaw = 180.0 - min(65.0, 25.0 + ear_diff * 55.0)
        elif ear_diff < -0.16:
            # Left ear visible -> turning head left toward 270 deg (-90)
            head_yaw = 180.0 + min(65.0, 25.0 + abs(ear_diff) * 55.0)
        # Also nudge head slightly if single ear x-position shifts sharply past shoulder midpoint
        elif conf[L_SH] > 0.25 and conf[R_SH] > 0.25 and max(float(conf[L_EAR]), float(conf[R_EAR])) > 0.25:
            mid_sh_x = 0.5 * float(kps[L_SH, 0] + kps[R_SH, 0])
            sh_w = max(8.0, abs(float(kps[L_SH, 0] - kps[R_SH, 0])))
            ear_x = float(kps[R_EAR, 0]) if conf[R_EAR] >= conf[L_EAR] else float(kps[L_EAR, 0])
            shift = np.clip((ear_x - mid_sh_x) / sh_w, -0.7, 0.7)
            head_yaw = 180.0 - float(shift * 55.0)
    elif conf[NOSE] > 0.35 and conf[L_SH] > 0.25 and conf[R_SH] > 0.25:
        mid_sh_x = 0.5 * float(kps[L_SH, 0] + kps[R_SH, 0])
        mid_sh_y = 0.5 * float(kps[L_SH, 1] + kps[R_SH, 1])
        sh_w = max(8.0, abs(float(kps[L_SH, 0] - kps[R_SH, 0])))
        nose_off = (float(kps[NOSE, 0]) - mid_sh_x) / sh_w
        head_yaw = float(np.clip(nose_off * 75.0, -70.0, 70.0))
        # Vertical pitch estimate
        neck_drop = (mid_sh_y - float(kps[NOSE, 1])) / sh_w
        head_down = float(np.clip((0.55 - neck_drop) * 28.0, -18.0, 22.0))
    return float(body_yaw), float(head_yaw), float(head_down)


def _estimate_head_center_and_size(kps, conf, box_xyxy, sx, sy, core_h: float = CORE_H):
    """Return (head_x, head_y, head_size) in core.w=432, core.h pixel space."""
    x1, y1, x2, y2 = box_xyxy
    bw = max(4.0, (x2 - x1) * sx)
    bh = max(8.0, (y2 - y1) * sy)
    # Use ear-ear or eye-eye or shoulder-hip ratio to compute robust mannequin size metric
    # In core.py: dep = 0.43 * scale * focal / size, where size ≈ head height / radius proxy
    head_pts = [idx for idx in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if conf[idx] > 0.3]
    if head_pts:
        hx = float(np.mean([kps[idx, 0] for idx in head_pts])) * sx
        hy = float(np.mean([kps[idx, 1] for idx in head_pts])) * sy
    else:
        hx = 0.5 * (x1 + x2) * sx
        hy = (y1 + 0.10 * (y2 - y1)) * sy

    # Robust size estimate (matches core.py head-size scale where full-body ≈ 20-40, close-up ≈ 85-260)
    has_hips = (conf[L_HIP] > 0.3 or conf[R_HIP] > 0.3)
    size_candidates = []
    if conf[L_SH] > 0.3 and conf[R_SH] > 0.3:
        sh_w = math.hypot((kps[L_SH, 0] - kps[R_SH, 0]) * sx, (kps[L_SH, 1] - kps[R_SH, 1]) * sy)
        # Shoulder width ~ 0.65m * scale vs core.py dep=0.43*scale*f/size => size ≈ 0.66 * sh_w
        if sh_w > 6.0:
            size_candidates.append(sh_w * 0.72)
    if conf[L_SH] > 0.3 and conf[R_SH] > 0.3 and conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3:
        sh_my = 0.5 * (kps[L_SH, 1] + kps[R_SH, 1]) * sy
        hp_my = 0.5 * (kps[L_HIP, 1] + kps[R_HIP, 1]) * sy
        torso_h = abs(hp_my - sh_my)
        if torso_h > 8.0:
            size_candidates.append(torso_h * 0.66)
    if conf[L_EAR] > 0.3 and conf[R_EAR] > 0.3:
        ear_w = abs(kps[L_EAR, 0] - kps[R_EAR, 0]) * sx
        if ear_w > 5.0:
            size_candidates.append(ear_w * 1.45)

    if size_candidates:
        size = float(np.median(size_candidates))
    else:
        size = float(bh * 0.23)

    # Close-up / side-profile safeguard: when hips are out of frame and the bbox fills
    # a large fraction of the frame height, foreshortened shoulder width or single-ear view can
    # severely underestimate head size. Avoid blindly multiplying medium-shot heights by 0.85
    # (which inflated medium shots to extreme close-ups); use a conservative width-aware floor.
    if not has_hips and bh >= core_h * 0.62:
        has_both_sh = (conf[L_SH] > 0.3 and conf[R_SH] > 0.3)
        if has_both_sh:
            closeup_floor = min(bh * 0.58, bw * 0.78)
        else:
            closeup_floor = min(bh * 0.52, bw * 0.75)
        size = max(size, closeup_floor)

    size = float(np.clip(size, 10.0, 260.0))
    return hx, hy, size


def _safe_pt(kps, conf, idx, sx, sy, fallback):
    if conf[idx] > 0.22:
        return (float(kps[idx, 0]) * sx, float(kps[idx, 1]) * sy)
    return fallback


def _safe_arm_pt(kps, conf, idx, sx, sy, fallback, core_h, is_wrist=False, elbow_pt=None, sz=30.0):
    """Safely extract 2D elbow/wrist keypoint, rejecting bottom-border-cropped hallucinations.

    In half-body / bust shots where the natural hanging wrist lies below the bottom frame edge
    (fallback[1] > 0.95 * core_h), 2D pose estimators clamp low-confidence wrists onto the bottom
    edge, artificially shortening the forearm and forcing 3D IK into a chicken-wing / backward bend.
    """
    min_conf = 0.30 if is_wrist else 0.26
    if conf[idx] <= min_conf:
        return fallback
    px = float(kps[idx, 0]) * sx
    py = float(kps[idx, 1]) * sy
    expect_offscreen = fallback[1] > core_h * 0.95
    if is_wrist and expect_offscreen:
        # Wrist clamped near bottom border or low-confidence while hanging downward -> extend naturally off-screen
        near_bottom = py >= core_h * 0.91
        hanging_low_conf = (elbow_pt is not None and py > elbow_pt[1] + 0.15 * sz and conf[idx] < 0.52)
        if near_bottom or hanging_low_conf:
            if elbow_pt is not None and elbow_pt[1] < core_h * 0.95:
                # Continue forearm naturally downward from visible elbow (full forearm ~0.84*sz)
                return (elbow_pt[0] * 0.5 + fallback[0] * 0.5, max(fallback[1], elbow_pt[1] + 0.84 * sz))
            return fallback
    elif (not is_wrist) and expect_offscreen and py >= core_h * 0.96 and conf[idx] < 0.45:
        return fallback
    return (px, py)


def _predict_px_cam_compensated(
    px: float,
    py: float,
    f_prev: int,
    f_curr: int,
    cam_mats: list | None,
    core_h: float,
    f_cam: float,
) -> tuple[float, float]:
    """Reproject a CORE_W x core_h pixel from f_prev to f_curr using exact 3D camera rotation."""
    if not cam_mats or f_prev < 0 or f_curr < 0 or f_prev >= len(cam_mats) or f_curr >= len(cam_mats):
        return px, py
    root_b = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    sign_b = np.diag([1.0, -1.0, -1.0])
    op1 = root_b @ np.asarray(cam_mats[f_prev], dtype=np.float64) @ sign_b
    op2 = root_b @ np.asarray(cam_mats[f_curr], dtype=np.float64) @ sign_b
    v_cam1 = np.array([(px - CORE_W * 0.5) / f_cam, (core_h * 0.5 - py) / f_cam, -1.0], dtype=np.float64)
    v_cam2 = op2.T @ (op1 @ v_cam1)
    if v_cam2[2] >= -0.15:
        return px, py
    pred_x = CORE_W * 0.5 + (v_cam2[0] / (-v_cam2[2])) * f_cam
    pred_y = core_h * 0.5 - (v_cam2[1] / (-v_cam2[2])) * f_cam
    return float(pred_x), float(pred_y)


def _stitch_tracklets(
    raw_tracks: dict,
    max_gap: int = 18,
    max_dist_px: float = 42.0,
    max_size_ratio: float = 1.65,
    cam_mats: list | None = None,
    core_h: float = 260.0,
    f_cam: float = 440.0,
):
    """Merge non-overlapping ByteTrack fragments of the same person using camera-compensated XY distance & head size."""
    tracks = {tid: dict(fmap) for tid, fmap in raw_tracks.items() if len(fmap) >= 3}
    eff_max_dist = min(max_dist_px, 34.0) if cam_mats else max_dist_px
    changed = True
    while changed:
        changed = False
        items = sorted(tracks.items(), key=lambda kv: min(kv[1].keys()))
        best = None
        best_cost = float("inf")
        for idx_a, (tid_a, map_a) in enumerate(items):
            end_a = max(map_a.keys())
            ra = map_a[end_a]["row"]
            for tid_b, map_b in items[idx_a + 1 :]:
                start_b = min(map_b.keys())
                gap = start_b - end_a
                if gap <= 0 or gap > max_gap:
                    continue
                rb = map_b[start_b]["row"]
                pred_x, pred_y = _predict_px_cam_compensated(ra[0], ra[1], end_a, start_b, cam_mats, core_h, f_cam)
                dist = math.hypot(pred_x - rb[0], pred_y - rb[1])
                sz_ratio = max(ra[2], rb[2]) / max(1.0, min(ra[2], rb[2]))
                # Allow slightly larger drift proportional to gap for walking actors
                allow_dist = eff_max_dist + gap * 1.6
                if dist <= allow_dist and sz_ratio <= max_size_ratio:
                    cost = dist + gap * 1.2 + (sz_ratio - 1.0) * 20.0
                    if cost < best_cost:
                        best_cost = cost
                        best = (tid_a, tid_b)
        if best is not None:
            ta, tb = best
            tracks[ta].update(tracks.pop(tb))
            changed = True
    return tracks


def _assign_palette_color(rank: int):
    # Official semantic palette order for clean readability
    order = ["red", "blue", "green", "yellow", "pink", "stone", "orange", "white"]
    return order[rank % len(order)]


def _imread(path: Path, flags=cv2.IMREAD_COLOR):
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def extract_humans(job: Path, camera_data: dict, model_name: str = "yolo11m-pose.pt", max_actors_per_shot: int | None = None):
    from ultralytics import YOLO

    frames_dir = job / "frames"
    fps_val = 30.0
    src_path = job / "source.json"
    if src_path.is_file():
        try:
            fps_raw = str(json.loads(src_path.read_text(encoding="utf-8-sig")).get("fps", "30"))
            fps_val = (
                float(fps_raw.split("/")[0]) / max(1e-6, float(fps_raw.split("/")[1]))
                if "/" in fps_raw else float(fps_raw)
            )
        except Exception:
            fps_val = 30.0
    model = YOLO(model_name)
    shots_out = []

    for sh in camera_data["shots"]:
        si, lo, hi = sh["index"], sh["start"], sh["end"]
        # Reset tracker cleanly per shot
        raw_tracks = {}
        frame_wh = None
        for i in range(lo, hi + 1):
            img_path = frames_dir / f"{i:04d}.jpg"
            im = _imread(img_path)
            if im is None:
                continue
            if frame_wh is None:
                frame_wh = (im.shape[1], im.shape[0])
            core_h = CORE_W * (float(im.shape[0]) / max(1.0, float(im.shape[1])))
            sx = CORE_W / float(im.shape[1])
            sy = core_h / float(im.shape[0])

            infer_imgsz = min(1920, max(640, int(math.ceil(max(im.shape[0], im.shape[1]) / 32.0)) * 32))
            results = model.track(
                im,
                persist=True,
                tracker="bytetrack.yaml",
                imgsz=infer_imgsz,
                conf=0.18,
                iou=0.50,
                verbose=False,
                device=0,
            )
            if not results or results[0].boxes is None or results[0].keypoints is None:
                continue
            r = results[0]
            boxes = r.boxes
            kps_all = r.keypoints.xy.cpu().numpy()
            confs_all = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kps_all.shape[:2])
            if boxes.id is None:
                continue
            ids = boxes.id.int().cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy()
            bconfs = boxes.conf.cpu().numpy()

            for tid, xyxy, bconf, kps, kconf in zip(ids, xyxys, bconfs, kps_all, confs_all):
                tid = int(tid)
                area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / float(im.shape[0] * im.shape[1])
                hx, hy, sz = _estimate_head_center_and_size(kps, kconf, xyxy, sx, sy, core_h=core_h)
                byaw, hyaw, hdown = _estimate_yaws(kps, kconf)
                arm_sgn = 1.0 if math.cos(math.radians(byaw)) >= 0.0 else -1.0
                re_fb = (hx - arm_sgn * 0.65 * sz, hy + 1.55 * sz)
                rw_fb = (hx - arm_sgn * 0.55 * sz, hy + 2.35 * sz)
                le_fb = (hx + arm_sgn * 0.65 * sz, hy + 1.55 * sz)
                lw_fb = (hx + arm_sgn * 0.55 * sz, hy + 2.35 * sz)
                re = _safe_arm_pt(kps, kconf, R_EL, sx, sy, re_fb, core_h, is_wrist=False, sz=sz)
                rw = _safe_arm_pt(kps, kconf, R_WR, sx, sy, rw_fb, core_h, is_wrist=True, elbow_pt=re, sz=sz)
                le = _safe_arm_pt(kps, kconf, L_EL, sx, sy, le_fb, core_h, is_wrist=False, sz=sz)
                lw = _safe_arm_pt(kps, kconf, L_WR, sx, sy, lw_fb, core_h, is_wrist=True, elbow_pt=le, sz=sz)
                # Detect seated posture heuristically via hip-to-knee vertical compression
                is_seated = False
                if kconf[L_HIP] > 0.25 and kconf[L_KNEE] > 0.25 and kconf[L_SH] > 0.25:
                    t_h = abs(kps[L_HIP, 1] - kps[L_SH, 1])
                    k_h = abs(kps[L_KNEE, 1] - kps[L_HIP, 1])
                    if t_h > 10 and k_h / t_h < 0.58:
                        is_seated = True
                foot_y = None
                ank_ys = [float(kps[idx, 1]) * sy for idx in (L_ANK, R_ANK) if kconf[idx] > 0.25]
                if ank_ys:
                    foot_y = max(ank_ys)
                else:
                    foot_y = float(xyxy[3]) * sy

                raw_tracks.setdefault(tid, {})[i] = {
                    "row": [hx, hy, sz, byaw, hyaw, hdown, re[0], re[1], rw[0], rw[1], le[0], le[1], lw[0], lw[1]],
                    "bbox": [float(xyxy[0]) * sx, float(xyxy[1]) * sy, float(xyxy[2]) * sx, float(xyxy[3]) * sy],
                    "foot_y": foot_y,
                    "area": area,
                    "conf": float(bconf),
                    "seated": is_seated,
                    "full_body": bool(len(ank_ys) >= 1 and (xyxy[3] * sy) < core_h - 4),
                    "raw_kps": kps.tolist(),
                }

        # Stitch broken ByteTrack fragments belonging to the same person (with 3D camera-rotation compensation)
        shot_core_h = CORE_W * (float(frame_wh[1]) / max(1.0, float(frame_wh[0]))) if frame_wh else 260.0
        raw_tracks = _stitch_tracklets(
            raw_tracks,
            max_gap=45,
            max_dist_px=48.0,
            max_size_ratio=1.70,
            cam_mats=camera_data.get("matrices"),
            core_h=shot_core_h,
            f_cam=float(sh.get("focal", 440.0) or 440.0),
        )

        # Keep meaningful tracks using dynamic length/area/confidence thresholds instead of hard 12f cutoff
        shot_len = hi - lo + 1
        kept = []
        for tid, frames_map in raw_tracks.items():
            n_f = len(frames_map)
            avg_area = float(np.mean([v["area"] for v in frames_map.values()]))
            avg_conf = float(np.mean([v["conf"] for v in frames_map.values()]))
            keep_track = (
                (n_f >= 4 and (avg_conf >= 0.55 or avg_area >= 0.04))
                or (n_f >= 6 and (shot_len < 40 or avg_conf >= 0.40 or avg_area >= 0.015))
                or (n_f >= 10)
            )
            if not keep_track:
                continue
            score = n_f * (avg_area ** 0.5) * (0.6 + 0.4 * avg_conf)
            kept.append((score, tid, frames_map, avg_area, avg_conf))
        kept.sort(key=lambda x: x[0], reverse=True)
        if max_actors_per_shot is not None:
            kept = kept[:max_actors_per_shot]

        actors = []
        for rank, (score, tid, frames_map, avg_area, avg_conf) in enumerate(kept):
            f_lo = min(frames_map.keys())
            f_hi = max(frames_map.keys())
            # Fill short internal gaps via linear interpolation
            f_keys = sorted(frames_map.keys())
            dense_rows = {}
            dense_bbox = {}
            dense_foot = {}
            for idx_k in range(len(f_keys)):
                f0 = f_keys[idx_k]
                dense_rows[f0] = frames_map[f0]["row"]
                dense_bbox[f0] = frames_map[f0]["bbox"]
                dense_foot[f0] = frames_map[f0]["foot_y"]
                if idx_k + 1 < len(f_keys):
                    f1 = f_keys[idx_k + 1]
                    if 1 < f1 - f0 <= 60:
                        r0 = np.asarray(frames_map[f0]["row"], dtype=np.float64)
                        r1 = np.asarray(frames_map[f1]["row"], dtype=np.float64)
                        b0 = np.asarray(frames_map[f0]["bbox"], dtype=np.float64)
                        b1 = np.asarray(frames_map[f1]["bbox"], dtype=np.float64)
                        for fm in range(f0 + 1, f1):
                            t = (fm - f0) / float(f1 - f0)
                            dense_rows[fm] = (r0 * (1 - t) + r1 * t).tolist()
                            dense_bbox[fm] = (b0 * (1 - t) + b1 * t).tolist()
                            dense_foot[fm] = frames_map[f0]["foot_y"] * (1 - t) + frames_map[f1]["foot_y"] * t

            # Build contiguous active segment from interpolated frames
            # Keep longest contiguous segment if fragmented
            all_fs = sorted(dense_rows.keys())
            segs = []
            cur = [all_fs[0]]
            for fm in all_fs[1:]:
                if fm == cur[-1] + 1:
                    cur.append(fm)
                else:
                    segs.append(cur)
                    cur = [fm]
            segs.append(cur)
            best_seg = max(segs, key=len)
            s_lo, s_hi = best_seg[0], best_seg[-1]
            # Extend to shot start/end if within 8 frames for clean cuts
            if s_lo - lo <= 8:
                for fm in range(lo, s_lo):
                    dense_rows[fm] = dense_rows[s_lo]
                    dense_bbox[fm] = dense_bbox[s_lo]
                    dense_foot[fm] = dense_foot[s_lo]
                s_lo = lo
            if hi - s_hi <= 8:
                for fm in range(s_hi + 1, hi + 1):
                    dense_rows[fm] = dense_rows[s_hi]
                    dense_bbox[fm] = dense_bbox[s_hi]
                    dense_foot[fm] = dense_foot[s_hi]
                s_hi = hi

            # Smooth 14 channels across [s_lo, s_hi]
            mat = np.asarray([dense_rows[fm] for fm in range(s_lo, s_hi + 1)], dtype=np.float64)

            # Edge-crop safeguard: when an actor enters/exits near left/right borders (<12% or >88% CORE_W),
            # 2D bbox truncation collapses head `sz` (pushing 3D depth meters away) and drags `y` down.
            # Freeze leading/trailing border frames' `sz` (and anomalous `y` jumps) from stable interior frames!
            edge_margin = 0.12 * CORE_W
            interior_idx = np.where((mat[:, 0] >= edge_margin) & (mat[:, 0] <= CORE_W - edge_margin))[0]
            if len(interior_idx) >= 3:
                first_in = int(interior_idx[0])
                last_in = int(interior_idx[-1])
                if first_in > 0:
                    enter_slice = interior_idx[:min(6, len(interior_idx))]
                    enter_sz = float(np.median(mat[enter_slice, 2]))
                    enter_y = float(np.median(mat[enter_slice, 1]))
                    mat[:first_in, 2] = enter_sz
                    y_jump = np.abs(mat[:first_in, 1] - enter_y) > max(10.0, 0.32 * enter_sz)
                    if np.any(y_jump):
                        mat[:first_in, 1] = np.where(y_jump, enter_y, mat[:first_in, 1])
                if last_in < len(mat) - 1:
                    exit_slice = interior_idx[max(0, len(interior_idx) - 6):]
                    exit_sz = float(np.median(mat[exit_slice, 2]))
                    exit_y = float(np.median(mat[exit_slice, 1]))
                    mat[last_in + 1:, 2] = exit_sz
                    y_jump = np.abs(mat[last_in + 1:, 1] - exit_y) > max(10.0, 0.32 * exit_sz)
                    if np.any(y_jump):
                        mat[last_in + 1:, 1] = np.where(y_jump, exit_y, mat[last_in + 1:, 1])
                med_in_sz = float(np.median(mat[interior_idx, 2]))
                if med_in_sz >= 22.0:
                    mat[:, 2] = np.clip(mat[:, 2], med_in_sz * 0.78, med_in_sz * 1.25)

            # Prevent close-up/exit-edge scale collapse when actor clips frame border
            med_sz = float(np.median(mat[:, 2]))
            if med_sz >= 55.0:
                mat[:, 2] = np.clip(mat[:, 2], med_sz * 0.78, med_sz * 1.22)

            # Distant-actor rotational spike suppression (fallback when Qwen4 is offline):
            # Apply a circular median filter (window=7) on body_yaw & head_yaw for small/distant actors
            # (med_sz < 22px) to remove 1-3 frame 0/180 or +/-50 flips WITHOUT erasing true side profiles!
            if med_sz < 22.0 and len(mat) >= 7:
                from scipy.ndimage import median_filter
                for yaw_col in (3, 4):
                    rad = np.deg2rad(mat[:, yaw_col])
                    ms = median_filter(np.sin(rad), size=7, mode="nearest")
                    mc = median_filter(np.cos(rad), size=7, mode="nearest")
                    mat[:, yaw_col] = np.rad2deg(np.arctan2(ms, mc))

            # Precompute per-frame camera yaw for [s_lo..s_hi] (used for pan-gated torso yaw & 3D world speed)
            cam_mats = camera_data.get("matrices")
            root_b = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
            sign_b = np.diag([1.0, -1.0, -1.0])
            cam_yaws = None
            if cam_mats and len(cam_mats) > s_hi:
                cy_list = []
                for fm_i in range(s_lo, s_hi + 1):
                    op_i = root_b @ np.asarray(cam_mats[fm_i], dtype=np.float64) @ sign_b
                    look_i = -op_i[:, 2]
                    cy_list.append(math.degrees(math.atan2(float(look_i[0]), float(look_i[1]))))
                cam_yaws = np.asarray(cy_list, dtype=np.float64)

            for col in range(mat.shape[1]):
                if col in (0, 1):
                    # Head/root XY position: lighter smoothing/deadzone to preserve subtle sway & nods
                    mat[:, col] = _smooth_series(mat[:, col], sigma=1.6, deadzone=0.20)
                elif col == 2:
                    # Size controls perspective depth: moderate smoothing kills breathing noise without freezing leans
                    mat[:, col] = _smooth_series(mat[:, col], sigma=3.0, deadzone=0.15)
                elif col == 3 and cam_yaws is not None and len(mat) >= 5:
                    # Pan-gated world-space torso body_yaw denoising:
                    # Smooth torso yaw in world space; ONLY apply stronger damping on frames where
                    # camera angular speed |d_cam_yaw| > 0.35 deg/frame (motion blur), leaving static/slow
                    # frames and all head_yaw / arm channels 100% crisp for subtle micro-motions!
                    cy_unw = np.rad2deg(np.unwrap(np.deg2rad(cam_yaws)))
                    cam_spd = np.abs(np.gradient(cy_unw))
                    blend = np.clip((cam_spd - 0.35) / 0.85, 0.0, 1.0)
                    wy_unw = np.rad2deg(np.unwrap(np.deg2rad(mat[:, 3] - cam_yaws)))
                    wy_light = gaussian_filter1d(wy_unw, sigma=1.8, mode="nearest")
                    wy_damped = gaussian_filter1d(wy_unw, sigma=4.2, mode="nearest")
                    wy_final = wy_light * (1.0 - blend) + wy_damped * blend
                    rel_final = wy_final + cam_yaws
                    mat[:, 3] = ((rel_final + 180.0) % 360.0) - 180.0
                elif col in (3, 4, 5):
                    # Head yaw & pitch (and fallback body_yaw): unwrap angles before light smoothing
                    mat[:, col] = _smooth_series(mat[:, col], sigma=1.8, deadzone=0.0, is_angle=True)
                else:
                    # Arms & wrists fed into IK solver: preserve small gestures while damping jitter
                    mat[:, col] = _smooth_series(mat[:, col], sigma=1.4, deadzone=0.25)
            # Clamp size >= 10 (raised to 260 to match close-up safeguard without clipping to 145)
            mat[:, 2] = np.clip(mat[:, 2], 10.0, 260.0)
            rows_dict = {str(fm): [round(float(v), 2) for v in mat[fm - s_lo]] for fm in range(s_lo, s_hi + 1)}
            seat_frac = float(np.mean([v["seated"] for v in frames_map.values()]))
            full_frac = float(np.mean([v["full_body"] for v in frames_map.values()]))
            avg_sz = float(np.mean(mat[:, 2]))

            # Compute 3D camera-compensated world positions on interior frames:
            # 1) Detects true stationary actors (reveals via camera pan) -> emits stationary=True + world_anchor
            # 2) Computes true 3D world speed (m/s) so camera pan NEVER falsely flags static people as walking!
            world_anchor = None
            is_stationary = False
            world_speed_mps = None
            f_cam = float(sh.get("focal", 440.0) or 440.0)
            if cam_mats and len(interior_idx) >= 8:
                sc_est = float(np.clip(0.95 + (0.04 if avg_sz > 55 else 0.0), 0.85, 1.05))
                w_pts = []
                w_frames = []
                for k_in in interior_idx:
                    fm_i = s_lo + int(k_in)
                    if 0 <= fm_i < len(cam_mats):
                        px_i, py_i, sz_i = mat[k_in, 0], mat[k_in, 1], max(6.0, mat[k_in, 2])
                        dep_i = 0.43 * sc_est * f_cam / sz_i
                        op_i = root_b @ np.asarray(cam_mats[fm_i], dtype=np.float64) @ sign_b
                        ray_i = op_i @ np.array([(px_i - CORE_W / 2.0) / f_cam, (core_h / 2.0 - py_i) / f_cam, -1.0])
                        w_pts.append(ray_i * dep_i)
                        w_frames.append(fm_i)
                if len(w_pts) >= 8:
                    wp = np.asarray(w_pts, dtype=np.float64)
                    wf = np.asarray(w_frames, dtype=np.float64)
                    med_w = np.median(wp, axis=0)
                    spread_xy = float(np.percentile(np.hypot(wp[:, 0] - med_w[0], wp[:, 1] - med_w[1]), 75))
                    world_anchor = [round(float(med_w[0]), 3), round(float(med_w[1]), 3), round(float(med_w[2]), 3)]
                    if spread_xy <= 0.45:
                        is_stationary = True
                    # Camera-compensated 3D horizontal speed (m/s) across consecutive interior frames
                    df_step = np.diff(wf)
                    valid_step = df_step >= 1.0
                    if np.any(valid_step):
                        d_xy = np.hypot(np.diff(wp[:, 0]), np.diff(wp[:, 1]))[valid_step]
                        world_speed_mps = float(np.median(d_xy / df_step[valid_step]) * fps_val)

            # Estimate walking motion from 3D camera-compensated world speed (fallback to 2D only if no camera)
            is_seated = seat_frac > 0.45
            if is_seated or is_stationary or avg_sz >= 68.0 or len(mat) < 12:
                is_walking = False
                walk_mag = 0.0
            elif world_speed_mps is not None:
                is_walking = world_speed_mps >= 0.45
                walk_mag = round(float(np.clip(world_speed_mps / 1.4, 0.30, 0.95)), 2) if is_walking else 0.0
            else:
                dx = np.diff(mat[:, 0])
                ds = np.diff(mat[:, 2])
                speed = float(np.median(np.hypot(dx, ds * 1.8)))
                is_walking = speed >= 0.30
                walk_mag = round(float(np.clip(speed / 1.4, 0.30, 0.95)), 2) if is_walking else 0.0

            quality_flags = []
            if avg_area < 0.004:
                quality_flags.append("tiny_actor")
            if avg_conf < 0.40:
                quality_flags.append("low_conf")
            if len(frames_map) < 10:
                quality_flags.append("short_track")
            if full_frac <= 0.35:
                quality_flags.append("partial_body")
            coverage = len(frames_map) / float(max(1, s_hi - s_lo + 1))
            if coverage < 0.50:
                quality_flags.append("sparse_track")
            is_tiny = "tiny_actor" in quality_flags
            pose_reliable = (not is_tiny) and ("low_conf" not in quality_flags)
            tier = "background" if is_tiny else ("primary" if (rank < 6 or avg_area >= 0.04) else "background")

            # Distant/background small-actor (<24px) world-velocity heading stabilization:
            # Prevents 180-deg occlusion spinning on walking background figures without affecting foreground leads (>=24px).
            yaw_mode = "pose"
            if avg_sz < 24.0 and cam_yaws is not None and cam_mats and len(mat) >= 4:
                sc_est2 = float(np.clip(0.95 + (0.04 if avg_sz > 55 else 0.0), 0.85, 1.05))
                w_all = np.zeros((len(mat), 3), dtype=np.float64)
                for k_i in range(len(mat)):
                    fm_i = s_lo + k_i
                    if 0 <= fm_i < len(cam_mats):
                        op_i = root_b @ np.asarray(cam_mats[fm_i], dtype=np.float64) @ sign_b
                        dep_i = 0.43 * sc_est2 * f_cam / max(4.5, mat[k_i, 2])
                        ray_i = op_i @ np.array([(mat[k_i, 0] - CORE_W / 2.0) / f_cam, (core_h / 2.0 - mat[k_i, 1]) / f_cam, -1.0])
                        w_all[k_i] = ray_i * dep_i
                sig_w = min(8.0, max(3.0, len(mat) / 6.0))
                wx_s = gaussian_filter1d(w_all[:, 0], sigma=sig_w, mode="nearest")
                wy_s = gaussian_filter1d(w_all[:, 1], sigma=sig_w, mode="nearest")
                vx_s = np.gradient(wx_s) * fps_val
                vy_s = np.gradient(wy_s) * fps_val
                spd_s = np.hypot(vx_s, vy_s)
                mov_mask = spd_s >= 0.35
                if is_walking and (not is_seated) and int(np.sum(mov_mask)) >= max(3, int(0.20 * len(mat))):
                    vel_wy = np.degrees(np.arctan2(vx_s, -vy_s))
                    valid_idx = np.where(mov_mask)[0]
                    tgt_wy = np.empty(len(mat), dtype=np.float64)
                    for k_i in range(len(mat)):
                        tgt_wy[k_i] = vel_wy[k_i] if mov_mask[k_i] else vel_wy[valid_idx[int(np.argmin(np.abs(valid_idx - k_i)))]]
                    unw_wy = np.degrees(np.unwrap(np.radians(tgt_wy)))
                    if len(unw_wy) >= 5:
                        unw_wy = gaussian_filter1d(unw_wy, sigma=4.0, mode="nearest")
                    lim_wy = np.empty_like(unw_wy)
                    lim_wy[0] = unw_wy[0]
                    for k_i in range(1, len(unw_wy)):
                        lim_wy[k_i] = lim_wy[k_i - 1] + max(-3.5, min(3.5, float(unw_wy[k_i] - lim_wy[k_i - 1])))
                    rel_y = ((lim_wy + cam_yaws + 180.0) % 360.0) - 180.0
                    mat[:, 3] = rel_y
                    mat[:, 4] = rel_y
                    rows_dict = {str(fm): [round(float(v), 2) for v in mat[fm - s_lo]] for fm in range(s_lo, s_hi + 1)}
                    yaw_mode = "world_velocity_heading"
                else:
                    rad_w = np.radians(mat[:, 3] - cam_yaws)
                    med_wy = math.degrees(math.atan2(float(np.mean(np.sin(rad_w))), float(np.mean(np.cos(rad_w)))))
                    rel_y = ((med_wy + cam_yaws + 180.0) % 360.0) - 180.0
                    mat[:, 3] = rel_y
                    mat[:, 4] = rel_y
                    rows_dict = {str(fm): [round(float(v), 2) for v in mat[fm - s_lo]] for fm in range(s_lo, s_hi + 1)}
                    yaw_mode = "world_locked_median"

            actors.append({
                "id": f"s{si}_a{rank}",
                "track_id": tid,
                "label": f"角色{rank + 1} · 镜{si + 1:02d}",
                "color": _assign_palette_color(rank),
                "tier": tier,
                "pose_reliable": pose_reliable,
                "avg_conf": round(avg_conf, 3),
                "avg_area": round(avg_area, 4),
                "quality_flags": quality_flags,
                "active": [s_lo, s_hi],
                "scale": round(float(np.clip(0.95 + (0.04 if avg_sz > 55 else 0.0), 0.85, 1.05)), 2),
                "seated": is_seated,
                "stationary": is_stationary,
                "world_anchor": world_anchor,
                "walking": is_walking,
                "walk_mag": walk_mag,
                "yaw_mode": yaw_mode,
                "full_body": full_frac > 0.35,
                "avg_size": round(avg_sz, 2),
                "avg_foot_y": round(float(np.median(list(dense_foot.values()))), 2),
                "avg_bbox": [round(float(v), 2) for v in np.median(list(dense_bbox.values()), axis=0)],
                "rows": rows_dict,
            })

        shots_out.append({
            "index": si,
            "start": lo,
            "end": hi,
            "actors": actors,
        })

    # Reset model weights off GPU cleanly
    del model
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"shots": shots_out}


if __name__ == "__main__":
    import sys
    job_path = Path(sys.argv[1]).resolve()
    cam = json.loads((job_path / "_local_camera.json").read_text(encoding="utf-8"))
    res = extract_humans(job_path, cam)
    out = job_path / "_local_humans.json"
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("HUMANS_OK")
    for sh in res["shots"]:
        print(f"  shot {sh['index']}: {len(sh['actors'])} actors")
        for a in sh["actors"]:
            print(f"    {a['id']} ({a['color']}) active={a['active']} avg_size={a['avg_size']} seated={a['seated']} full={a['full_body']}")
