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
            # Use nose offset vs shoulder midpoint for sign; default frontal neutral if nose low-conf
            mid_sh_x = 0.5 * float(kps[L_SH, 0] + kps[R_SH, 0])
            if nose_c > 0.32:
                sign = 1.0 if kps[NOSE, 0] > mid_sh_x else -1.0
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


def _stitch_tracklets(raw_tracks: dict, max_gap: int = 18, max_dist_px: float = 42.0, max_size_ratio: float = 1.65):
    """Merge non-overlapping ByteTrack fragments of the same person based on gap, XY distance & head size."""
    tracks = {tid: dict(fmap) for tid, fmap in raw_tracks.items() if len(fmap) >= 3}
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
                dist = math.hypot(ra[0] - rb[0], ra[1] - rb[1])
                sz_ratio = max(ra[2], rb[2]) / max(1.0, min(ra[2], rb[2]))
                # Allow slightly larger drift proportional to gap for walking actors
                allow_dist = max_dist_px + gap * 1.8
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
                re_fb = (hx - 0.65 * sz, hy + 1.55 * sz)
                rw_fb = (hx - 0.55 * sz, hy + 2.35 * sz)
                le_fb = (hx + 0.65 * sz, hy + 1.55 * sz)
                lw_fb = (hx + 0.55 * sz, hy + 2.35 * sz)
                re = _safe_pt(kps, kconf, R_EL, sx, sy, re_fb)
                rw = _safe_pt(kps, kconf, R_WR, sx, sy, rw_fb)
                le = _safe_pt(kps, kconf, L_EL, sx, sy, le_fb)
                lw = _safe_pt(kps, kconf, L_WR, sx, sy, lw_fb)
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

        # Stitch broken ByteTrack fragments belonging to the same person (temporal gap <= 45, close XY & size)
        raw_tracks = _stitch_tracklets(raw_tracks, max_gap=45, max_dist_px=48.0, max_size_ratio=1.70)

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
            # Prevent close-up/exit-edge scale collapse when actor clips frame border
            med_sz = float(np.median(mat[:, 2]))
            if med_sz >= 55.0:
                mat[:, 2] = np.clip(mat[:, 2], med_sz * 0.78, med_sz * 1.22)
            for col in range(mat.shape[1]):
                if col in (0, 1):
                    # Head/root XY position: lighter smoothing/deadzone to preserve subtle sway & nods
                    mat[:, col] = _smooth_series(mat[:, col], sigma=1.6, deadzone=0.20)
                elif col == 2:
                    # Size controls perspective depth: moderate smoothing kills breathing noise without freezing leans
                    mat[:, col] = _smooth_series(mat[:, col], sigma=3.0, deadzone=0.15)
                elif col in (3, 4, 5):
                    # Body/head yaw & pitch: unwrap angles before smoothing to prevent 180/-180 flips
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

            # Estimate walking motion from horizontal + depth-scale velocity (excluding seated actors)
            is_seated = seat_frac > 0.45
            if len(mat) >= 12 and not is_seated and avg_sz < 68.0:
                dx = np.diff(mat[:, 0])
                ds = np.diff(mat[:, 2])
                speed = float(np.median(np.hypot(dx, ds * 1.8)))
                is_walking = speed >= 0.30
                walk_mag = round(float(np.clip(speed / 1.4, 0.30, 0.95)), 2) if is_walking else 0.0
            else:
                is_walking = False
                walk_mag = 0.0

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
                "walking": is_walking,
                "walk_mag": walk_mag,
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
