"""Phase 1: Deterministic camera rotation & focal-length extraction (zero LLM)."""
from pathlib import Path
import json
import math
import cv2
import numpy as np


def _rotation_from_flow(prev_gray, curr_gray, focal_px):
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=450, qualityLevel=0.01, minDistance=12, blockSize=7
    )
    if pts0 is None or len(pts0) < 16:
        return np.eye(3, dtype=np.float64)
    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts0, None, winSize=(21, 21), maxLevel=3
    )
    ok = (status.reshape(-1) == 1)
    p0 = pts0[ok].reshape(-1, 2)
    p1 = pts1[ok].reshape(-1, 2)
    if len(p0) < 12:
        return np.eye(3, dtype=np.float64)
    h, w = prev_gray.shape[:2]
    dx = p1[:, 0] - p0[:, 0]
    dy = p1[:, 1] - p0[:, 1]
    med_x, med_y = float(np.median(dx)), float(np.median(dy))
    mad = float(np.median(np.hypot(dx - med_x, dy - med_y))) + 1e-3
    inliers = np.hypot(dx - med_x, dy - med_y) < max(3.5, 3.0 * mad)
    if int(inliers.sum()) >= 8:
        med_x = float(np.median(dx[inliers]))
        med_y = float(np.median(dy[inliers]))
    # Pure rotational approximation in optical camera frame (x right, y down, z forward)
    yaw = math.atan2(-med_x, focal_px)
    pitch = math.atan2(med_y, focal_px)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    return rx @ ry


def _imread(path: Path, flags=cv2.IMREAD_COLOR):
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def _estimate_shot_focal(frames_dir: Path, lo: int, hi: int, target_w: float = 432.0):
    """Heuristic focal length in 432px-wide camera space based on camera motion & framing."""
    sample = _imread(frames_dir / f"{lo:04d}.jpg")
    if sample is None:
        return 480.0
    h, w = sample.shape[:2]
    # Standard cinema lens range mapped to 432px sensor width: 35mm-50mm equivalent
    # Compute global motion magnitude across shot to gently bias wide vs telephoto
    step = max(1, (hi - lo) // 8)
    mags = []
    prev = None
    for i in range(lo, hi + 1, step):
        im = _imread(frames_dir / f"{i:04d}.jpg", cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        small = cv2.resize(im, (320, int(320 * h / w)))
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev, small, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mags.append(float(np.median(np.hypot(flow[..., 0], flow[..., 1]))))
        prev = small
    med_mag = float(np.median(mags)) if mags else 0.0
    if med_mag < 0.8:
        # Static/tripod shot: slightly longer normal-tele focal works well for interiors/closeups
        return 500.0
    return 440.0


def extract_camera(job: Path):
    source = json.loads((job / "source.json").read_text(encoding="utf-8-sig"))
    num_frames = int(source["num_frames"])
    starts = sorted(int(s) for s in source["starts"])
    if not starts or starts[0] != 0:
        starts = [0] + [s for s in starts if s > 0]
    shots = []
    for idx, lo in enumerate(starts):
        hi = (starts[idx + 1] - 1) if idx + 1 < len(starts) else (num_frames - 1)
        shots.append({"index": idx, "start": lo, "end": hi})

    frames_dir = job / "frames"
    ref_cam_path = job / "reference_camera.json"
    cam_matrices = None
    if ref_cam_path.is_file():
        raw = json.loads(ref_cam_path.read_text(encoding="utf-8"))
        # Support either list of 3x3 matrices or dict keyed by frame/shot
        if isinstance(raw, list) and len(raw) >= num_frames:
            cam_matrices = [np.asarray(m, dtype=np.float64).tolist() for m in raw[:num_frames]]
        elif isinstance(raw, dict):
            vals = raw.get("matrices") or raw.get("rotations")
            if isinstance(vals, list) and len(vals) >= num_frames:
                cam_matrices = [np.asarray(m, dtype=np.float64).tolist() for m in vals[:num_frames]]

    if cam_matrices is None:
        cam_matrices = []
        for sh in shots:
            lo, hi = sh["start"], sh["end"]
            R = np.eye(3, dtype=np.float64)
            prev = None
            shot_mats = []
            for i in range(lo, hi + 1):
                im = _imread(frames_dir / f"{i:04d}.jpg", cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    h0, w0 = im.shape[:2]
                    small_h = max(64, int(round(432.0 * h0 / max(1.0, float(w0)))))
                    small = cv2.resize(im, (432, small_h))
                    if prev is not None:
                        dR = _rotation_from_flow(prev, small, 460.0)
                        R = dR @ R
                        # Re-orthonormalize via SVD
                        u, _, vt = np.linalg.svd(R)
                        R = u @ vt
                    prev = small
                shot_mats.append(R.tolist())
            cam_matrices.extend(shot_mats)

    # Smooth matrix sequence per shot using SVD rotation averaging; lock near-static shots to eliminate background drift
    for sh in shots:
        lo, hi = sh["start"], sh["end"]
        arr = np.asarray(cam_matrices[lo : hi + 1], dtype=np.float64)
        smoothed = []
        win = 5
        for k in range(len(arr)):
            a = max(0, k - win)
            b = min(len(arr), k + win + 1)
            M = arr[a:b].mean(axis=0)
            u, _, vt = np.linalg.svd(M)
            R = u @ vt
            if np.linalg.det(R) < 0:
                u[:, -1] *= -1
                R = u @ vt
            smoothed.append(R.tolist())
        # Measure total pan/tilt span and peak excursion
        R0 = np.asarray(smoothed[0])
        R1 = np.asarray(smoothed[-1])
        dR = R1 @ R0.T
        yaw_deg = math.degrees(math.atan2(dR[0, 2], dR[2, 2]))
        pitch_deg = math.degrees(math.asin(float(np.clip(-dR[1, 2], -1.0, 1.0))))
        if abs(yaw_deg) < 2.5 and abs(pitch_deg) < 1.5:
            # Lock static tripod shot to one clean average rotation matrix
            M_all = np.asarray(smoothed).mean(axis=0)
            u, _, vt = np.linalg.svd(M_all)
            R_lock = u @ vt
            if np.linalg.det(R_lock) < 0:
                u[:, -1] *= -1
                R_lock = u @ vt
            smoothed = [R_lock.tolist()] * len(smoothed)
            yaw_deg, pitch_deg = 0.0, 0.0
        cam_matrices[lo : hi + 1] = smoothed
        sh["focal"] = round(_estimate_shot_focal(frames_dir, lo, hi), 1)
        sh["yaw_span_deg"] = round(yaw_deg, 2)
        sh["pitch_span_deg"] = round(pitch_deg, 2)
        sh["static_locked"] = (yaw_deg == 0.0 and pitch_deg == 0.0)

    return {"num_frames": num_frames, "shots": shots, "matrices": cam_matrices}


if __name__ == "__main__":
    import sys
    job_path = Path(sys.argv[1]).resolve()
    res = extract_camera(job_path)
    out = job_path / "_local_camera.json"
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"CAMERA_OK shots={len(res['shots'])} frames={res['num_frames']}")
    for sh in res["shots"]:
        print(f"  shot {sh['index']}: {sh['start']}..{sh['end']} f={sh['focal']} yaw={sh['yaw_span_deg']} pitch={sh['pitch_span_deg']}")
