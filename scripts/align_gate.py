"""Automated alignment gate & read-only scanner comparing Blender audit/frames.json
against _local_humans.json for every frame (0..num_frames-1).

NEVER modifies any job, .blend, video, or delivery ZIP.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

CANON_W = 432.0
CANON_H = 243.0


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _orig_heads_by_frame(hum: dict[str, Any]) -> dict[int, list[tuple[float, float, float, str]]]:
    """Return {frame_idx: [(nx, ny, nsize, actor_id), ...]} in normalized [0..1] coords."""
    by_f: dict[int, list[tuple[float, float, float, str]]] = {}
    for shot in hum.get("shots", []):
        for a in shot.get("actors", []):
            aid = str(a.get("id", "?"))
            rows = a.get("rows", {})
            for fk, rv in rows.items():
                try:
                    fi = int(fk)
                except ValueError:
                    continue
                if not isinstance(rv, (list, tuple)) or len(rv) < 3:
                    continue
                px, py, sz = float(rv[0]), float(rv[1]), float(rv[2])
                nx, ny = px / CANON_W, py / CANON_H
                nsz = sz / CANON_W
                if -0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05:
                    by_f.setdefault(fi, []).append((nx, ny, nsz, aid))
    return by_f


def _match_error(orig: list[tuple[float, float, float, str]],
                 rend: list[tuple[float, float, str]]) -> tuple[int, float, float]:
    """Greedy nearest-neighbor match in [0..1] frame space.
    Returns (matched_count, mean_dist, max_dist).
    """
    if not orig or not rend:
        return 0, 1.0, 1.0
    used = set()
    dists = []
    for ox, oy, _osz, _oid in orig:
        best_j = -1
        best_d = 9e9
        for j, (rx, ry, _rid) in enumerate(rend):
            if j in used:
                continue
            d = math.hypot(ox - rx, oy - ry)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            dists.append(best_d)
    if not dists:
        return 0, 1.0, 1.0
    return len(dists), sum(dists) / len(dists), max(dists)


def evaluate_job(job: Path) -> dict[str, Any]:
    """Evaluate one job strictly read-only."""
    aud_path = job / "audit.json"
    hum_path = job / "_local_humans.json"
    build_path = job / "build.py"

    uses_local_humans = False
    if build_path.exists():
        btxt = build_path.read_text(encoding="utf-8", errors="ignore")
        uses_local_humans = "_local_humans.json" in btxt

    if not aud_path.exists():
        return dict(job=job.name, status="MISSING_AUDIT", uses_local_humans=uses_local_humans)
    if not hum_path.exists():
        return dict(job=job.name, status="MISSING_HUMANS", uses_local_humans=uses_local_humans)

    aud = _load_json(aud_path)
    frames_path = job / aud["folder"] / "frames.json"
    if not frames_path.exists():
        return dict(job=job.name, status="MISSING_FRAMES_JSON", uses_local_humans=uses_local_humans)

    frames_data = _load_json(frames_path)
    rows = frames_data.get("rows", []) if isinstance(frames_data, dict) else []
    hum = _load_json(hum_path)
    orig_by_f = _orig_heads_by_frame(hum)

    total_frames = len(rows)
    frames_with_orig = 0
    zero_vis_frames = 0          # orig >= 1, rend == 0
    severe_missing_frames = 0    # orig >= 2, rend <= orig - 2
    any_missing_frames = 0       # orig >= 1, rend < orig
    bad_pos_frames = 0           # matched mean head dist > 0.14
    dist_samples: list[float] = []
    worst_frames: list[dict[str, Any]] = []

    for r in rows:
        if not isinstance(r, dict) or "frame" not in r:
            continue
        fi = int(r["frame"])
        orig = orig_by_f.get(fi, [])
        if not orig:
            continue
        frames_with_orig += 1

        actors = r.get("actors", r.get("projected", {}))
        rend: list[tuple[float, float, str]] = []
        if isinstance(actors, dict):
            for aname, kps in actors.items():
                if not isinstance(kps, dict):
                    continue
                hp = kps.get("head")
                if isinstance(hp, (list, tuple)) and len(hp) >= 2:
                    rx, ry = float(hp[0]), float(hp[1])
                    if -0.02 <= rx <= 1.02 and -0.02 <= ry <= 1.02:
                        rend.append((rx, ry, aname))

        n_o, n_r = len(orig), len(rend)
        if n_r == 0:
            zero_vis_frames += 1
        if n_r < n_o:
            any_missing_frames += 1
        if n_o >= 2 and n_r <= n_o - 2:
            severe_missing_frames += 1

        _, mean_d, max_d = _match_error(orig, rend)
        if n_r > 0:
            dist_samples.append(mean_d)
        if mean_d > 0.14 and n_r > 0:
            bad_pos_frames += 1

        # Score badness for worst frame capture
        miss_pen = max(0, n_o - n_r) * 0.35
        score = miss_pen + (mean_d if n_r > 0 else 0.8)
        if score >= 0.45:
            worst_frames.append(dict(
                frame=fi, n_orig=n_o, n_rend=n_r,
                mean_err=round(mean_d, 3), max_err=round(max_d, 3),
                score=round(score, 3),
            ))

    worst_frames.sort(key=lambda x: (-x["score"], x["frame"]))
    # Keep well-spaced representative worst frames (at least 25 frames apart)
    picked: list[dict[str, Any]] = []
    for wf in worst_frames:
        if all(abs(wf["frame"] - p["frame"]) >= 25 for p in picked):
            picked.append(wf)
        if len(picked) >= 5:
            break

    denom = max(1, frames_with_orig)
    zero_vis_ratio = zero_vis_frames / denom
    sev_miss_ratio = severe_missing_frames / denom
    any_miss_ratio = any_missing_frames / denom
    bad_pos_ratio = bad_pos_frames / denom
    overall_mean_err = (sum(dist_samples) / len(dist_samples)) if dist_samples else 0.0

    # Classification
    reasons: list[str] = []
    severity = "OK"
    if frames_with_orig == 0:
        severity = "NO_ACTORS"
    else:
        if zero_vis_ratio >= 0.10:
            severity = "CRITICAL"
            reasons.append(f"人物全丢帧={zero_vis_frames}/{frames_with_orig}({zero_vis_ratio*100:.0f}%)")
        if sev_miss_ratio >= 0.15:
            severity = "CRITICAL"
            reasons.append(f"严重缺人(少>=2人)={severe_missing_frames}/{frames_with_orig}({sev_miss_ratio*100:.0f}%)")
        if bad_pos_ratio >= 0.35 or overall_mean_err >= 0.18:
            severity = "CRITICAL"
            reasons.append(f"头心严重偏移={overall_mean_err*100:.1f}%(坏帧{bad_pos_ratio*100:.0f}%)")
        if severity != "CRITICAL":
            if sev_miss_ratio >= 0.05 or zero_vis_ratio >= 0.03:
                severity = "WARN"
                reasons.append(f"局部缺人(少>=2:{severe_missing_frames},全丢:{zero_vis_frames})")
            if bad_pos_ratio >= 0.20 or overall_mean_err >= 0.13:
                severity = "WARN"
                reasons.append(f"局部偏移={overall_mean_err*100:.1f}%(坏帧{bad_pos_ratio*100:.0f}%)")
            if not uses_local_humans and any_miss_ratio >= 0.25:
                severity = "WARN"
                reasons.append(f"未绑定_local_humans且缺人{any_miss_ratio*100:.0f}%")

    return dict(
        job=job.name,
        status=severity,
        uses_local_humans=uses_local_humans,
        total_frames=total_frames,
        frames_with_orig=frames_with_orig,
        zero_vis_frames=zero_vis_frames,
        severe_missing_frames=severe_missing_frames,
        any_missing_frames=any_missing_frames,
        bad_pos_frames=bad_pos_frames,
        zero_vis_ratio=round(zero_vis_ratio, 3),
        sev_miss_ratio=round(sev_miss_ratio, 3),
        any_miss_ratio=round(any_miss_ratio, 3),
        bad_pos_ratio=round(bad_pos_ratio, 3),
        mean_err=round(overall_mean_err, 3),
        reasons=reasons,
        worst_frames=picked,
    )


def gate_job(job: Path) -> tuple[bool, dict[str, Any]]:
    """Hard pre-3QA gate: returns (passed, report)."""
    rep = evaluate_job(job)
    passed = rep["status"] != "CRITICAL"
    return passed, rep


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: _align_gate.py <job_dir>")
        sys.exit(2)
    ok, rep = gate_job(Path(sys.argv[1]))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)
