"""Automated alignment gate & read-only scanner comparing Blender audit/frames.json
against _local_humans.json for every frame (0..num_frames-1).

NEVER modifies any job, .blend, video, or delivery ZIP.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

CANON_W = 432.0
CANON_H = 243.0


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_overrides(job: Path) -> dict[str, str]:
    """Load auditable override whitelist from <job>/align_overrides.json or vqa_verdict.json.

    Each entry must provide a concrete non-empty reason (>= 12 chars) citing frame/shot/track
    evidence (e.g. f0447, 镜02, Shot 1, s0_q11); blank or generic excuses are ignored.
    Supported keys: camera, facing, roll, zero_vis, severe_missing, missing, pos, size, arm_sign.
    """
    raw: dict[str, Any] = {}
    ov_path = job / "align_overrides.json"
    if ov_path.is_file():
        try:
            data = _load_json(ov_path)
            if isinstance(data, dict):
                raw.update(data.get("overrides", data) if isinstance(data.get("overrides"), dict) else data)
        except Exception:
            pass
    verdict_path = job / "vqa_verdict.json"
    if verdict_path.is_file():
        try:
            vdata = _load_json(verdict_path)
            vov = vdata.get("align_overrides") if isinstance(vdata, dict) else None
            if isinstance(vov, dict):
                for k, v in vov.items():
                    raw.setdefault(k, v)
        except Exception:
            pass
    _EVIDENCE_RE = re.compile(r"(f\d{2,}|镜\s*\d+|shot\s*\d+|s\d+_[aq]\d+|第\s*\d+|frames?\s*\d+)", re.IGNORECASE)
    cleaned: dict[str, str] = {}
    for k, v in raw.items():
        reason = ""
        if isinstance(v, str):
            reason = v.strip()
        elif isinstance(v, dict):
            reason = str(v.get("reason") or v.get("override_reason") or "").strip()
        if len(reason) >= 12 and _EVIDENCE_RE.search(reason):
            cleaned[str(k).strip().lower()] = reason
    return cleaned


def _build_loads_local_humans(build_path: Path) -> bool:
    """Return True only if build.py actually loads _local_humans.json in code (ignores comments/docstrings)."""
    if not build_path.exists():
        return False
    try:
        import ast
        src = build_path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except Exception:
        return False
    doc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None) or []
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                doc_nodes.add(id(body[0].value))
    mentions_file = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_nodes:
                continue
            if "_local_humans.json" in node.value:
                mentions_file = True
                break
    if not mentions_file:
        return False
    has_load = bool(re.search(r"(read_text|json\.loads?|open\s*\(|_load_json|load_json)", src))
    return has_load


def _is_noisy_bg_actor(actor: dict[str, Any]) -> bool:
    """Return True for tiny_actor / low_conf background tracks excluded from hard missing-actor gating."""
    flags = {str(f) for f in (actor.get("quality_flags") or [])}
    tier = str(actor.get("tier", "")).lower()
    if "tiny_actor" in flags:
        return True
    if "low_conf" in flags and tier == "background":
        return True
    return False


def _dedup_frame_heads(heads: list[tuple[float, float, float, str]]) -> list[tuple[float, float, float, str]]:
    """Collapse overlapping duplicate detections (e.g. fused YOLO + Qwen4 double-tracks) in one frame.

    Read-only safeguard so extractor ghost duplicates do not inflate n_orig / severe_missing.
    """
    if len(heads) <= 1:
        return heads
    # Keep larger / earlier-ordered tracks when two detections occupy the same head-torso column
    ordered = sorted(heads, key=lambda h: (-h[2], h[3]))
    kept: list[tuple[float, float, float, str]] = []
    for ox, oy, osz, oid in ordered:
        is_dup = False
        for kx, ky, ksz, _kid in kept:
            dx = abs(ox - kx)
            dy = abs(oy - ky)
            max_sz = max(0.025, osz, ksz)
            size_ratio = max(osz, ksz) / max(0.01, min(osz, ksz))
            if size_ratio <= 2.6 and (
                math.hypot(dx, dy) < max(0.045, max_sz * 0.90)
                or (dx < max(0.035, max_sz * 0.70) and dy < min(0.16, max_sz * 2.4))
            ):
                is_dup = True
                break
        if not is_dup:
            kept.append((ox, oy, osz, oid))
    return kept


def _load_track_exclusions(job: Path) -> list[dict[str, Any]]:
    """Load per-track/per-frame false-positive exclusions from align_overrides.json or vqa_verdict.json.

    Each entry must be a dict with:
      - track_id (or track): exact actor track ID from _local_humans.json (e.g. "s1_a0", "s0_a3")
      - reason: concrete explanation (>= 8 chars)
      - frames (optional): [lo, hi] inclusive frame range; omitted = entire track
    Unlike job-wide align_overrides, this drops ONLY the verified bad track/span so the rest
    of the job remains strictly scored by align_gate.
    """
    raw: list[Any] = []
    for path, key in ((job / "align_overrides.json", "track_exclusions"), (job / "vqa_verdict.json", "track_exclusions")):
        if not path.is_file():
            continue
        try:
            data = _load_json(path)
        except Exception:
            continue
        if isinstance(data, dict):
            entries = data.get(key)
            if isinstance(entries, list):
                raw.extend(entries)
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None, int | None]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("track_id") or item.get("track") or "").strip()
        reason = str(item.get("reason") or "").strip()
        if not tid or len(reason) < 8:
            continue
        f_lo: int | None = None
        f_hi: int | None = None
        fr = item.get("frames")
        if isinstance(fr, (list, tuple)) and len(fr) >= 2:
            try:
                f_lo, f_hi = int(fr[0]), int(fr[1])
            except Exception:
                f_lo, f_hi = None, None
        sig = (tid, f_lo, f_hi)
        if sig in seen:
            continue
        seen.add(sig)
        cleaned.append({
            "track_id": tid,
            "frames": [f_lo, f_hi] if (f_lo is not None and f_hi is not None) else None,
            "type": str(item.get("type") or "fp_exclusion").strip(),
            "reason": reason,
        })
    return cleaned


def _is_track_excluded(aid: str, fi: int, exclusions: list[dict[str, Any]]) -> bool:
    for ex in exclusions:
        if ex["track_id"] != aid:
            continue
        fr = ex.get("frames")
        if fr is None or (fr[0] <= fi <= fr[1]):
            return True
    return False


def _is_suspect_close_up_sz(actor: dict[str, Any]) -> bool:
    """Return True if an actor's extractor head_size wildly contradicts its own avg_bbox width
    (e.g. close-up profile bbox >= 140px wide while sz <= 35 or bbox_w/sz >= 4.0)."""
    bb = actor.get("avg_bbox")
    sz = float(actor.get("avg_size") or 0.0)
    if not isinstance(bb, (list, tuple)) or len(bb) < 4 or sz <= 0.0:
        return False
    bw = abs(float(bb[2]) - float(bb[0]))
    if bw >= 140.0 and (sz <= 35.0 or (bw / sz) >= 4.0):
        return True
    return False


def _orig_heads_by_frame(
    hum: dict[str, Any],
    canon_h: float = CANON_H,
    ignore_noisy_bg: bool = True,
    exclusions: list[dict[str, Any]] | None = None,
) -> dict[int, list[tuple[float, float, float, str]]]:
    """Return {frame_idx: [(nx, ny, nsize, actor_id), ...]} in normalized [0..1] coords."""
    excl = exclusions or []
    by_f: dict[int, list[tuple[float, float, float, str]]] = {}
    for shot in hum.get("shots", []):
        for a in shot.get("actors", []):
            if ignore_noisy_bg and _is_noisy_bg_actor(a):
                continue
            aid = str(a.get("id", "?"))
            rows = a.get("rows", {})
            for fk, rv in rows.items():
                try:
                    fi = int(fk)
                except ValueError:
                    continue
                if excl and _is_track_excluded(aid, fi, excl):
                    continue
                if not isinstance(rv, (list, tuple)) or len(rv) < 3:
                    continue
                px, py, sz = float(rv[0]), float(rv[1]), float(rv[2])
                nx, ny = px / CANON_W, py / canon_h
                nsz = sz / CANON_W
                if -0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05:
                    by_f.setdefault(fi, []).append((nx, ny, nsz, aid))
    for fi in list(by_f.keys()):
        by_f[fi] = _dedup_frame_heads(by_f[fi])
    return by_f


def _match_error(orig: list[tuple[float, float, float, str]],
                 rend: list[tuple[float, float, float, str]],
                 canon_h: float = CANON_H,
                 suspect_sz_ids: set[str] | None = None) -> tuple[int, float, float, list[float]]:
    """Greedy nearest-neighbor match in [0..1] frame space.
    Returns (matched_count, mean_dist, max_dist, size_log_errs).
    `rend` elements are (rx, ry, rend_span, name) where rend_span is normalized head-to-hip span.
    """
    if not orig or not rend:
        return 0, 1.0, 1.0, []
    skip_sz = suspect_sz_ids or set()
    used = set()
    dists = []
    size_log_errs = []
    for ox, oy, osz, oid in orig:
        best_j = -1
        best_d = 9e9
        best_span = 0.0
        for j, (rx, ry, rspan, _rid) in enumerate(rend):
            if j in used:
                continue
            d = math.hypot(ox - rx, oy - ry)
            if d < best_d:
                best_d = d
                best_j = j
                best_span = rspan
        if best_j >= 0:
            used.add(best_j)
            dists.append(best_d)
            # In canonical coords, expected head-to-hip vertical span ~ 1.75 * (sz / CANON_W) * (CANON_W / canon_h)
            # = 1.75 * sz / canon_h. Skip clearly contradictory extractor close-up sz estimates.
            if oid not in skip_sz and osz > 0.02 and best_span > 0.02:
                exp_span = osz * (CANON_W / canon_h) * 1.75
                if exp_span > 0.02:
                    size_log_errs.append(abs(math.log(best_span / exp_span)))
    if not dists:
        return 0, 1.0, 1.0, []
    return len(dists), sum(dists) / len(dists), max(dists), size_log_errs


_TRACK_ID_RE = re.compile(r"\b(s\d+_[aq]\d+)\b")


def _extract_track_id(aname: str) -> str | None:
    m = _TRACK_ID_RE.search(str(aname or ""))
    return m.group(1) if m else None


def _check_lr_order_swaps(
    frame_records: list[tuple[int, list[tuple[float, float, float, str]], list[tuple[float, float, float, str]]]],
    shot_for_frame,
) -> dict[str, Any]:
    """Detect sustained left-to-right X-order swaps between explicitly ID-linked actors.

    When build.py names rigs with the source track ID (e.g. 's0_boy_blue · s0_a1'),
    compare pairwise horizontal ordering (orig_x vs rend_x) on every co-visible frame.
    """
    pair_frames: dict[tuple[int, str, str], list[int]] = {}
    checked_frames = 0
    for fi, orig, rend in frame_records:
        if len(orig) < 2 or len(rend) < 2:
            continue
        omap = {oid: (ox, oy, osz) for ox, oy, osz, oid in orig}
        rmap: dict[str, tuple[float, float, float]] = {}
        for rx, ry, rspan, aname in rend:
            tid = _extract_track_id(aname)
            if tid and tid in omap and tid not in rmap:
                rmap[tid] = (rx, ry, rspan)
        common = sorted(rmap.keys())
        if len(common) < 2:
            continue
        checked_frames += 1
        si = shot_for_frame(fi)
        for i in range(len(common)):
            for j in range(i + 1, len(common)):
                a, b = common[i], common[j]
                odx = omap[a][0] - omap[b][0]
                rdx = rmap[a][0] - rmap[b][0]
                if abs(odx) >= 0.08 and abs(rdx) >= 0.06 and (odx * rdx < 0.0):
                    pair_frames.setdefault((si, a, b), []).append(fi)
    swaps: list[dict[str, Any]] = []
    for (si, a, b), flist in sorted(pair_frames.items()):
        if len(flist) >= 2:
            swaps.append({
                "shot": si,
                "pair": f"{a}<->{b}",
                "frames": len(flist),
                "range": [min(flist), max(flist)],
            })
    return {
        "checked_frames": checked_frames,
        "swap_pairs": swaps,
        "swap_pair_count": len(swaps),
        "suspect": len(swaps) > 0,
    }


def _check_local_pos_windows(
    per_frame_pos: list[tuple[int, int, float]],
    win_size: int = 24,
) -> dict[str, Any]:
    """Detect localized per-shot sliding-window position blowups diluted by global averages."""
    by_shot: dict[int, list[tuple[int, float]]] = {}
    for si, fi, mean_d in per_frame_pos:
        by_shot.setdefault(si, []).append((fi, mean_d))
    bad_windows: list[dict[str, Any]] = []
    severe = False
    for si in sorted(by_shot):
        pts = sorted(by_shot[si], key=lambda x: x[0])
        if len(pts) < 6:
            continue
        best: dict[str, Any] | None = None
        i = 0
        for j in range(len(pts)):
            while i < j and pts[j][0] - pts[i][0] > win_size:
                i += 1
            win = pts[i : j + 1]
            if len(win) < 6:
                continue
            w_mean = sum(d for _, d in win) / len(win)
            w_bad = sum(1 for _, d in win if d > 0.14) / len(win)
            if w_mean >= 0.22 and w_bad >= 0.60:
                if best is None or w_mean > best["mean_err"]:
                    best = {
                        "shot": si,
                        "range": [win[0][0], win[-1][0]],
                        "samples": len(win),
                        "mean_err": round(w_mean, 3),
                        "bad_ratio": round(w_bad, 3),
                    }
        if best is not None:
            bad_windows.append(best)
            if best["mean_err"] >= 0.28 and best["samples"] >= 10:
                severe = True
    return {
        "window_size": win_size,
        "bad_windows": bad_windows,
        "bad_window_count": len(bad_windows),
        "suspect": severe,
    }


def _detect_bbox_size_inversions(hum: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect shots where _local_humans.json avg_bbox clearly says Actor A is larger/closer
    than Actor B, yet head-width avg_size (which drives core.animated depth!) is inverted
    (smaller for A than B) — the exact root cause seen on 796 f80-f90.
    """
    inversions: list[dict[str, Any]] = []
    for shot in hum.get("shots", []):
        actors = shot.get("actors", [])
        if len(actors) < 2:
            continue
        parsed = []
        for a in actors:
            bb = a.get("avg_bbox")
            asz = float(a.get("avg_size") or 0.0)
            act = a.get("active") or [0, 0]
            dur = max(0, int(act[1]) - int(act[0]) + 1)
            if not isinstance(bb, (list, tuple)) or len(bb) < 4 or asz <= 1.0 or dur < 15:
                continue
            bw = max(1.0, float(bb[2]) - float(bb[0]))
            bh = max(1.0, float(bb[3]) - float(bb[1]))
            # Skip tiny background noise tracks (<50px tall)
            if bh < 50.0:
                continue
            parsed.append((str(a.get("id", "?")), str(a.get("color", "")), asz, bw, bh, int(act[0]), int(act[1])))
        for i in range(len(parsed)):
            for j in range(i + 1, len(parsed)):
                id_a, col_a, sz_a, bw_a, bh_a, lo_a, hi_a = parsed[i]
                id_b, col_b, sz_b, bw_b, bh_b, lo_b, hi_b = parsed[j]
                # Require temporal overlap >= 15 frames
                ov = min(hi_a, hi_b) - max(lo_a, lo_b) + 1
                if ov < 15:
                    continue
                # Compare bbox height & width: if A is substantially bigger in bbox area/height/width
                # yet sz_a < sz_b * 0.92, depth order is inverted!
                area_ratio = (bw_a * bh_a) / (bw_b * bh_b)
                h_ratio = bh_a / bh_b
                sz_ratio = sz_a / sz_b
                if (area_ratio >= 1.75 and h_ratio >= 1.20 and sz_ratio <= 0.92) or (
                    area_ratio <= 1.0 / 1.75 and h_ratio <= 1.0 / 1.20 and sz_ratio >= 1.0 / 0.92
                ):
                    big_id, big_col, big_sz, big_bw, big_bh = (id_a, col_a, sz_a, bw_a, bh_a) if area_ratio > 1 else (id_b, col_b, sz_b, bw_b, bh_b)
                    sm_id, sm_col, sm_sz, sm_bw, sm_bh = (id_b, col_b, sz_b, bw_b, bh_b) if area_ratio > 1 else (id_a, col_a, sz_a, bw_a, bh_a)
                    inversions.append(dict(
                        shot=int(shot.get("index", -1)),
                        overlap_frames=ov,
                        larger_actor=f"{big_id}({big_col})",
                        larger_bbox=[round(big_bw, 1), round(big_bh, 1)],
                        larger_sz=round(big_sz, 1),
                        smaller_actor=f"{sm_id}({sm_col})",
                        smaller_bbox=[round(sm_bw, 1), round(sm_bh, 1)],
                        smaller_sz=round(sm_sz, 1),
                        area_ratio=round(max(area_ratio, 1.0 / area_ratio), 2),
                    ))
    return inversions


def _check_temporal_jitter(rows: list[dict[str, Any]], shot_starts: set[int]) -> dict[str, Any]:
    """Detect edge-entry/exit depth/vertical pop and high-frequency lateral/torso sway from frames.json.

    Catches temporal jitter that static 0.2s-0.4s contact sheets miss:
    1) Edge-crop entry/exit pop: actor near left/right border (<14% or >86% X) exhibits
       >=1.35x vertical scale jump (depth pop) or >=10% frame-height vertical head jump
       compared against its stable interior frames.
    2) High-frequency sway/oscillation: sustained 2nd-difference spikes in head XY,
       log(head-to-hip span), or shoulder-width (torso yaw rocking).
    """
    # Collect per-actor time series: {actor_name: [(frame, hx, hy, span, sh_w), ...]}
    series: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for r in rows:
        if not isinstance(r, dict) or "frame" not in r:
            continue
        fi = int(r["frame"])
        acts = r.get("actors", r.get("projected", {}))
        if not isinstance(acts, dict):
            continue
        for aname, ad in acts.items():
            if not isinstance(ad, dict):
                continue
            hp = ad.get("head")
            hip = ad.get("hip")
            if not (isinstance(hp, (list, tuple)) and len(hp) >= 2 and isinstance(hip, (list, tuple)) and len(hip) >= 2):
                continue
            hx, hy = float(hp[0]), float(hp[1])
            if not (-0.08 <= hx <= 1.08 and -0.08 <= hy <= 1.08):
                continue
            span = max(0.01, abs(float(hip[1]) - hy))
            sL, sR = ad.get("shoulder.L"), ad.get("shoulder.R")
            sh_w = (float(sL[0]) - float(sR[0])) if (
                isinstance(sL, (list, tuple)) and len(sL) >= 2 and isinstance(sR, (list, tuple)) and len(sR) >= 2
            ) else 0.0
            series.setdefault(str(aname), []).append((fi, hx, hy, span, sh_w))

    edge_pops: list[dict[str, Any]] = []
    sway_actors: list[dict[str, Any]] = []
    checked_actors = 0

    for aname, pts in series.items():
        pts.sort(key=lambda t: t[0])
        if len(pts) < 12:
            continue
        checked_actors += 1

        # 1) Edge-entry / edge-exit scale & vertical pop
        in_pts = [p for p in pts if 0.15 <= p[1] <= 0.85]
        if len(in_pts) >= 6:
            # Entry check (leading edge frames before first interior frame)
            first_in_f = in_pts[0][0]
            lead_edge = [p for p in pts if p[0] < first_in_f and (p[1] < 0.14 or p[1] > 0.86)]
            if len(lead_edge) >= 3:
                ref_slice = in_pts[:min(8, len(in_pts))]
                ref_span = sorted(p[3] for p in ref_slice)[len(ref_slice) // 2]
                ref_hy = sorted(p[2] for p in ref_slice)[len(ref_slice) // 2]
                worst_log = max(abs(math.log(max(0.01, p[3]) / max(0.01, ref_span))) for p in lead_edge)
                worst_dy = max(abs(p[2] - ref_hy) for p in lead_edge)
                max_step_dy = max(
                    (abs(lead_edge[k][2] - lead_edge[k - 1][2]) for k in range(1, len(lead_edge))
                     if lead_edge[k][0] - lead_edge[k - 1][0] == 1),
                    default=0.0,
                )
                # Require genuine scale/depth pop (>=1.35x) OR combined scale+vertical pop / sharp vertical snap
                # (avoids false positives on smooth diagonal pans where hy drifts cleanly with scale_ratio ~1.07)
                if worst_log >= 0.30 or (worst_dy >= 0.12 and (worst_log >= 0.22 or max_step_dy >= 0.035)):
                    edge_pops.append({
                        "actor": aname,
                        "type": "edge_entry_pop",
                        "frames": [lead_edge[0][0], lead_edge[-1][0]],
                        "scale_ratio": round(math.exp(worst_log), 2),
                        "dy_norm": round(worst_dy, 3),
                    })

            # Exit check (trailing edge frames after last interior frame)
            last_in_f = in_pts[-1][0]
            trail_edge = [p for p in pts if p[0] > last_in_f and (p[1] < 0.14 or p[1] > 0.86)]
            if len(trail_edge) >= 3:
                ref_slice = in_pts[max(0, len(in_pts) - 8):]
                ref_span = sorted(p[3] for p in ref_slice)[len(ref_slice) // 2]
                ref_hy = sorted(p[2] for p in ref_slice)[len(ref_slice) // 2]
                worst_log = max(abs(math.log(max(0.01, p[3]) / max(0.01, ref_span))) for p in trail_edge)
                worst_dy = max(abs(p[2] - ref_hy) for p in trail_edge)
                max_step_dy = max(
                    (abs(trail_edge[k][2] - trail_edge[k - 1][2]) for k in range(1, len(trail_edge))
                     if trail_edge[k][0] - trail_edge[k - 1][0] == 1),
                    default=0.0,
                )
                if worst_log >= 0.30 or (worst_dy >= 0.12 and (worst_log >= 0.22 or max_step_dy >= 0.035)):
                    edge_pops.append({
                        "actor": aname,
                        "type": "edge_exit_pop",
                        "frames": [trail_edge[0][0], trail_edge[-1][0]],
                        "scale_ratio": round(math.exp(worst_log), 2),
                        "dy_norm": round(worst_dy, 3),
                    })

        # 2) High-frequency sway / oscillation (2nd-difference spikes on contiguous interior frames)
        spike_frames: list[int] = []
        max_d2x = 0.0
        max_d2sh = 0.0
        for k in range(1, len(pts) - 1):
            f0, x0, y0, s0, w0 = pts[k - 1]
            f1, x1, y1, s1, w1 = pts[k]
            f2, x2, y2, s2, w2 = pts[k + 1]
            if (f1 - f0) != 1 or (f2 - f1) != 1:
                continue
            if f1 in shot_starts or f2 in shot_starts:
                continue
            d2x = abs(x2 - 2.0 * x1 + x0)
            d2y = abs(y2 - 2.0 * y1 + y0)
            d2s = abs(math.log(s2) - 2.0 * math.log(s1) + math.log(s0))
            d2sh = abs(w2 - 2.0 * w1 + w0)
            if d2x > max_d2x:
                max_d2x = d2x
            if d2sh > max_d2sh:
                max_d2sh = d2sh
            if d2x > 0.025 or d2y > 0.025 or d2s > 0.08 or d2sh > 0.032:
                spike_frames.append(f1)
        if len(spike_frames) >= 6:
            sway_actors.append({
                "actor": aname,
                "spike_frames": len(spike_frames),
                "sample_frames": spike_frames[:6],
                "max_d2x": round(max_d2x, 4),
                "max_d2sh": round(max_d2sh, 4),
            })

    edge_pops.sort(key=lambda e: (-e["scale_ratio"], -e["dy_norm"]))
    sway_actors.sort(key=lambda s: -s["spike_frames"])
    severe_pops = [e for e in edge_pops if e["scale_ratio"] >= 1.50 or (e["scale_ratio"] >= 1.35 and e["dy_norm"] >= 0.14)]
    severe_sway = [s for s in sway_actors if s["spike_frames"] >= 15]
    return {
        "checked_actors": checked_actors,
        "edge_pop_count": len(edge_pops),
        "sway_actor_count": len(sway_actors),
        "edge_pops": edge_pops[:8],
        "sway_actors": sway_actors[:8],
        "suspect": bool(len(severe_pops) >= 2 or len(severe_sway) >= 1),
    }


def _check_build_antipatterns(job: Path) -> dict[str, Any]:
    """Lightweight static scan of build.py for known high-impact modeling anti-patterns.

    Flags:
    - const_bg_yaw: multiple background specs stamped with constant yaw_const / constant _apply_curves facing
    - bg_idle_ungrounded: background actors using idle arm template (e.g. _arm_pose_bg_idle) without floor_z/ray_to_floor grounding
    - static_raised_local_limbs: local_limbs(...) calls with static tuple forearm z > 0.0 (verify arms are truly raised above table)
    - clamped_size_bounds: manual tight size_bounds=(...) clamping that can distort depth & logErr
    """
    build_py = job / "build.py"
    if not build_py.exists():
        return {"checked": False, "warnings": [], "suspect": False}
    try:
        text = build_py.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return {"checked": False, "warnings": [], "suspect": False}

    warnings: list[dict[str, Any]] = []

    # 1. Constant yaw overwrite for background actors
    const_yaw_hits = re.findall(r"body_pts\s*=\s*\[\s*\([^,]+,\s*yaw_const\s*\)\s*,\s*\([^,]+,\s*yaw_const\s*\)\s*\]", text)
    bg_spec_yaws = re.findall(r'\(\s*["\']bg_[^"\']+["\']\s*,\s*["\'][^"\']+["\']\s*,\s*\d+\s*,\s*\d+\s*,\s*\([^)]+\)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)', text)
    front_yaws = [float(y) for y in bg_spec_yaws if abs(float(y)) <= 45.0]
    if const_yaw_hits or len(front_yaws) >= 3:
        warnings.append({
            "kind": "const_bg_yaw",
            "count": max(len(const_yaw_hits), len(front_yaws)),
            "msg": f"build.py 对 {max(len(const_yaw_hits), len(front_yaws))} 个背景角色写入常量朝向(易致全员正对镜头白面罩)",
        })

    # 2. Background idle arm template without shared floor grounding
    uses_bg_idle = bool(re.search(r"_arm_pose_bg_idle", text))
    has_ground_clamp = bool(re.search(r"ray_to_floor\s*\(|floor_z\s*\+\s*0\.93", text))
    if uses_bg_idle and not has_ground_clamp:
        warnings.append({
            "kind": "bg_idle_ungrounded",
            "count": 1,
            "msg": "build.py 背景角色使用 _arm_pose_bg_idle 站桩模板且未见 floor_z/ray_to_floor 统一接地(易悬空贴墙)",
        })

    # 3. Static local_limbs calls with raised forearm z > 0.0 (match balanced parens across multi-line calls)
    raised_hits = 0
    for m in re.finditer(r"local_limbs\s*\(", text):
        start = m.end() - 1
        depth = 0
        end = start
        while end < len(text) and end - start < 400:
            ch = text[end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        block = text[start : end + 1]
        if re.search(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*0?\.[0-9]*[1-9]\d*\s*\)", block):
            raised_hits += 1
    if raised_hits > 0:
        warnings.append({
            "kind": "static_raised_local_limbs",
            "count": raised_hits,
            "msg": f"build.py 存在 {raised_hits} 处静态 local_limbs 抬臂向量(forearm z>0)，请核对原片手臂是否在桌面/画框上方",
        })

    # 4. Multiple manual size_bounds clamps on tracks
    sb_hits = re.findall(r"size_bounds\s*=\s*\(\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)", text)
    if len(sb_hits) >= 3:
        warnings.append({
            "kind": "clamped_size_bounds",
            "count": len(sb_hits),
            "msg": f"build.py 存在 {len(sb_hits)} 处手动 size_bounds 夹紧(可能拉偏估距深度与 logErr)",
        })

    # 5. Reversed L/R arm X-axis sign in standing_limbs(...) (causes arms folding inward across belly/groin)
    inv_arm_hits = 0
    for m in re.finditer(r"standing_limbs\s*\(", text):
        start = m.end() - 1
        depth = 0
        end = start
        while end < len(text) and end - start < 400:
            ch = text[end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        block = text[start : end + 1]
        mr = re.search(r"\bar\s*=\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,", block)
        ml = re.search(r"\bal\s*=\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,", block)
        if mr and ml and float(mr.group(1)) >= 0.08 and float(ml.group(1)) <= -0.08:
            inv_arm_hits += 1
    if inv_arm_hits > 0:
        warnings.append({
            "kind": "inverted_arm_x_sign",
            "count": inv_arm_hits,
            "critical": True,
            "msg": f"build.py 存在 {inv_arm_hits} 处 standing_limbs 左右手臂 X 轴符号写反(ar.x>=+0.08 且 al.x<=-0.08，导致双臂斜插腹前)",
        })

    return {
        "checked": True,
        "warnings": warnings,
        "suspect": bool(warnings),
    }


def evaluate_job(job: Path) -> dict[str, Any]:
    """Evaluate one job strictly read-only."""
    aud_path = job / "audit.json"
    hum_path = job / "_local_humans.json"
    build_path = job / "build.py"

    uses_local_humans = _build_loads_local_humans(build_path)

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
    canon_h = CANON_H
    _src_p = job / "source.json"
    if _src_p.exists():
        try:
            _sd = _load_json(_src_p)
            _sw, _sh = float(_sd.get("width") or 0), float(_sd.get("height") or 0)
            if _sw > 0 and _sh > 0:
                canon_h = CANON_W * _sh / _sw
        except Exception:
            pass
    ignored_noisy_bg_actors = sum(
        1 for shot in hum.get("shots", []) for a in shot.get("actors", []) if _is_noisy_bg_actor(a)
    )
    multi_person_shots = [
        int(shot.get("index", -1))
        for shot in hum.get("shots", [])
        if sum(1 for a in shot.get("actors", []) if not _is_noisy_bg_actor(a)) >= 3
    ]
    track_exclusions = _load_track_exclusions(job)
    suspect_sz_ids: set[str] = {
        str(a.get("id", "?"))
        for shot in hum.get("shots", [])
        for a in shot.get("actors", [])
        if _is_suspect_close_up_sz(a)
    }
    orig_by_f = _orig_heads_by_frame(hum, canon_h=canon_h, ignore_noisy_bg=True, exclusions=track_exclusions)

    total_frames = len(rows)
    frames_with_orig = 0
    zero_vis_frames = 0          # orig >= 1, rend == 0
    severe_missing_frames = 0    # orig >= 2, rend <= orig - 2
    any_missing_frames = 0       # orig >= 1, rend < orig
    bad_pos_frames = 0           # matched mean head dist > 0.14
    dist_samples: list[float] = []
    size_err_samples: list[float] = []
    bad_size_frames = 0          # frame has |log(rend_span / exp_span)| > 0.45 (~1.57x off)
    worst_frames: list[dict[str, Any]] = []
    lr_frame_records: list[tuple[int, list[tuple[float, float, float, str]], list[tuple[float, float, float, str]]]] = []
    per_frame_pos: list[tuple[int, int, float]] = []

    shot_starts_sorted: list[int] = [0]
    _src_p = job / "source.json"
    if _src_p.exists():
        try:
            _ss = sorted({int(x) for x in _load_json(_src_p).get("starts", [])})
            if _ss:
                shot_starts_sorted = _ss
        except Exception:
            pass

    def _shot_for_frame(fidx: int) -> int:
        s_idx = 0
        for idx, st in enumerate(shot_starts_sorted):
            if fidx >= st:
                s_idx = idx
            else:
                break
        return s_idx

    # Track front/back facing agreement: on the approved mannequin, facing camera (-Y)
    # puts shoulder.L on viewer RIGHT (sL.x > sR.x).
    orig_yaw_by_f: dict[int, list[tuple[float, float, float]]] = {}
    for shot in hum.get("shots", []):
        for a in shot.get("actors", []):
            aid_y = str(a.get("id", "?"))
            for fk, rv in a.get("rows", {}).items():
                try:
                    fi_y = int(fk)
                except ValueError:
                    continue
                if track_exclusions and _is_track_excluded(aid_y, fi_y, track_exclusions):
                    continue
                if isinstance(rv, (list, tuple)) and len(rv) >= 4:
                    px, py, byaw = float(rv[0]) / CANON_W, float(rv[1]) / canon_h, float(rv[3])
                    byaw = ((byaw + 180.0) % 360.0) - 180.0
                    orig_yaw_by_f.setdefault(fi_y, []).append((px, py, byaw))
    facing_checked = 0
    facing_flipped = 0

    for r in rows:
        if not isinstance(r, dict) or "frame" not in r:
            continue
        fi = int(r["frame"])
        orig = orig_by_f.get(fi, [])
        if not orig:
            continue
        frames_with_orig += 1

        actors = r.get("actors", r.get("projected", {}))
        rend: list[tuple[float, float, float, str]] = []
        if isinstance(actors, dict):
            rend_shoulders: list[tuple[float, float, float]] = []
            for aname, kps in actors.items():
                if not isinstance(kps, dict):
                    continue
                hp = kps.get("head")
                if isinstance(hp, (list, tuple)) and len(hp) >= 2:
                    rx, ry = float(hp[0]), float(hp[1])
                    if -0.02 <= rx <= 1.02 and -0.02 <= ry <= 1.02:
                        hip = kps.get("hip")
                        rspan = 0.0
                        if isinstance(hip, (list, tuple)) and len(hip) >= 2:
                            rspan = abs(float(hip[1]) - ry)
                        rend.append((rx, ry, rspan, aname))
                        sL = kps.get("shoulder.L")
                        sR = kps.get("shoulder.R")
                        if isinstance(sL, (list, tuple)) and len(sL) >= 2 and isinstance(sR, (list, tuple)) and len(sR) >= 2:
                            dx = float(sL[0]) - float(sR[0])
                            if abs(dx) >= 0.02:
                                rend_shoulders.append((rx, ry, dx))
            for ox, oy, obyaw in orig_yaw_by_f.get(fi, []):
                if abs(obyaw) >= 65.0 or not rend_shoulders:
                    continue
                best = min(rend_shoulders, key=lambda t: (t[0] - ox) ** 2 + (t[1] - oy) ** 2)
                if math.hypot(best[0] - ox, best[1] - oy) <= 0.18:
                    facing_checked += 1
                    if best[2] < 0.0:
                        facing_flipped += 1

        n_o, n_r = len(orig), len(rend)
        if n_r == 0:
            zero_vis_frames += 1
        if n_r < n_o:
            any_missing_frames += 1
        if n_o >= 2 and n_r <= n_o - 2:
            severe_missing_frames += 1

        _, mean_d, max_d, s_errs = _match_error(orig, rend, canon_h=canon_h, suspect_sz_ids=suspect_sz_ids)
        lr_frame_records.append((fi, orig, rend))
        if n_r > 0:
            dist_samples.append(mean_d)
            per_frame_pos.append((_shot_for_frame(fi), fi, mean_d))
        if mean_d > 0.14 and n_r > 0:
            bad_pos_frames += 1
        if s_errs:
            mean_se = sum(s_errs) / len(s_errs)
            size_err_samples.append(mean_se)
            if mean_se > 0.45:
                bad_size_frames += 1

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
    bad_size_ratio = bad_size_frames / denom
    overall_mean_err = (sum(dist_samples) / len(dist_samples)) if dist_samples else 0.0
    overall_mean_size_err = (sum(size_err_samples) / len(size_err_samples)) if size_err_samples else 0.0
    size_inversions = _detect_bbox_size_inversions(hum)

    # Camera matrix transpose / inverted pan-tilt check (core.optical applies M.T internally)
    cam_check: dict[str, Any] = {
        "has_transpose": True,
        "max_yaw": 0.0,
        "max_pitch": 0.0,
        "max_span": 0.0,
        "suspect": False,
    }
    cam_path = job / "_local_camera.json"
    if build_path.exists() and cam_path.exists():
        raw_lines = [ln.split("#")[0].strip() for ln in build_path.read_text(encoding="utf-8", errors="replace").splitlines()]
        code_body = "\n".join(ln for ln in raw_lines if ln)
        has_t = bool(re.search(r"\.T\b|transpose\(|zip\(\*|\[c\]\[r\]", code_body))
        cam_j = _load_json(cam_path)
        max_yaw = max((abs(float(sh.get("yaw_span_deg", 0) or 0)) for sh in cam_j.get("shots", [])), default=0.0)
        max_pitch = max((abs(float(sh.get("pitch_span_deg", 0) or 0)) for sh in cam_j.get("shots", [])), default=0.0)
        max_span = max(max_yaw, max_pitch)
        cam_check = {
            "has_transpose": has_t,
            "max_yaw": round(max_yaw, 1),
            "max_pitch": round(max_pitch, 1),
            "max_span": round(max_span, 1),
            "suspect": (not has_t and max_span >= 5.0),
        }

    # Camera roll-drift check: detect sustained horizon tilt (>10°) in _local_camera.json
    roll_check: dict[str, Any] = {
        "max_roll_deg": 0.0,
        "bad_roll_frames": 0,
        "bad_roll_ratio": 0.0,
        "suspect": False,
    }
    if cam_path.exists():
        try:
            import numpy as _np
            _RCB = _np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
            _SGN = _np.diag([1.0, -1.0, -1.0])
            cam_j_r = _load_json(cam_path)
            mats_r = cam_j_r.get("matrices", [])
            bad_r = 0
            max_r = 0.0
            for mr in mats_r:
                M = _np.array(mr, dtype=float)
                if M.shape != (3, 3):
                    continue
                op = _RCB @ M @ _SGN
                # Roll angle from horizontal right-vector z component in world space
                rz = float(op[2, 0])
                roll_deg = abs(math.degrees(math.asin(max(-1.0, min(1.0, rz)))))
                if roll_deg > max_r:
                    max_r = roll_deg
                if roll_deg > 10.0:
                    bad_r += 1
            ratio_r = (bad_r / max(1, len(mats_r))) if mats_r else 0.0
            roll_check = {
                "max_roll_deg": round(max_r, 1),
                "bad_roll_frames": bad_r,
                "bad_roll_ratio": round(ratio_r, 3),
                "suspect": (bad_r >= 20 and ratio_r >= 0.10),
            }
        except Exception:
            pass

    facing_flip_ratio = (facing_flipped / facing_checked) if facing_checked else 0.0
    facing_check: dict[str, Any] = {
        "checked": facing_checked,
        "flipped": facing_flipped,
        "flip_ratio": round(facing_flip_ratio, 3),
        "suspect": (facing_checked >= 20 and facing_flip_ratio >= 0.35),
    }

    shot_starts_set: set[int] = set(shot_starts_sorted)
    lr_swap_check = _check_lr_order_swaps(lr_frame_records, _shot_for_frame)
    local_pos_windows = _check_local_pos_windows(per_frame_pos)
    temporal_jitter_check = _check_temporal_jitter(rows, shot_starts_set)
    build_antipatterns = _check_build_antipatterns(job)

    # Classification with auditable override whitelist (source video visual > flawed JSON)
    overrides = _load_overrides(job)
    applied_overrides: list[dict[str, str]] = []
    reasons: list[str] = []
    severity = "OK"

    def _apply_critical(check_keys: tuple[str, ...], msg: str) -> None:
        nonlocal severity
        for ck in check_keys:
            if ck in overrides:
                applied_overrides.append({
                    "check": ck,
                    "reason": overrides[ck],
                    "original_msg": msg,
                })
                reasons.append(f"[OVERRIDDEN:{ck}] {msg} (reason: {overrides[ck]})")
                if severity == "OK":
                    severity = "WARN"
                return
        severity = "CRITICAL"
        reasons.append(msg)

    if cam_check["suspect"]:
        _apply_critical(("camera", "camera_transpose"), f"相机矩阵疑似未转置(最大摇移={cam_check['max_span']:.1f}°)")
    for _w in build_antipatterns.get("warnings", []):
        if _w.get("critical"):
            _apply_critical(("arm_sign", "build_lint"), f"[BUILD_LINT:{_w['kind']}] {_w['msg']}")
    if facing_check["suspect"]:
        _apply_critical(("facing", "body_yaw"), f"人物正背朝向疑似反转180°={facing_flipped}/{facing_checked}({facing_flip_ratio*100:.0f}%)")
    if lr_swap_check["suspect"]:
        top_sw = ", ".join(f"镜{s['shot']}:{s['pair']}({s['range'][0]}..{s['range'][1]},{s['frames']}f)" for s in lr_swap_check["swap_pairs"][:3])
        _apply_critical(("lr_order", "pos"), f"人物左右顺序反转={lr_swap_check['swap_pair_count']}组({top_sw})")
    if local_pos_windows["suspect"]:
        top_w = ", ".join(f"镜{w['shot']}({w['range'][0]}..{w['range'][1]},err={w['mean_err']*100:.1f}%)" for w in local_pos_windows["bad_windows"][:3])
        _apply_critical(("local_pos", "pos"), f"局部滑窗头心严重偏移={local_pos_windows['bad_window_count']}段({top_w})")
    if roll_check["suspect"]:
        _apply_critical(("roll", "camera_roll"), f"相机滚转角异常倾斜=最大{roll_check['max_roll_deg']:.1f}°(坏帧{roll_check['bad_roll_ratio']*100:.0f}%)")
    if temporal_jitter_check["suspect"]:
        _apply_critical(
            ("jitter", "temporal_jitter"),
            f"严重时序抖动(边缘突跳={temporal_jitter_check['edge_pop_count']}处,高频晃动={temporal_jitter_check['sway_actor_count']}人)",
        )
    if frames_with_orig == 0:
        if severity == "OK":
            severity = "NO_ACTORS"
    else:
        if zero_vis_ratio >= 0.10:
            _apply_critical(("zero_vis", "missing"), f"人物全丢帧={zero_vis_frames}/{frames_with_orig}({zero_vis_ratio*100:.0f}%)")
        if sev_miss_ratio >= 0.15:
            _apply_critical(("severe_missing", "missing"), f"严重缺人(少>=2人)={severe_missing_frames}/{frames_with_orig}({sev_miss_ratio*100:.0f}%)")
        if bad_pos_ratio >= 0.35 or overall_mean_err >= 0.18:
            _apply_critical(("pos", "head_pos"), f"头心严重偏移={overall_mean_err*100:.1f}%(坏帧{bad_pos_ratio*100:.0f}%)")
        if bad_size_ratio >= 0.35 or overall_mean_size_err >= 0.55:
            _apply_critical(("size", "scale"), f"头身比例严重失真=logErr {overall_mean_size_err:.2f}(坏帧{bad_size_ratio*100:.0f}%)")
        if severity != "CRITICAL":
            if not cam_check["has_transpose"] and cam_check["max_span"] >= 1.5:
                severity = "WARN"
                reasons.append(f"相机矩阵未转置(小幅摇移={cam_check['max_span']:.1f}°)")
            if sev_miss_ratio >= 0.05 or zero_vis_ratio >= 0.03:
                severity = "WARN"
                reasons.append(f"局部缺人(少>=2:{severe_missing_frames},全丢:{zero_vis_frames})")
            if bad_pos_ratio >= 0.20 or overall_mean_err >= 0.13:
                severity = "WARN"
                reasons.append(f"局部偏移={overall_mean_err*100:.1f}%(坏帧{bad_pos_ratio*100:.0f}%)")
            if local_pos_windows["bad_window_count"] > 0 and not local_pos_windows["suspect"]:
                severity = "WARN"
                top_w = ", ".join(f"镜{w['shot']}({w['range'][0]}..{w['range'][1]},err={w['mean_err']*100:.1f}%)" for w in local_pos_windows["bad_windows"][:3])
                reasons.append(f"局部滑窗偏移={local_pos_windows['bad_window_count']}段({top_w})")
            if bad_size_ratio >= 0.18 or overall_mean_size_err >= 0.35:
                severity = "WARN"
                reasons.append(f"局部大小偏差=logErr {overall_mean_size_err:.2f}(坏帧{bad_size_ratio*100:.0f}%)")
            if size_inversions:
                severity = "WARN"
                reasons.append(f"bbox/头宽大小倒挂={len(size_inversions)}处")
            if temporal_jitter_check["edge_pop_count"] > 0 or temporal_jitter_check["sway_actor_count"] > 0:
                severity = "WARN"
                reasons.append(
                    f"局部时序抖动(边缘突跳={temporal_jitter_check['edge_pop_count']}处,高频晃动={temporal_jitter_check['sway_actor_count']}人)"
                )
            if not uses_local_humans and any_miss_ratio >= 0.25:
                severity = "WARN"
                reasons.append(f"未绑定_local_humans且缺人{any_miss_ratio*100:.0f}%")
            if build_antipatterns["suspect"]:
                severity = "WARN"
                for w in build_antipatterns["warnings"]:
                    reasons.append(f"[BUILD_LINT:{w['kind']}] {w['msg']}")

    return dict(
        job=job.name,
        status=severity,
        uses_local_humans=uses_local_humans,
        ignored_noisy_bg_actors=ignored_noisy_bg_actors,
        multi_person_shots=multi_person_shots,
        multi_person_authority="gemini_visual_primary" if multi_person_shots else "standard",
        applied_overrides=applied_overrides,
        applied_track_exclusions=track_exclusions,
        suspect_sz_actors=sorted(suspect_sz_ids),
        camera_check=cam_check,
        facing_check=facing_check,
        lr_swap_check=lr_swap_check,
        local_pos_windows=local_pos_windows,
        roll_check=roll_check,
        temporal_jitter_check=temporal_jitter_check,
        build_antipatterns=build_antipatterns,
        total_frames=total_frames,
        frames_with_orig=frames_with_orig,
        zero_vis_frames=zero_vis_frames,
        severe_missing_frames=severe_missing_frames,
        any_missing_frames=any_missing_frames,
        bad_pos_frames=bad_pos_frames,
        bad_size_frames=bad_size_frames,
        zero_vis_ratio=round(zero_vis_ratio, 3),
        sev_miss_ratio=round(sev_miss_ratio, 3),
        any_miss_ratio=round(any_miss_ratio, 3),
        bad_pos_ratio=round(bad_pos_ratio, 3),
        bad_size_ratio=round(bad_size_ratio, 3),
        mean_err=round(overall_mean_err, 3),
        mean_size_err=round(overall_mean_size_err, 3),
        size_inversions=size_inversions,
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
        print("Usage: align_gate.py <job_dir>")
        sys.exit(2)
    ok, rep = gate_job(Path(sys.argv[1]))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)
