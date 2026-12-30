#!/usr/bin/env python3
"""Pre-BlindQA hard gate: runs align_gate.py + lightweight BVHTree actor-actor clipping check.

Run AFTER build + preview + visual_qa_pack.py and BEFORE spawning an independent BlindQA reviewer
so mechanical blockers never burn a full multimodal review round.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import align_gate  # noqa: E402

_HIT_RE = re.compile(r"^(mesh|inside|plane)\|(MANNEQUIN \| [^|]+|[^|]+)\|(MANNEQUIN \| [^|]+|[^|]+)$")


def _actor_prefix(nm: str) -> str:
    s = nm.strip()
    if s.startswith("MANNEQUIN |"):
        m = re.search(r"(\.\d{3})$", s)
        return f"MANNEQUIN:{m.group(1) if m else '.000'}"
    return f"OBJ:{s}"


def check_persistent_clipping(job: Path, min_frames: int = 15) -> list[dict]:
    """Return persistent (>= min_frames) cross-actor BVHTree collisions from the latest audit frames.json."""
    aud_root = job / "audit"
    if not aud_root.exists():
        return []
    candidates = sorted(aud_root.glob("*/frames.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return []
    data = json.loads(candidates[-1].read_text(encoding="utf-8-sig"))
    counts: dict[tuple[str, str, str], list[int]] = {}
    for row in (data.get("rows", []) if isinstance(data, dict) else []):
        fi = int(row.get("frame", -1))
        for k in (row.get("hits") or {}):
            mh = _HIT_RE.match(str(k).strip())
            if not mh:
                continue
            code, a_nm, b_nm = mh.group(1), mh.group(2).strip(), mh.group(3).strip()
            if not (a_nm.startswith("MANNEQUIN |") and b_nm.startswith("MANNEQUIN |")):
                continue
            if _actor_prefix(a_nm) == _actor_prefix(b_nm):
                continue
            counts.setdefault((code, a_nm, b_nm), []).append(fi)
    hits = []
    for (code, a_nm, b_nm), fs in sorted(counts.items(), key=lambda kv: -len(kv[1])):
        if len(fs) >= min_frames:
            fs_s = sorted(fs)
            hits.append({
                "pair": f"{code} || {a_nm} <-> {b_nm}",
                "frames": len(fs_s),
                "range": [fs_s[0], fs_s[-1]],
            })
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-BlindQA gate (align_gate + BVHTree actor-actor clipping).")
    ap.add_argument("job", help="Path to Route 1 job directory")
    ap.add_argument("--clip-frames", type=int, default=15, help="Persistent actor-actor collision threshold in frames")
    args = ap.parse_args()

    job = Path(args.job).resolve()
    ok, rep = align_gate.gate_job(job)
    clips = check_persistent_clipping(job, min_frames=args.clip_frames)

    out = {
        "job": job.name,
        "align_ok": ok,
        "align_status": rep.get("status"),
        "align_reasons": rep.get("reasons", []),
        "persistent_actor_clips": clips[:10],
        "clip_count": len(clips),
        "ready_for_blind_qa": bool(ok and not clips),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["ready_for_blind_qa"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
