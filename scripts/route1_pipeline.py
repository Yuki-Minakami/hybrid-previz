#!/usr/bin/env python3
"""Portable hybrid-previz Blender build/preview/final/publish pipeline helper.

Uses the pipeline scripts bundled under scripts/pipeline/.
Zero hardcoded user paths and no BAIMO_PIPELINE_SCRIPTS required.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile


def resolve_blender(explicit: str | None) -> str:
    for cand in (
        explicit,
        os.environ.get("WHITE_BLENDER"),
        os.environ.get("BLENDER"),
        shutil.which("blender"),
        shutil.which("blender-launcher"),
    ):
        if cand and (Path(cand).is_file() or shutil.which(cand)):
            return cand
    raise FileNotFoundError(
        "Blender executable not found. Pass --blender <path>, set WHITE_BLENDER, or add blender to PATH."
    )


PIPELINE_SCRIPTS_DIR = Path(__file__).resolve().parent / "pipeline"


def resolve_pipeline_scripts() -> Path:
    if (PIPELINE_SCRIPTS_DIR / "white.py").is_file() and (PIPELINE_SCRIPTS_DIR / "quality.py").is_file():
        return PIPELINE_SCRIPTS_DIR.resolve()
    raise FileNotFoundError(
        f"Bundled pipeline scripts missing at {PIPELINE_SCRIPTS_DIR} (expected white.py and quality.py)."
    )


def load_pipeline_modules(scripts_dir: Path, blender_exe: str):
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ["WHITE_BLENDER"] = blender_exe
    os.environ.setdefault("WHITE_FFMPEG", shutil.which("ffmpeg") or "ffmpeg")
    os.environ.setdefault("WHITE_FFPROBE", shutil.which("ffprobe") or "ffprobe")
    for p in (scripts_dir, scripts_dir / "work" / "next_batch"):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
    import white as w
    import quality
    import compose_preview
    import package_final
    return w, quality, compose_preview, package_final


@contextmanager
def gpu_lock(w, lock_dir: Path):
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / "_gpu.lock"
    while True:
        with w.slot(lock_path) as acquired:
            if acquired:
                yield
                return
        time.sleep(2)


def extract_shots_from_blend(job: Path, blender_exe: str, w):
    out_json = job / "_shots_extract.json"
    out_json.unlink(missing_ok=True)
    wrap = job / "_extract_shots.py"
    wrap.write_text(
        f"""
import bpy, json
from pathlib import Path
s = bpy.context.scene
marks = sorted((m.frame, m.camera.name) for m in s.timeline_markers if m.camera)
assert marks and marks[0][0] == 1, marks
spans = []
for (f0, name), (f1, _) in zip(marks, marks[1:] + [(s.frame_end + 1, '')]):
    spans.append({{'start': f0 - 1, 'end': f1 - 2, 'name': name}})
Path(r'{out_json}').write_text(json.dumps(spans, ensure_ascii=False, indent=2), encoding='utf-8')
""",
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [blender_exe, "-b", "--factory-startup", "--disable-autoexec",
             str(job / w.PROJECT), "--python-exit-code", "1", "--python", str(wrap)],
            check=True,
        )
    finally:
        wrap.unlink(missing_ok=True)
    shots = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    w.write(job / "shots.json", shots)
    return shots


def cmd_build(job: Path, blender_exe: str, lock_dir: Path, w):
    build_py = job / "build.py"
    assert build_py.is_file(), f"Missing {build_py}"
    log = job / "build_blender.log"
    wrap = job / "_run_build.py"
    wrap.write_text(
        f"""
import sys, traceback, pathlib
log = pathlib.Path(r'{log}')
try:
    sys.argv = ['blender', '--', r'{job}']
    code = pathlib.Path(r'{build_py}').read_text(encoding='utf-8')
    exec(compile(code, r'{build_py}', 'exec'), {{'__name__': '__main__', '__file__': r'{build_py}'}})
    log.write_text('BUILD_OK\\n', encoding='utf-8')
except Exception:
    log.write_text('BUILD_ERR\\n' + traceback.format_exc(), encoding='utf-8')
    raise
""",
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [blender_exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(wrap)],
            check=True,
        )
    finally:
        wrap.unlink(missing_ok=True)
    txt = log.read_text(encoding="utf-8") if log.exists() else "NO_LOG"
    print(txt.strip(), flush=True)
    assert txt.startswith("BUILD_OK"), txt
    shots = extract_shots_from_blend(job, blender_exe, w)
    print(f"BLEND_READY {job.name} | sha256={w.digest(job / w.PROJECT)} | shots={len(shots)}", flush=True)

    probe_frames: list[int] = []
    for sh in shots:
        lo, hi = sh["start"], sh["end"]
        span = hi - lo
        if len(shots) <= 3:
            if span >= 100:
                probe_frames.extend([lo, lo + span // 4, (lo + hi) // 2, lo + (3 * span) // 4, hi])
            else:
                probe_frames.extend([lo, (lo + hi) // 2, hi])
        elif len(shots) <= 6:
            probe_frames.extend([lo, (lo + hi) // 2])
        else:
            probe_frames.append((lo + hi) // 2)
    probe_frames = sorted(set(probe_frames))[:12]

    probe_dir = job / "probe"
    probe_dir.mkdir(exist_ok=True)
    pwrap = job / "_probe_render.py"
    pwrap.write_text(
        f"""
import bpy
from pathlib import Path
s = bpy.context.scene
markers = sorted((m.frame, m.camera.name) for m in s.timeline_markers if m.camera)
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
matches = [d for d in prefs.devices if d.type == 'OPTIX']
for d in prefs.devices: d.use = d in matches
s.cycles.device = 'GPU'
s.cycles.samples = 2
s.cycles.use_denoising = True
if hasattr(s.cycles, 'denoising_use_gpu'):
    s.cycles.denoising_use_gpu = True
s.render.resolution_y = round(216 * s.render.resolution_y / s.render.resolution_x) * 2
s.render.resolution_x = 432
s.render.resolution_percentage = 100
s.render.use_sequencer = False
s.render.use_persistent_data = True
s.render.image_settings.file_format = 'PNG'
out = Path(r'{probe_dir}')
for i in {probe_frames}:
    j = max(j for j, (f, _) in enumerate(markers) if f <= i + 1)
    s.frame_set(i + 1)
    s.camera = bpy.data.objects[markers[j][1]]
    s.render.filepath = str(out / f'{{i:04d}}.png')
    bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )
    with gpu_lock(w, lock_dir):
        try:
            subprocess.run(
                [blender_exe, "-b", "--factory-startup", "--disable-autoexec",
                 str(job / w.PROJECT), "--python-exit-code", "1", "--python", str(pwrap)],
                check=True,
            )
        finally:
            pwrap.unlink(missing_ok=True)

    from PIL import Image, ImageDraw

    sample_png = next(probe_dir.glob("*.png"))
    with Image.open(sample_png) as im:
        W, H = im.size
    cols = 3
    rows = (len(probe_frames) + cols - 1) // cols
    board = Image.new("RGB", (cols * W, rows * (H * 2 + 22)), "#181a1c")
    draw = ImageDraw.Draw(board)
    for k, i in enumerate(probe_frames):
        cx, cy = (k % cols) * W, (k // cols) * (H * 2 + 22)
        with Image.open(job / "frames" / f"{i:04d}.jpg") as orig:
            board.paste(orig.resize((W, H)), (cx, cy))
        with Image.open(probe_dir / f"{i:04d}.png") as mod:
            board.paste(mod.resize((W, H)), (cx, cy + H))
        draw.text((cx + 6, cy + H * 2 + 3), f"frame {i}", fill="white")
    board.save(job / "probe_compare.jpg", quality=92)
    print(f"PROBE_READY {job / 'probe_compare.jpg'} frames={probe_frames}", flush=True)


def cmd_preview(job: Path, blender_exe: str, lock_dir: Path, workers: int, w, quality, compose_preview):
    t0 = time.time()
    shots = extract_shots_from_blend(job, blender_exe, w)
    preview_dir = job / "preview"
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    preview_dir.mkdir(exist_ok=True)

    chunks = []
    for sh in shots:
        lo, hi = sh["start"], sh["end"]
        for a in range(lo, hi + 1, 36):
            chunks.append((a, min(hi, a + 35)))

    def run_chunk(chunk):
        a, b = chunk
        w.command(w.blender(job, preview_dir, a, b, "--backend", "OPTIX", "--preview"))

    with gpu_lock(w, lock_dir):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_chunk, chunks))

    (preview_dir / "project.txt").write_text(w.digest(job / w.PROJECT), encoding="utf-8")
    os.environ["BLENDER_SOURCE_DIRECTORY"] = str(job)
    os.environ["BLENDER_SHOT_OUTPUT"] = str(job)
    compose_preview.run("01", "preview")
    quality.inspect(job)
    audit = w.read(job / "audit.json")
    idx = w.read(job / audit["folder"] / "index.json")
    print(f"PREVIEW_AND_AUDIT_OK {job.name} in {time.time() - t0:.1f}s", flush=True)
    print("  issues:", len(idx["issues"]))
    print("  project_sha256:", audit["project_sha256"])
    print("  preview_sha256:", audit["preview_sha256"])
    print("  audit_sha256:", w.digest(job / "audit.json"))


def verify_three_reviews(job: Path, w, quality):
    for role in ("visual", "geometry", "lead"):
        p = job / f"{role}.json"
        assert p.is_file(), f"Missing {p}"
        data = w.read(p)
        assert data.get("passed") is True, f"{role} not passed"
        assert quality.review(job, role, data), f"{role} failed quality.review()"
    return True


def cmd_final(job: Path, lock_dir: Path, workers: int, w, quality, package_final):
    t0 = time.time()
    verify_three_reviews(job, w, quality)
    assert (job / "preview" / "project.txt").read_text(encoding="utf-8").strip() == w.digest(job / w.PROJECT)
    shots = w.read(job / "shots.json")
    final_dir = job / "final"
    proj_hash = w.digest(job / w.PROJECT)
    proj_marker = final_dir / "project.txt"
    if final_dir.exists() and (not proj_marker.exists() or proj_marker.read_text(encoding="utf-8").strip() != proj_hash):
        shutil.rmtree(final_dir)
    final_dir.mkdir(exist_ok=True)
    proj_marker.write_text(proj_hash, encoding="utf-8")

    chunks = []
    for j_idx, sh in enumerate(shots):
        lo, hi = sh["start"], sh["end"]
        for a in range(lo, hi + 1, 32):
            b = min(hi, a + 31)
            q = final_dir / f"shot{j_idx}"
            if not all((q / f"{i:04d}.png").is_file() and (q / f"{i:04d}.png").stat().st_size > 128 for i in range(a, b + 1)):
                chunks.append((a, b))

    def run_chunk(chunk):
        a, b = chunk
        w.command(w.blender(job, final_dir, a, b, "--backend", "OPTIX"))

    with gpu_lock(w, lock_dir):
        if chunks:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run_chunk, chunks))

    print(f"FINAL_RENDER_DONE {job.name} in {time.time() - t0:.1f}s", flush=True)
    archive_name = f"{job.name}_正式交付.zip"
    package_final.D = job.parent
    package_final.package(job.name, archive_name, member_key=job.name, original_path=job / "incoming" / "01_original.mp4")
    built_zip = job.parent / "delivery" / archive_name
    cand = job / "candidate.zip"
    built_zip.replace(cand)
    with ZipFile(cand) as z:
        assert z.testzip() is None and len(z.namelist()) == 4
    w.write(job / "binding.json", dict(**w.qa_signature(job), archive_sha256=w.digest(cand)))
    quality.reopen(job, cand)
    print(f"CANDIDATE_READY {job.name} | size={cand.stat().st_size/1024/1024:.1f}MB | archive_sha256={w.digest(cand)}", flush=True)


def _verify_delivery_hard_gates(job: Path):
    """Enforce upgraded Route 1 hard gates before copying any deliverable ZIP."""
    scripts_root = str(Path(__file__).resolve().parent)
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    import align_gate
    import precheck_gate

    ok, rep = align_gate.gate_job(job)
    if not rep.get("uses_local_humans", False) and rep.get("frames_with_orig", 0) > 0:
        raise RuntimeError(f"PUBLISH_BLOCKED {job.name}: build.py does NOT load _local_humans.json in code")
    if not ok:
        raise RuntimeError(f"PUBLISH_BLOCKED {job.name}: align_gate {rep.get('status')} reasons={rep.get('reasons')}")

    clips = precheck_gate.check_persistent_clipping(job, min_frames=15)
    if clips:
        verdict_p = job / "vqa_verdict.json"
        waivers = []
        if verdict_p.is_file():
            try:
                vdata = json.loads(verdict_p.read_text(encoding="utf-8-sig"))
                for wv in (vdata.get("collision_waivers") or []):
                    if isinstance(wv, dict) and wv.get("pair") and len(str(wv.get("reason", "")).strip()) >= 12:
                        waivers.append(str(wv["pair"]).strip().lower())
            except Exception:
                pass
        unwaived = [c for c in clips if not any(p in c["pair"].lower() for p in waivers)]
        if unwaived:
            raise RuntimeError(
                f"PUBLISH_BLOCKED {job.name}: {len(unwaived)} unwaived persistent (>=15f) actor-actor BVHTree collisions "
                f"(top={unwaived[:2]})"
            )

    verdict_p = job / "vqa_verdict.json"
    if not verdict_p.is_file():
        raise RuntimeError(f"PUBLISH_BLOCKED {job.name}: missing vqa_verdict.json")
    vdata = json.loads(verdict_p.read_text(encoding="utf-8-sig"))
    rev = str(vdata.get("reviewer", "")).strip().lower()
    if not rev or rev.startswith(("pending", "auto", "script", "fake", "bypass", "user-verified", "user-approved", "self-probe", "manual")):
        raise RuntimeError(f"PUBLISH_BLOCKED {job.name}: non-blind reviewer='{vdata.get('reviewer')}'")


def cmd_publish(job: Path, delivery_root: Path, w, quality):
    cand = job / "candidate.zip"
    assert cand.is_file(), f"Missing {cand}"
    fin = w.read(job / "final.json")
    assert fin.get("passed") is True and fin.get("archive_sha256") == w.digest(cand), "final.json mismatch"
    assert w.proof(job, fin), "final.json proof failed"
    verify_three_reviews(job, w, quality)
    _verify_delivery_hard_gates(job)
    delivery_root.mkdir(parents=True, exist_ok=True)
    dest = delivery_root / f"{job.name}_正式交付.zip"
    if dest.exists() and w.digest(dest) != w.digest(cand):
        raise FileExistsError(f"Delivery conflict: {dest}")
    shutil.copyfile(cand, dest)
    h = w.digest(dest)
    assert h == w.digest(cand)
    w.write(job / "delivered.json", dict(archive=str(dest), sha256=h, size=dest.stat().st_size))
    print(f"PUBLISHED {dest} | size={dest.stat().st_size/1024/1024:.1f}MB | sha256={h}", flush=True)


def resolve_workers(raw: str) -> int:
    text = str(raw).strip().lower()
    if text == "auto":
        try:
            scripts_root = str(Path(__file__).resolve().parent)
            if scripts_root not in sys.path:
                sys.path.insert(0, scripts_root)
            import hardware_probe
            report = hardware_probe.probe_all()
            w_count = int(report["recommendations"]["render_workers_per_gpu"])
            print(f"[auto-workers] GPU/CPU/RAM probe selected --workers {w_count}", flush=True)
            return max(1, w_count)
        except Exception as exc:
            print(f"[auto-workers] probe failed ({exc}); falling back to --workers 2", flush=True)
            return 2
    val = int(text)
    if val < 1:
        raise ValueError(f"--workers must be >= 1 or 'auto', got {raw!r}")
    return val


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("job", type=Path)
    p.add_argument("--blender", default=None, help="Blender executable (or WHITE_BLENDER / BLENDER / PATH)")
    p.add_argument("--lock-dir", default=None, help="Directory holding _gpu.lock (or BAIMO_WORK_ROOT)")


def main():
    ap = argparse.ArgumentParser(description="Portable Route 1 pipeline runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_common_args(sub.add_parser("build"))
    pr = sub.add_parser("preview")
    add_common_args(pr)
    pr.add_argument("--workers", default="auto", help="Worker count integer or 'auto' (hardware_probe)")
    fn = sub.add_parser("final")
    add_common_args(fn)
    fn.add_argument("--workers", default="auto", help="Worker count integer or 'auto' (hardware_probe)")
    pb = sub.add_parser("publish")
    add_common_args(pb)
    pb.add_argument("--delivery-root", default=None, help="Delivery output directory (or BAIMO_DELIVERY_ROOT)")

    args = ap.parse_args()
    job = args.job.resolve()
    blender_exe = resolve_blender(args.blender)
    scripts_dir = resolve_pipeline_scripts()
    lock_dir = Path(args.lock_dir or os.environ.get("BAIMO_WORK_ROOT") or job.parent).resolve()
    w, quality, compose_preview, package_final = load_pipeline_modules(scripts_dir, blender_exe)

    if args.cmd == "build":
        cmd_build(job, blender_exe, lock_dir, w)
    elif args.cmd == "preview":
        cmd_preview(job, blender_exe, lock_dir, resolve_workers(args.workers), w, quality, compose_preview)
    elif args.cmd == "final":
        cmd_final(job, lock_dir, resolve_workers(args.workers), w, quality, package_final)
    elif args.cmd == "publish":
        delivery_root = Path(
            args.delivery_root or os.environ.get("BAIMO_DELIVERY_ROOT") or (job.parent / "delivery")
        ).resolve()
        cmd_publish(job, delivery_root, w, quality)


if __name__ == "__main__":
    main()
