# Route 1 QA & Modeling Hard Redlines

1. **Background semantics (never downgrade to `minor`)**:
   - Missing major architecture, storefronts, walls, doorways, or street tree rows (collapsed into blank gray background), or inventing large blockers (trunks/pillars/walls) behind the subject, **must be marked `major` and rejected**.
2. **Large pan shots (`|yaw| > 10°`) require 3-segment verification**:
   - Verify **start / mid / end** segments independently for left/right foreground-background ratios, landmark presence, and correct side placement. Never pass based on mid/end frames alone.
3. **No fake flat planes to fill backgrounds**:
   - Never block sky or street vanishing points with flat, featureless slabs/billboards/gray walls that do not match source perspective. Prefer open sky over fake geometry.
4. **Complete subjects & natural poses**:
   - Cross-check source frames before deleting short tracks (do not drop real distant people solely by track length).
   - Never lock a constant angle (e.g. fixed `180°`) across back-view head/torso turns.
   - Keep backlight/doorway light power restrained (e.g. `150–250 W`) so spherical heads do not blow out like lightbulbs.
5. **2-round stop-loss per shot**:
   - `<= 3` localized issues in a shot → **`patch`** (targeted fix).
   - Wrong background structure/perspective, or **2 consecutive failed `patch` rounds** → escalate to **`rebuild_shot`** while keeping passed shots untouched.
6. **Mannequin facing-direction convention (`core.rot(0)` faces `-Y`)**:
   - On the approved 10-part mannequin, `core.rot(0)` places the white visor and chest bar facing **`-Y` (toward the camera)**.
   - Never add a hardcoded `180.0` yaw offset for front-facing subjects; bind `body_yaw` / `head_yaw` from `_local_humans.json` and visually verify that white visors/chest bars appear on front-facing subjects.
   - `align_gate.py` checks `shoulder.L.x - shoulder.R.x` vs `_local_humans.json` `body_yaw` and flags sustained `180°` front/back inversions as `CRITICAL` (`facing_check.suspect`).
7. **Mandatory 4-item re-verification checklist after any fix**:
   - Even after a targeted `patch`, never inspect only the modified spot. Re-verify all 4 items in order:
     1. **Front/back facing direction** (white visor/chest bar visible on front-facing subjects?)
     2. **Camera pan/tilt direction** (matches source start/mid/end?)
     3. **Actor count & phantom detections** (no missing real subjects, no wall-photo/edge phantoms?)
     4. **Clipping & ground/seat contact** (no overlapping torsos/arms, no floating or sunken legs?)
8. **NEVER discard real per-frame tracks for static hand-placed mannequins (`major`)**:
   - `build.py` MUST load and bind real per-frame trajectories from `_local_humans.json` (Qwen4 / YOLO-merged) for all dynamic subjects (runners, crossing officials, hugging/embracing pairs, bending staff, passing background pedestrians).
   - Replacing live moving actors with static standing proxies just to make frames look clean — or using blanket `align_overrides` (`>= 3` core axes) to bypass `align_gate.py` — is strictly forbidden and **must be marked `major` and rejected**.
   - Use unified ground-plane clamping (`pelvis.z = floor_z + 0.93 * scale`) and `cam_rel_rot()` ON TOP OF real per-frame trajectories rather than throwing trajectories away.
9. **Zero-skipped-sheets independent blind QA**:
   - `visual_qa_pack.py` samples at **0.4s (normal/slow)** and **0.2s (fast/large-pan)** intervals.
   - The independent blind reviewer subagent MUST inspect **100% of the sheets listed in `vqa_manifest.json`** (zero skipping). `pass_3qa.py` rejects any verdict missing even one sheet.
   - Any shot where the source shows clear live action (hugging, crossing, bending, walking past) while the previz stands frozen **must be marked `major` and rejected**.
10. **Edge-entry/exit jitter & stationary world-anchor lock**:
   - Never compute 3D depth directly from raw border-cropped `sz` when an actor enters or exits near the left/right frame edge (`x < 0.12*W` or `x > 0.88*W`) — truncated bboxes collapse `sz` and cause severe depth-pop/vertical bounce.
   - Rely on the extractor's edge-crop `sz`/`y` freeze (`extract_humans.py` / `qwen4_humans.py`) and, for stationary subjects revealed by a camera pan (`stationary=true` / `world_anchor`), lock their 3D world `(X, Y, Z)` to their stable interior-frame `world_anchor` while preserving live upper-body/head animation.
