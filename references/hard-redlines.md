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
6. **Mannequin facing-direction & `core.rot(yaw, pitch, roll)` sign convention (`core.rot(0)` faces `-Y`)**:
   - On the approved 10-part mannequin, `core.rot(0)` places the white visor and chest bar facing **`-Y` (toward the camera)**, with the camera looking toward **`+Y`**.
   - Never add a hardcoded `180.0` yaw offset for front-facing subjects; bind `body_yaw` / `head_yaw` from `_local_humans.json` and visually verify that white visors/chest bars appear on front-facing subjects.
   - **Right-hand-rule signs** (`core.rot(y, p, r) = Rz(y) @ Rx(p) @ Ry(r)`):
     - **`roll > 0`** tilts head (`+Z`) toward **screen-RIGHT (`+X`)**; **`roll < 0`** tilts head toward **screen-LEFT (`-X`)**.
     - **`pitch > 0`** tilts head forward toward local `-Y` (bowing forward when facing camera); **`pitch < 0`** leans back toward local `+Y`.
     - **Supine horizontal lying (face up)**: Head **LEFT** / Legs **RIGHT** → `core.rot(+90, -90, 0)`; Head **RIGHT** / Legs **LEFT** → `core.rot(-90, -90, 0)`. Never confuse the two!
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
   - Rely on the extractor's edge-crop `sz`/`y` freeze (`extract_humans.py` / `qwen4_humans.py`) and, for stationary subjects revealed by a camera pan (`stationary=true` / `world_anchor`), sample their world anchor ONLY over actual observed frames (`obs_lo..obs_hi`) and lock their 3D world `(X, Y, Z)` while preserving live upper-body/head animation.
11. **Primary action focal-point 2D alignment, linear-landmark fidelity & interaction causality (`ray_to_floor`, NEVER hand-guess world XY or polar circles)**:
   - Any supplemental visible actor or ground prop (runners, finish tape, vehicles, tents) MUST be placed via `ray_to_floor(g, frame, x_norm, y_norm, floor_z)` from measured source pixel coordinates — never hand-guessed `(x, y)` world coordinates.
   - Linear landmarks (guardrails, road edges, curbs, coastlines, retaining-wall bases) MUST be built as 3D polylines from `_qwen4_layout.json`'s `linear_landmarks` or `ray_to_floor()` sampled at 4–6 key source vertices capturing every visible bend/elbow — NEVER replace a bent road/guardrail with a guessed circular arc `r(theta)`.
   - For crossing/contact interactions (breaking a finish tape, passing a doorway, handing off a prop), share ONE 3D contact anchor (`p_mid`) between prop and actor (never project them from different frames) and explicitly hide/switch the prop state after break/release (`key_prop_window` after `key_stage_visibility`).
   - During blind QA, verify every core interaction across **3 consecutive stages (`pre → contact → post`)**: if the primary action focal point is displaced by **`> 15%` of frame width/height**, if a major guardrail/road bend silhouette is replaced by a wrong circular arc, or if causality is broken (e.g., runner never crosses the finish tape, or tape remains stretched intact after being broken), it **must be marked `major` and rejected**.
12. **Background crowd facing, grounding & arm fidelity (never overwrite prior yaws or float guests against walls)**:
   - Never overwrite background actors' `_local_humans.json` `body_yaw` / `head_yaw` with hardcoded constant front-facing angles (e.g., `yaw_const` in `±40°` applied via `_apply_curves`), which flips back-facing, side-profile, and embracing people straight toward the camera with white visors. For genuinely noisy distant actors (`avg_size < 16px`), orient them toward the scene's primary action focal point rather than the camera.
   - Never place background crowds solely with `core.animated(..., depth_offset=...)` plus aggressively clamped `size_bounds` without shared ground-plane clamping (`pelvis.z = floor_z + 0.93 * scale` via `ray_to_floor`), which causes floating mannequins pasted against background walls.
   - During blind QA, **always audit the background crowd layer independently**: verify (a) facing directions match back/side/embracing subjects (no wall of forward-facing white visors), (b) feet/legs are properly grounded or occluded behind foreground tables (no floating mid-air), and (c) active crowds are not stamped with uniform stiff idle-arm templates.
13. **No blind foreground arm-template copying & strict `align_overrides` discipline**:
   - Never copy a raised/table-top arm vector (e.g., static `local_limbs(..., forearm z > 0)`) across both sides of a two-shot without checking the source frame for each actor — subjects whose arms rest below the table or off-frame must keep arms lowered.
   - When `align_gate.py` fires combined `CRITICAL` errors (`severe_missing` + `pos` + `size`/`logErr`), treat them as real `build.py` defects until frame-by-frame evidence proves specific extractor false positives. Every `align_overrides.json` entry must be `>= 12` chars and cite concrete frame/shot/track numbers (`fXXXX`, `Shot N`, `镜N`, `sN_qM`) — never dismiss a combined `CRITICAL` as a generic "false positive".
14. **Hard publish gates, L/R arm X-axis sign & per-pair BVHTree collision waivers (zero cross-session regressions)**:
   - **`uses_local_humans` is AST-verified**: mentioning `_local_humans.json` inside a comment or docstring does NOT count.
   - **Arm L/R X-axis sign convention**: Under `core.rot(0)` (white visor facing `-Y`), `upper_arm.R` is on screen-LEFT (`-X`) and `upper_arm.L` is on screen-RIGHT (`+X`). Passing `ar.x >= +0.08` and `al.x <= -0.08` folds both arms inward across the belly/groin and triggers `CRITICAL` (`inverted_arm_x_sign`). Sustained arm/pose mismatch across the shot is **`major`**, never `minor`.
   - **No blanket `collision_checked: true` washout**: Persistent (`>= 15` frames) cross-actor BVHTree collisions block `pass_3qa.py` and `route1_pipeline.py publish` unless each pair is explicitly listed in `vqa_verdict.json` under `collision_waivers: [{"pair": "...", "reason": "... (>=12 chars)"}]`.
   - **Strict blind reviewer identity**: `user-verified-*`, `user-approved-*`, `self-probe-*`, and `manual-*` reviewer IDs are rejected by both `pass_3qa.py` and `publish`. Every pack entering delivery (including unchanged legacy packs) must pass the same automated gates.
15. **Multi-actor left-to-right ordering, per-track exclusion isolation & anti-dilution blind QA (prevents `733 f0060–f0084` swaps)**:
   - **Left-to-right ordering & scale match (`major`)**: On every frame with `>= 2` foreground/midground actors, the previz MUST preserve the source's **left-to-right X ordering** and **relative body-scale order** (e.g., child vs adult). Any sustained (`>= 2` sampled frames) horizontal swap, wrong-side teleport, or premature lane-crossing (e.g., boy jumping from bottom-left behind adult to far-right stairs) **must be marked `major` and rejected**, never passed on a global average score.
   - **Per-shot structured L→R checklist & sheet batching**: To prevent attention dilution on dense jobs, split blind QA reviews with `> 10` sheets into focused batches (or per-shot passes). For every multi-actor sheet, the blind reviewer MUST explicitly compare and record **source L→R order vs previz L→R order** (not just 4 global numbers); any order mismatch automatically fails the shot (`overall_passed = false`).
   - **Isolate extractor false positives per track — NEVER use global `pos`/`facing`/`size` overrides**: When a shot contains a verified non-human false positive (e.g., cartoon locomotive face, spherical street bollards/bushes, wall photos), exclude that specific track/frame range in `track_exclusions.json`. Never apply a job-wide `pos` override that can hide real actor misplacement in another shot.
   - **No report-only `_local_humans.json` binding & keep color labels consistent**: Loading `_local_humans.json` only into a `targets` dict for reporting while hand-keyframing mismatched world trajectories violates Rule #8. Keep docstrings/comments strictly synchronized with actual `core.append(..., color)` rig colors so reviewers and authors never confuse actor identities.
