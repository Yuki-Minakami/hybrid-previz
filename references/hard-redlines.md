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
