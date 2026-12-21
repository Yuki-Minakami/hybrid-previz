# Optional Variant: Route 1-Lite (Local VLM Pre-Check + Cloud `lead` QA)

When a local vision-language worker (for example, an OpenAI-compatible or local VLM endpoint running Qwen) is available and you want to reduce cloud QA token cost:

1. **Local CV/3D math extraction (0 LLM tokens)** — same as Route 1 Step 2.
2. **Agent writes clean `build.py`** — keep spatial design and modeling on the primary coding agent.
3. **Local VLM pre-check (`visual-qa` + `geometry-qa`)** — invoke your local worker script (pass path via env var or CLI; do not hardcode personal paths):
   ```bash
   python "<path-to-local-vlm-worker>" visual-qa "<abs-path-to-job>"
   python "<path-to-local-vlm-worker>" geometry-qa "<abs-path-to-job>"
   ```
   - Verify both `visual.json` and `geometry.json` pass `quality.review(Path(job), role, data) == True` and bind the latest hashes.
   - On rejection, apply targeted `patch` (or `rebuild_shot` after 2 failed rounds).
4. **Primary agent independently runs full `lead` QA**:
   - Follow `scripts/pipeline/prompts/lead.md`.
   - Do not rely only on `probe_compare.jpg`; inspect full shot comparisons and re-check flagged intervals.
   - Score `motion`, `framing`, `camera`, `physics` (all `>= 90` required for `passed: true`).
   - Proceed to `final --workers 2`.

> **VRAM note**: A resident ~23 GB local VLM on a 32 GB GPU leaves ~8–9 GB VRAM — enough to run the 4 extraction scripts sequentially (1 job at a time) and OptiX `--workers 2` rendering.
