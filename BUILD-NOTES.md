# BUILD-NOTES — ple-markonah harness

## What was built (5 Des 2026)
- Base: `plan-verify` (518 lines) — planner/worker/verifier, time budgets,
  retry + context-shortening logic. Kept intact.
- Added MCP support (ported `MCPServer` + catalog `mcp_find`/`mcp_call` from
  `custom-openai`, simplified to catalog-only). Dead MCP servers fail
  gracefully (logged, empty catalog) — verified with a mock.
- Added `read_image` (vision): reads image bytes via `session.read_file`,
  downscales to 1600 px with Pillow, JPEG-encodes, returns OpenAI content
  parts (text caption + `image_url` data URL). Non-image input returns an
  error text part. Verified: 3000x2000 PNG → 36 KB base64.
- Fixed a real bug during testing: the `tool()` helper's first parameter was
  named `name`, which collided with the `mcp_call` tool's `name` parameter.
  Renamed the helper's parameter to `fname`.
- `requirements.txt` adds only Pillow (image downscale runs in the serve
  container). PDF/spreadsheet/IFC reading is done through the task's MCP
  servers and `bash`, not by installing libraries into the serve container —
  the model runs code in the *task* container, which has no internet.
- `submission.yaml`: name `ple-markonah`, model
  `google-cloud/gemini-4-hydrogen` (provisional, see below).
- Tests run (no Docker): `py_compile` OK; tool schemas valid; `read_image`
  downscale + error path OK; MCP dead-server OK; config OK.

## Model choice (provisional)
Default `google-cloud/gemini-4-hydrogen`. Reasoning:
- Same price as Gemini 3.8 Flash ($1.50 in / $7.50 out per 1M tokens),
  newer Gemini 4 generation, added Nov 2026.
- The competition ranks on a score-vs-cost Pareto frontier, so a cheap
  capable model beats an expensive one at equal score — but a too-weak model
  scores below the 0.138 eligibility threshold and is worthless.
- Candidates to test on a dev-task subset once access is ready:
  Hydrogen ($1.50/$7.50) vs Gemini 3.8 Flash ($1.50/$7.50) vs
  Gemini 3.1 Pro ($2/$12, the reference cost) vs Claude Opus 5.5 ($4/$20,
  strongest, most expensive) vs gpt-oss-120b ($0.09/$0.36, cheapest).
- The harness is model-agnostic (MODEL_NAME from env); switching is a
  one-line change in `submission.yaml` + regenerating artifacts with that
  model. Artifacts MUST be generated with the submitted model.

## Risks / open items
1. `read_image` puts an `image_url` part inside a *tool* message. The OpenAI
   API accepts this; whether the Google proxy (Gemini/Claude via
   OpenAI-compatible) translates it cleanly is unproven until a real task
   run. Fallback if it fails: drop the image part, keep the caption.
2. `mcp_call` arguments are a JSON string (the model must serialize them).
   The `custom-openai` sample does the same; acceptable.
3. No real task run yet — needs Docker + Harbor + HF dev dataset + a model
   endpoint (see PLAN.md blockers). `kit check` and `eval/run.py` are the
   authoritative gates; run them before submitting.
4. The 12 rubric tasks need large world images (~17 GB) and a judge
   (Claude Opus 5.5 by default). Budget time and disk for that.
5. Dev eval cost: ~$183 for all 29 tasks with gemini-3.1-pro; less with a
   cheaper model. Run a cheap subset first (checks-only tasks), then expand.

## Next steps
1. User provides: HF read token (+ accept dataset terms), model API for dev
   (GCP Vertex AI project or commercial key), and a bigger eval machine
   (cloud VM, 8+ CPU / 32 GB RAM) — or accepts limited validation.
2. Install Docker + uv + Harbor on the eval machine; `kit check` the harness
   (expect `ready to submit`).
3. Run a 3–5 task subset (checks-only first) with 2–3 candidate models;
   pick the model by score vs cost.
4. Run the full 29-task dev set; generate `artifacts/`; write the writeup
   (≤2.000 words, 3 required images); submit the ZIP before 6 Jan 2027
   06.59 WIB.
