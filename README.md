# ple-markonah: plan-work-verify harness with engineering tools

Builds on [`plan-verify`](../kit-repo/sample_submissions/plan-verify/) (planner,
worker, verifier in three separate conversations on one model) with
engineering tools for the Physical-Engineering's Last Exam.

## How it works

`serve.py` runs the same agent loop across three roles, each with a time
budget:

| Step | Wraps up when |
|---|---|
| Planner | 10% of total task time is used (`PLAN_SHARE`) |
| Worker | 25% of total task time remains (`CHECK_SHARE`) |
| Verifier | 12.5% of total task time remains |
| Fix round | 4 minutes remain (`WRAP_UP_SEC`) |

A verification or fix step only starts if at least 2 minutes remain before its
wrap-up deadline (`MIN_STEP_SEC`); otherwise it is skipped. Up to 2
verify-and-fix rounds (`MAX_FIX_ROUNDS`).

## What is new over `plan-verify`

- **Task MCP tools.** The task's MCP servers (documents, spreadsheets, email,
  CAD) are exposed through `mcp_find` / `mcp_call` (catalog mode, so a task
  with many MCP tools never hits a tool-count limit). `plan-verify` does not
  call MCP servers at all, which `kit check` flags at the `mcp` stage and
  which leaves the 12 world-environment (rubric) tasks without their project
  applications.
- **`read_image`.** Reads a drawing, plan, figure, or scan and sends it to the
  model as a vision input (base64 JPEG data URL, downscaled to 1600 px with
  Pillow). The model can read CAD sheets instead of guessing from filenames.
  Non-image bytes return an error string, never a crash.
- **Worker discipline.** The worker must compute with code, recompute every
  number it writes before delivering, and prefer the task's MCP applications
  for documents and spreadsheets.
- **Planner/verifier read-only.** Both get `bash`, `read_file`, `read_image`
  plus the MCP tools, and are instructed not to modify anything.

## Model

`model_api: google-cloud/gemini-4-hydrogen` is the declared Stage 2 model
(official kit model id; $1.50 / $7.50 per 1M input/output tokens). The
committed `artifacts/` were generated locally on 2026-12-05 with Gemma 4 26B
through the public Gemini API free tier, because that key's free tier allows
only 20 requests/day for Hydrogen-class models; the evaluator proxy removes
that quota constraint. The switch after artifact generation is documented in
`submission.yaml` and the writeup. Hydrogen has not been measured on a
completed dev task, so this is a reasoned bet, not a measured result.

## Reliability fixes (2026-12-25, mock-tested locally)

Dev runs scored 0.0 because every run died on infrastructure (quota,
per-minute token caps, 429/503) before any deliverable existed. Three fixes
target exactly that, each covered by `tests/test_harness_fixes.py` with a
mock session/model (no paid API):

- **Deliverable-first checkpointing.** After planning, the harness creates a
  structurally valid placeholder at each deliverable path named in the plan
  that does not exist yet (valid zip for `.zip`, skeleton text/JSON/CSV for
  text formats), and the worker prompt requires checkpointing other formats
  as its first action and overwriting the placeholder as numbers firm up. An
  interruption now leaves a preliminary package instead of nothing.
- **Vision degradation.** If the endpoint rejects a request carrying an
  image with HTTP 400 (text-only model), the image parts are stripped once,
  replaced with a caption note, and the call retried; later `read_image`
  calls return caption-only guidance instead of failing the run.
- **Request-size budget.** Before each model call the harness estimates the
  request size and trims the oldest tool results until it fits
  `REQUEST_TOKEN_BUDGET` (default 60,000 estimated tokens), so context
  growth cannot walk into a per-minute token cap mid-task.

## Files

| File | Purpose |
|---|---|
| `serve.py` | The harness (planner/worker/verifier + MCP + vision) |
| `taskbridge.py` | The serve protocol (from the kit, unchanged) |
| `submission.yaml` | Entry name, model, install/serve commands |
| `requirements.txt` | `openai`, `websockets`, `Pillow` (image downscale) |
| `LICENSE` | Apache-2.0 |
| `artifacts/` | Dev-set artifacts (1 attempted task, kept for inspection) |
| `tests/test_harness_fixes.py` | Mock tests for the reliability fixes |

## Validate (no Docker needed)

```bash
python3 -m py_compile serve.py taskbridge.py
# with the kit's pinned deps in a venv:
OPENAI_API_KEY=dummy MODEL_NAME=google-cloud/gemini-4-hydrogen python -c "import serve"
```

Full validation needs Docker + Harbor + the gated dev dataset; see
`../PLAN.md` (blockers: HF token, model API for dev, a bigger eval machine).
`kit check` and `eval/run.py` are the authoritative checks before submitting.
