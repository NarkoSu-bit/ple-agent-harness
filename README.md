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

`model_api: google-cloud/gemini-4-hydrogen` (provisional — see BUILD-NOTES.md).
Same price as Gemini 3.8 Flash ($1.50 / $7.50 per 1M input/output tokens),
newer Gemini 4 generation. The choice is confirmed or changed after running
a few dev tasks with 2–3 candidate models (score vs. cost, the competition's
Pareto ranking).

## Files

| File | Purpose |
|---|---|
| `serve.py` | The harness (planner/worker/verifier + MCP + vision) |
| `taskbridge.py` | The serve protocol (from the kit, unchanged) |
| `submission.yaml` | Entry name, model, install/serve commands |
| `requirements.txt` | `openai`, `websockets`, `Pillow` (image downscale) |

## Validate (no Docker needed)

```bash
python3 -m py_compile serve.py taskbridge.py
# with the kit's pinned deps in a venv:
OPENAI_API_KEY=dummy MODEL_NAME=google-cloud/gemini-4-hydrogen python -c "import serve"
```

Full validation needs Docker + Harbor + the gated dev dataset; see
`../PLAN.md` (blockers: HF token, model API for dev, a bigger eval machine).
`kit check` and `eval/run.py` are the authoritative checks before submitting.
