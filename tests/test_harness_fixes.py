"""Mock tests for the 2026-12-25 reliability fixes. No network, no paid API.

Run: MODEL_NAME=google-cloud/gemini-4-hydrogen OPENAI_API_KEY=dummy \
  python tests/test_harness_fixes.py
"""

import asyncio
import io
import json
import os
import sys
import zipfile

os.environ.setdefault("MODEL_NAME", "google-cloud/gemini-4-hydrogen")
os.environ.setdefault("OPENAI_API_KEY", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import serve  # noqa: E402


class FakeSession:
  """In-memory stand-in for taskbridge.Session."""

  def __init__(self, files=None):
    self.files = dict(files or {})
    self.logs = []
    self.workdir = "/work"
    self.instruction = "task"
    self.mcp_servers = []
    self.final_message = ""

  async def read_file(self, path):
    if path not in self.files:
      raise FileNotFoundError(path)
    return self.files[path]

  async def write_file(self, path, data, append=False):
    if isinstance(data, str):
      data = data.encode()
    self.files[path] = data
    return len(data)

  async def log(self, message):
    self.logs.append(message)

  def time_left(self):
    return None


class FakeAPIError(Exception):
  def __init__(self, status_code, message):
    super().__init__(message)
    self.status_code = status_code


def test_placeholder_formats():
  blob = serve.placeholder_bytes("submission.zip")
  with zipfile.ZipFile(io.BytesIO(blob)) as zf:
    assert zf.namelist() == ["README.txt"]
    assert b"Preliminary checkpoint" in zf.read("README.txt")
  assert json.loads(serve.placeholder_bytes("out.json"))["status"]
  assert serve.placeholder_bytes("notes.md").startswith("# Preliminary")
  print("ok placeholder formats (valid zip/json/md)")


def test_checkpoint_creates_missing_skips_existing():
  session = FakeSession({"inputs/schedule.csv": b"a,b\n1,2\n"})
  plan = (
      "Deliverables: submission.zip at the root and report/summary.md."
      " Read inputs/schedule.csv and ../escape.zip first."
  )
  created = asyncio.run(serve.checkpoint_deliverables(session, plan))
  assert created == ["submission.zip", "report/summary.md"], created
  assert session.files["inputs/schedule.csv"] == b"a,b\n1,2\n"  # untouched
  assert "../escape.zip" not in session.files
  with zipfile.ZipFile(io.BytesIO(session.files["submission.zip"])):
    pass  # structurally valid zip checkpoint
  print("ok checkpoint creates missing, skips existing/escaping paths")


def test_vision_degradation():
  serve.VISION_DISABLED = False
  session = FakeSession()
  messages = [
      {"role": "system", "content": "sys"},
      {
          "role": "tool",
          "tool_call_id": "1",
          "content": [
              {"type": "text", "text": "Image: drawing.png (800x600)"},
              {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,x"}},
          ],
      },
  ]
  exc = FakeAPIError(400, "image_url is not supported by this model")
  retry = asyncio.run(
      serve.recover(session, messages, exc, iter(serve.RETRY_WAITS), 0)
  )
  assert retry is True
  assert serve.VISION_DISABLED is True
  parts = messages[1]["content"]
  assert all(p["type"] != "image_url" for p in parts)
  assert any("image omitted" in p["text"] for p in parts)
  # Later read_image degrades to caption-only guidance, not a crash.
  out = asyncio.run(
      serve.run_tool(
          session,
          {},
          {"name": "read_image", "arguments": json.dumps({"path": "d.png"})},
      )
  )
  assert "caption-only" in out
  # A 400 with no images left is still fatal (not retried forever).
  retry = asyncio.run(
      serve.recover(session, messages, exc, iter(serve.RETRY_WAITS), 0)
  )
  assert retry is False
  serve.VISION_DISABLED = False
  print("ok vision 400 strips images once, then caption-only")


def test_request_budget_trims_old_tool_results():
  session = FakeSession()
  messages = [{"role": "system", "content": "sys"}]
  for i in range(6):
    messages.append(
        {"role": "tool", "tool_call_id": str(i), "content": "x" * 20000}
    )
  before = serve.estimate_tokens(messages)
  old = serve.REQUEST_TOKEN_BUDGET
  serve.REQUEST_TOKEN_BUDGET = 8000  # the Groq cap that killed a dev run
  try:
    after = asyncio.run(serve.enforce_request_budget(session, messages))
  finally:
    serve.REQUEST_TOKEN_BUDGET = old
  assert before > 8000, before
  assert after <= 8000, after
  assert any("cut to save context" in m["content"] for m in messages[1:])
  print(f"ok request budget trims {before} -> {after} est. tokens (cap 8000)")


if __name__ == "__main__":
  test_placeholder_formats()
  test_checkpoint_creates_missing_skips_existing()
  test_vision_degradation()
  test_request_budget_trims_old_tool_results()
  print("ALL 4 MOCK TESTS PASSED")
