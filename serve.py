# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plan-work-verify harness with engineering tools for PLE.

Three specialized agent roles per task (from `plan-verify`):
1. The planner inspects the task's files and writes a plan describing each
   deliverable, its path and format, and how to verify it.
2. The worker executes the task using the plan; its answer becomes the final
   message.
3. The verifier starts with a fresh conversation containing only the task, the
   plan, and the worker's summary. It inspects the deliverables and replies
   `PASS` or lists specific gaps, which are sent back to the worker for up to
   `MAX_FIX_ROUNDS` rounds while sufficient time remains.

Engineering additions over `plan-verify`:
- Task MCP servers (documents, spreadsheets, email, CAD) are exposed through
  `mcp_find` / `mcp_call`, so the harness can read and write the project
  applications the world-environment tasks provide. `plan-verify` does not
  call MCP servers at all.
- `read_image` sends a drawing or figure to the model as a vision input
  (base64 data URL, downscaled with Pillow), so the model can read CAD
  sheets, plans, and scanned figures instead of guessing from filenames.
- The worker is instructed to compute with code, to verify every number it
  writes by recomputing it, and to prefer the task's MCP applications for
  documents and spreadsheets.

The planner and verifier receive only read tools and are instructed not to
modify any file. The model is the single `google-cloud/<id>` model declared
in `submission.yaml`; all roles use it.
"""

import asyncio
import base64
import io
import json
import os
import re
import zipfile

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2
# Images sent to the model are downscaled to this longest side and JPEG
# encoded, so a drawing stays readable without blowing up the context.
IMAGE_MAX_DIM = 1600
IMAGE_MAX_BYTES = 1_500_000
# MCP tools are exposed through mcp_find / mcp_call (catalog mode) rather
# than one function per tool, so a task with many MCP tools never hits a
# tool-count limit.
MCP_FIND_LIMIT = 8
# Estimated-token ceiling for one model request. The whole conversation is
# resent every call, so without a budget context growth walks into a
# per-minute token cap (observed: an 8,692-token request rejected by an
# 8,000 TPM cap) or the context window mid-task. Oldest tool results are
# trimmed before the call until the estimate fits. Set
# REQUEST_TOKEN_BUDGET to the endpoint's per-minute cap when that is lower.
REQUEST_TOKEN_BUDGET = int(os.environ.get("REQUEST_TOKEN_BUDGET", "60000"))
# Set once the endpoint rejects an image with HTTP 400 (text-only model):
# read_image then degrades to caption-only guidance instead of failing.
VISION_DISABLED = False
# Deliverable paths named in the plan get a structurally valid placeholder
# before the worker starts, so an infrastructure failure leaves a
# preliminary package instead of no deliverable at all. Only formats a
# placeholder can be valid in without extra libraries; the worker prompt
# covers the rest.
CHECKPOINT_EXTS = (".zip", ".md", ".txt", ".csv", ".json")
CHECKPOINT_PATH = re.compile(
    r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:zip|md|txt|csv|json))(?![\w-])",
    re.I,
)

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. \
Use read_image to look at any drawing, plan, or figure the task points to, and use the task's MCP tools (mcp_find, \
mcp_call) to read documents and spreadsheets the task provides. If mcp_find replies "no MCP tool matches that query", \
the task has no MCP tool for that job: do NOT keep searching with other queries; inspect the files directly with \
bash and Python instead. Then reply with the plan: each deliverable with its \
exact path and format, what it must contain, the data and method to use, and how to check it."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. A plan for the task follows it; use it, and correct it where the files \
show it is wrong. Deliverable first: before deep analysis, make sure a structurally valid preliminary version of \
each deliverable exists at its exact path (the harness may already have placed a placeholder there; for formats it \
cannot placeholder, such as docx/xlsx/pdf, create a valid skeleton with the right libraries as your first action), \
then overwrite it as your numbers firm up, so an interruption never leaves no deliverable at all. Compute with \
code, not by hand, and recompute every number you write before you deliver it. \
Read drawings with read_image, read documents and spreadsheets through the task's MCP tools (mcp_find, mcp_call), \
and write each deliverable exactly where and in the format the task asks, then open it again to check it. If \
mcp_find replies "no MCP tool matches that query" for a query, the task has no MCP tool for that job: do NOT keep \
searching with other queries; do the job directly with bash and Python instead (python-docx, openpyxl, ezdxf, \
pandas and similar libraries are available). When you \
are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key results."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}), look at \
drawings with read_image, and read documents and spreadsheets through the task's MCP tools (mcp_find, mcp_call) to \
check them against the task: the path, the format, every part the task asks for, and the key numbers, recomputed. If \
mcp_find replies "no MCP tool matches that query", the task has no MCP tool for that job: do NOT keep searching with \
other queries; open the files directly with bash and Python instead. Do \
not create or change any file. If everything holds, reply with the single word PASS and nothing else. Otherwise reply \
with a numbered list of the gaps, each specific enough to fix."""

MCP_CATALOG = """
The task also offers its own tools through MCP servers, listed below by
server. Call mcp_find to see a tool's parameters, then mcp_call to run it.
Use these tools to read and write the task's documents, spreadsheets, email,
and CAD data; prefer them over guessing a file's contents from its name.
{mcp}
"""


def tool(fname, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    fname: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": fname,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "read_image",
        "Read an image file (drawing, plan, figure, scan) and show it to"
        " you. Use it for any drawing or figure the task points to.",
        path="string",
    ),
]
READ_ONLY = [t for t in TOOLS if t["function"]["name"] in ("bash", "read_file", "read_image")]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Find MCP tools matching a query and show their parameters.",
        query="string",
    ),
    tool(
        "mcp_call",
        "Call one MCP tool by its full name (server.tool) with arguments"
        " as a JSON object string.",
        name="string",
        arguments="string",
    ),
]


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="ple-harness")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def image_parts(data, path):
  """Downscales image bytes and returns OpenAI content parts for them.

  Args:
    data: Raw image bytes read from the task container.
    path: The image's path, shown to the model as a caption.

  Returns:
    A list of content parts (a text caption plus an image_url part), or a
    single-element list with an error string when the bytes are not an image.
  """
  try:
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((IMAGE_MAX_DIM, IMAGE_MAX_DIM))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    blob = buf.getvalue()
    if len(blob) > IMAGE_MAX_BYTES:
      buf = io.BytesIO()
      img.save(buf, format="JPEG", quality=60)
      blob = buf.getvalue()
    b64 = base64.b64encode(blob).decode()
    return [
        {"type": "text", "text": f"Image: {path} ({img.width}x{img.height})"},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        },
    ]
  except Exception as exc:  # noqa: BLE001 - report any image failure as text
    return [{"type": "text", "text": f"error: could not read image {path}: {exc}"}]


async def run_tool(session, mcp, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model. Image results come back as
  content parts instead of a plain string.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    mcp: Dict mapping full MCP tool names (`server.tool`) to
      `(MCPServer, tool)` pairs.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output (a string), or a list of content parts for an
    image result.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "read_image":
      if VISION_DISABLED:
        return (
            "error: this endpoint rejected vision input earlier, so"
            f" {args['path']} cannot be shown. Work caption-only:"
            " extract text/data from the file with bash/Python (OCR,"
            " pdf text, CAD entities) instead of viewing it."
        )
      data = await session.read_file(args["path"])
      return image_parts(data, args["path"])
    if name == "mcp_find":
      query = str(args.get("query", "")).lower()
      scored = []
      for full, (_, t) in mcp.items():
        hay = f"{full} {t.get('description', '')}".lower()
        score = sum(1 for w in query.split() if w and w in hay)
        scored.append((score, full, t))
      scored.sort(key=lambda x: -x[0])
      out = []
      for _, full, t in scored[:MCP_FIND_LIMIT]:
        out.append(
            f"{full}: {t.get('description', '')}\n"
            f"  parameters: {json.dumps(t.get('inputSchema', {}))[:2000]}"
        )
      return "\n\n".join(out) if out else "no MCP tool matches that query"
    if name == "mcp_call":
      full = str(args.get("name", ""))
      if full not in mcp:
        return f"error: no MCP tool named {full}; use mcp_find first"
      server, t = mcp[full]
      call_args = args.get("arguments", "{}")
      if isinstance(call_args, str):
        call_args = json.loads(call_args or "{}")
      return clip(await server.call(t["name"], call_args))
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). Errors are logged
  rather than added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  if status == 400:
    # A text-only endpoint rejects image_url parts with 400, which the
    # retry classification otherwise treats as fatal. Degrade once:
    # strip the images, remember not to send more, and retry caption-only.
    stripped = strip_images(messages)
    if stripped:
      global VISION_DISABLED
      VISION_DISABLED = True
      await session.log(
          f"endpoint rejected vision input; stripped {stripped} image"
          " part(s), continuing caption-only"
      )
      return True
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = []
  for n, m in enumerate(messages):
    if m["role"] != "tool":
      continue
    content = m["content"]
    text = content if isinstance(content, str) else "".join(
        p.get("text", "") for p in content if isinstance(p, dict)
    )
    if len(text) > 2 * CUT_KEEP:
      long.append(n)
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    content = messages[n]["content"]
    if isinstance(content, str):
      messages[n]["content"] = (
          content[:CUT_KEEP]
          + "\n[... cut to save context; run the tool again if needed]"
      )
    else:
      # keep image parts; shorten only the text parts
      for p in content:
        if isinstance(p, dict) and p.get("type") == "text":
          p["text"] = (
              p["text"][:CUT_KEEP]
              + "\n[... cut to save context; run the tool again if needed]"
          )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def estimate_tokens(messages):
  """Roughly estimates a request's token count from its text length.

  Args:
    messages: Conversation in OpenAI chat format.

  Returns:
    Estimated tokens (characters / 4, plus a flat charge per image part).
  """
  chars = 0
  images = 0
  for m in messages:
    content = m.get("content")
    if isinstance(content, str):
      chars += len(content)
    elif isinstance(content, list):
      for p in content:
        if not isinstance(p, dict):
          continue
        if p.get("type") == "image_url":
          images += 1
        else:
          chars += len(str(p.get("text", "")))
    for call in m.get("tool_calls") or []:
      chars += len(json.dumps(call))
  return chars // 4 + images * 1600


async def enforce_request_budget(session, messages):
  """Trims oldest tool results until the request fits the token budget.

  Args:
    session: Active `taskbridge.Session`, for logging.
    messages: Conversation, shortened in place when over budget.

  Returns:
    Estimated tokens after trimming.
  """
  est = estimate_tokens(messages)
  while est > REQUEST_TOKEN_BUDGET:
    if not await shorten(session, messages):
      break
    est = estimate_tokens(messages)
  return est


def strip_images(messages):
  """Replaces image parts with a caption note, in place.

  Used once when the endpoint rejects vision input with HTTP 400, so the
  retry carries the same conversation minus the images.

  Args:
    messages: Conversation in OpenAI chat format.

  Returns:
    How many image parts were stripped.
  """
  stripped = 0
  for m in messages:
    content = m.get("content")
    if not isinstance(content, list):
      continue
    kept = []
    for p in content:
      if isinstance(p, dict) and p.get("type") == "image_url":
        stripped += 1
        kept.append({
            "type": "text",
            "text": (
                "[image omitted: this endpoint rejected vision input;"
                " work from the filename, extracted text, or OCR via"
                " bash instead]"
            ),
        })
      else:
        kept.append(p)
    m["content"] = kept
  return stripped


def placeholder_bytes(path):
  """Builds a structurally valid preliminary deliverable for `path`.

  Args:
    path: Deliverable path; its extension picks the format.

  Returns:
    Bytes for a valid empty zip (with a README), or skeleton text/JSON/CSV.
  """
  note = (
      "Preliminary checkpoint placeholder created by the harness before"
      " analysis. The worker overwrites this file with the real"
      " deliverable; if it survives, the run was interrupted.\n"
  )
  lower = path.lower()
  if lower.endswith(".zip"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
      zf.writestr("README.txt", note)
    return buf.getvalue()
  if lower.endswith(".json"):
    return json.dumps({"status": "preliminary checkpoint", "note": note})
  if lower.endswith(".csv"):
    return "status,note\npreliminary checkpoint," + note.replace("\n", " ")
  if lower.endswith(".md"):
    return "# Preliminary checkpoint\n\n" + note
  return note


async def checkpoint_deliverables(session, plan):
  """Creates placeholders at deliverable paths the plan names.

  Only paths that do not exist yet are written, so task input files the
  plan mentions are never touched. Failures are logged, never fatal.

  Args:
    session: Active `taskbridge.Session`.
    plan: The planner's plan text.

  Returns:
    List of paths where a placeholder was created.
  """
  created = []
  seen = set()
  for match in CHECKPOINT_PATH.finditer(plan or ""):
    path = match.group(1)
    if path in seen or ".." in path.split("/"):
      continue
    seen.add(path)
    if len(created) >= 6:
      break
    try:
      await session.read_file(path)
      continue  # exists already: an input file or a real deliverable
    except Exception:  # noqa: BLE001 - missing/unreadable: checkpoint it
      pass
    try:
      await session.write_file(path, placeholder_bytes(path))
      created.append(path)
    except Exception as exc:  # noqa: BLE001 - checkpointing is best-effort
      await session.log(f"checkpoint failed for {path}: {exc}")
  if created:
    await session.log(f"deliverable checkpoints created: {created}")
  return created


def conversation(system, session, prompt, mcp_section=""):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.
    mcp_section: Extra system-prompt text describing the task's MCP tools.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {
          "role": "system",
          "content": system.format(workdir=session.workdir) + mcp_section,
      },
      {"role": "user", "content": prompt},
  ]


async def connect_mcp(session):
  """Connects to the task's MCP servers and returns their tools.

  Args:
    session: Active `taskbridge.Session` connected to the task container.

  Returns:
    A tuple of (mcp dict, system-prompt section). The dict maps full tool
    names (`server.tool`) to `(MCPServer, tool)` pairs. The section is empty
    when the task offers no MCP servers.
  """
  mcp = {}
  lines = []
  for spec in session.mcp_servers:
    server = MCPServer(session, spec)
    try:
      await server.start()
    except Exception as exc:  # noqa: BLE001 - a dead MCP server is not fatal
      await session.log(f"MCP server {server.name} unavailable: {exc}")
      continue
    await session.log(f"MCP server {server.name}: {len(server.tools)} tools")
    for t in server.tools:
      full = f"{server.name}.{t['name']}"
      if full in mcp:
        full = f"{server.name}.{t['name']}-{len(mcp)}"
      mcp[full] = (server, t)
      lines.append(f"- {full}: {t.get('description', '')}")
  if not mcp:
    return mcp, ""
  section = MCP_CATALOG.format(mcp="\n".join(lines))
  return mcp, section


async def agent(session, mcp, messages, tools, until, final=False):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response.

  Args:
    session: Active `taskbridge.Session` for the task.
    mcp: Dict mapping full MCP tool names to `(MCPServer, tool)` pairs.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    await enforce_request_budget(session, messages)
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, mcp, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      tail = (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )
      last = messages[-1]["content"]
      if isinstance(last, str):
        messages[-1]["content"] = last + tail
      elif isinstance(last, list):
        for p in last:
          if isinstance(p, dict) and p.get("type") == "text":
            p["text"] = p["text"] + tail
            break


async def solve(session):
  """Executes the planner, worker, and verifier loop for `session`.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total task time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  mcp, mcp_section = await connect_mcp(session)
  # Only offer mcp_find/mcp_call when the task actually provides MCP
  # servers. Offering them with an empty catalog makes weaker models loop
  # searching for tools that do not exist instead of using bash/Python.
  mcp_tools = MCP_TOOLS if mcp else []
  task = session.instruction
  plan = await agent(
      session,
      mcp,
      conversation(PLANNER, session, task, mcp_section),
      READ_ONLY + mcp_tools,
      until(1 - PLAN_SHARE),
  )
  await session.log(f"plan: {plan[:1000]}")
  # Deliverable-first: a preliminary package at each planned deliverable
  # path before analysis starts, so quota/429/restart failures degrade to
  # a partial deliverable instead of scoring the same as doing nothing.
  await checkpoint_deliverables(session, plan)
  work = conversation(
      WORKER, session, f"{task}\n\n## Plan\n{plan}", mcp_section
  )
  summary = await agent(
      session, mcp, work, TOOLS + mcp_tools, until(CHECK_SHARE), final=True
  )
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(CHECK_SHARE / 2)):
      break
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
        f" summary\n{summary}"
    )
    verdict = await agent(
        session,
        mcp,
        conversation(VERIFIER, session, review, mcp_section),
        READ_ONLY + mcp_tools,
        until(CHECK_SHARE / 2),
    )
    await session.log(f"verifier: {verdict[:1000]}")
    # PASS alone in any letter case (Markdown emphasis and a full stop aside),
    # or an empty reply, names no gaps
    if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not time_for(
        WRAP_UP_SEC
    ):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(session, mcp, work, TOOLS + mcp_tools, WRAP_UP_SEC, final=True)
        or summary
    )
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
