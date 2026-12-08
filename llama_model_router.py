#!/usr/bin/env python3
"""Switch the small model between the fast and the big-model (Strata) profiles.

Two llama.cpp profiles run the SAME small model (Nemotron-3.5-Bolt-E4B):
  fast     = whole model on the RTX 3090 (llama-server-zeta.service)
  companion = whole model on the RTX 3060 (llama-server-zeta-3060.service)
Both bind port 8030, so /small/, /infill and /v1/completions answer identically
in either mode; only the speed differs.

Policy:
- Fast profile (default): small model on the RTX 3090 only; the Strata server is
  up on 8080 with its model unloaded (started lazily, "idle_unload_s" frees it).
- Local-first: when the big model is loaded and no other chat is running, a chat
  request on 8013 stops the fast profile, starts the 3060 companion, loads (or
  wakes) the Strata model, then forwards the request.
- Cloud overflow (enabled when DEEPSEEK_API_KEY is set): a chat request goes to
  the DeepSeek API instead when the local model cannot serve it right away -
  another request is already running (Strata serves one at a time), a profile
  switch is in progress, or the model is idle-unloaded/cold. The local model is
  warmed in the background either way, so the next request lands locally.
- When Strata has idle-slept and no big request came for 30 minutes the
  router restores the fast 3090-only profile. The Strata HTTP server stays
  up (model unloaded) so the next big request is a warm reload.
- /small/... always answers from the small model: no profile switch, no cloud.
- /infill and /v1/completions are always served by the small model (Strata is
  chat-only: /v1/chat/completions and /v1/messages). They are relayed through
  the 8031 capture proxy because this model has no FIM tokens: the proxy turns
  them into a chat turn and logs the pair for training.
- Every POST that reaches the router is appended as one JSON line to
  ROUTER_LOG_DIR/requests-YYYY-MM-DD.jsonl (default /media/user/sde1/conversationsLLM).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import router_dashboard
from router_pricing import annotateCost
HOST = "127.0.0.1"          # upstream connections (8030 / 8080)
BIND_HOST = "0.0.0.0"      # listen on all interfaces (LAN clients from the notebook)
LISTEN_PORT = 8013
FAST_PORT = 8030
BIG_PORT = 8080
# /infill and /v1/completions are relayed through the capture proxy: the small
# model has no FIM tokens, so the proxy rewrites them into a chat turn (and logs
# the pair for training). See ~/Desktop/zeta-proxy/zeta_proxy.py.
FIM_PORT = 8031
# /small/... is an alias of /qwen4 since qwen4 replaced the small model: callers
# that only know the small endpoint get the same model without a code change.
SMALL_PREFIX = "/small"
FAST_UNIT = "llama-server-zeta.service"
SHARED_UNIT = "llama-server-zeta-3060.service"   # same small model on the RTX 3060 while Strata runs
BIG_UNIT = "strata-iq3s.service"                 # Strata server (model loaded on demand)
# qwen4 on Strata: the secondary chat model and the /infill backend. It runs on
# one card at a time, and each placement has its own unit and port so a stale
# engine on the wrong card can never answer for the other.
QWEN4_BIG_UNIT = "strata-qwen4-3090.service"
QWEN4_SMALL_UNIT = "strata-qwen4-3060.service"
# /qwen4/... names qwen4 explicitly; /small is kept as its alias.
QWEN4_PREFIX = "/qwen4"
SYSTEMCTL = "/usr/bin/systemctl"

HOP = {
    "host", "connection", "keep-alive", "transfer-encoding", "upgrade",
    "proxy-connection", "te", "trailer", "content-length", "accept-encoding",
    "x-router-tag", "x-router-meta",
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


# DeepSeek cloud overflow (only active when a key is present).
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_HOST = "api.deepseek.com"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash").strip()
DEEPSEEK_EFFORT = os.environ.get("DEEPSEEK_REASONING_EFFORT", "max").strip()
# OpenRouter endpoints (/hy4/api/..., /glm5.3/api/...): forced cloud, never a local
# fallback. Maps a router path prefix to the OpenRouter model id it serves.
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_HOST = "openrouter.ai"
OPENROUTER_ROUTES = {
    "/hy4/api": "tencent/hy4-flash",
    "/glm5.3/api": "z-ai/glm-5.3-flash",
}
MAX_LOCAL_INFLIGHT = max(1, _env_int("MAX_LOCAL_INFLIGHT", 1))
LOCAL_WAIT_S = max(0.0, _env_float("LOCAL_WAIT_S", 0.0))
# idle time before the router restores the fast small-model profile after the
# big model slept; manual load/unload resets this timer
IDLE_UNLOAD_S = max(60, _env_int("ROUTER_IDLE_UNLOAD_S", 1800))
# qwen4 runs on one card at a time: 1301 is the 3090 placement (16 GB budget),
# 1302 the 3060 one (automatic budget). Separate ports keep a stale engine on the
# wrong card from answering for the other.
QWEN4_MODEL = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b").strip()
QWEN4_BIG_PORT = _env_int("QWEN4_BIG_PORT", 1301)
QWEN4_SMALL_PORT = _env_int("QWEN4_SMALL_PORT", 1302)
# Strata has no FIM tokens, so /infill is answered by rewriting the request into
# the chat shape that measured best on qwen4 (0.65 s median, 15% exact). The
# empty assistant turn is what turns a chat answer into an insertion. Asking for
# a fence is the only wording that kept qwen4 from narrating its plan into the
# editor: a missing fence means the model talked instead of answering.
INFILL_SYSTEM = (
    "You are a code completion engine. Fill the gap at the <CURSOR> marker and "
    "reply with exactly one fenced code block holding only the code to insert. "
    "Never repeat text that already appears before or after the cursor. If "
    "nothing belongs there, reply with an empty fenced block. Never explain."
)
INFILL_PREFIX_CHARS = max(200, _env_int("ROUTER_INFILL_PREFIX_CHARS", 2500))
INFILL_SUFFIX_CHARS = max(200, _env_int("ROUTER_INFILL_SUFFIX_CHARS", 1200))
INFILL_MAX_TOKENS = max(16, _env_int("ROUTER_INFILL_MAX_TOKENS", 160))
# Ornith answers FIM in ~0.9 s median; past this it is not a keystroke any more
INFILL_ORNITH_TIMEOUT_S = max(2.0, _env_float("ROUTER_INFILL_ORNITH_TIMEOUT_S", 8.0))
ORNITH_MODEL = os.environ.get("ORNITH_MODEL", "ornith-1.5-9b").strip()
# off by default: reasoning in a keystroke path costs seconds and buys nothing on
# a completion. The switch exists so the same code path can be measured with it on.
INFILL_THINKING = os.environ.get("ROUTER_INFILL_THINKING", "0").strip().lower() in {"1", "true", "yes"}
# an editor retries a keystroke, it never wants a queued completion
INFILL_WAIT_S = max(0.0, _env_float("ROUTER_INFILL_WAIT_S", 5.0))
# in-flight requests left alone before a local shutdown unloads and stops units
LOCAL_DRAIN_S = max(0.0, _env_float("ROUTER_LOCAL_DRAIN_S", 20.0))
# Chat answers get at least this many completion tokens: with thinking enabled the
# reasoning is billed and capped through max_tokens, so a small client budget can
# be spent entirely on reasoning and return empty content.
MIN_MAX_TOKENS = max(0, _env_int("MIN_MAX_TOKENS", 16384))
# Reasoning reaches the chat UI as one block per paragraph (or per this many
# characters) so the thought reads as a few sections instead of one wall of text.
# A paragraph shorter than REASONING_MIN_BLOCK waits for the next break: thinking
# traces have many one-line paragraphs that would each be a tiny "Thought" chip.
REASONING_BLOCK_CHARS = max(200, _env_int("REASONING_BLOCK_CHARS", 1200))
REASONING_MIN_BLOCK = max(80, _env_int("REASONING_MIN_BLOCK", 300))

# On-disk request log: one JSON object per line, one file per day.
LOG_DIR = os.environ.get("ROUTER_LOG_DIR", "/media/user/sde1/conversationsLLM")
LOG_FALLBACK_DIR = os.path.expanduser("~/Desktop/fimTester/logs")
LOG_MAX_BYTES = max(4096, _env_int("ROUTER_LOG_MAX_BYTES", 8 * 1024 * 1024))
LOG_SKIP_INFILL = os.environ.get("ROUTER_LOG_SKIP_INFILL", "0").strip().lower() in {"1", "true", "yes"}

# Loop guard: a client tool that answers a bad request with a clamped result can never
# satisfy the model, so the model re-issues the same call until the context fills. off =
# pass through, dry = log what it would do, on = append the corrective turn.
TOOL_GUARD = os.environ.get("ROUTER_TOOL_GUARD", "off").strip().lower()
TOOL_GUARD_RUNS = max(2, int(os.environ.get("ROUTER_TOOL_GUARD_RUNS", "3")))
# only count lines of files small enough to be a source file, not a stray huge log
TOOL_GUARD_MAX_BYTES = 20 * 2 ** 20
LOG_RAW_SSE = os.environ.get("ROUTER_LOG_RAW_SSE", "0").strip().lower() in {"1", "true", "yes"}
# /dashboard is served only to loopback clients unless this is set, because the
# router listens on 0.0.0.0 for LAN clients.
DASHBOARD_OPEN = os.environ.get("ROUTER_DASHBOARD_OPEN", "0").strip().lower() in {"1", "true", "yes"}
# Dashboard-editable config: OpenRouter model list and the selected overflow model.
CONTROL_PATH = os.path.expanduser("~/.config/llama-router/router_models.json")
LOG_LOCK = threading.Lock()


def load_control_config() -> dict[str, Any]:
    """Read the dashboard-editable model config; fall back to DeepSeek overflow."""
    try:
        with open(CONTROL_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            data.setdefault("overflow", {"provider": "deepseek", "model": DEEPSEEK_MODEL})
            data.setdefault("openrouter", [])
            data.setdefault("local", True)
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"overflow": {"provider": "deepseek", "model": DEEPSEEK_MODEL},
            "openrouter": [], "local": True}


def local_enabled() -> bool:
    """Whether the router may start or stop the local model units.

    The dashboard toggle stores this in the control config so it survives a
    restart; ROUTER_NO_LOCAL is the older drop-in that means the same thing and
    cannot be flipped at runtime.
    """
    if os.environ.get("ROUTER_NO_LOCAL"):
        return False
    return bool(load_control_config().get("local", True))


def save_control_config(data: dict[str, Any]) -> None:
    """Atomically replace the model config so a reader never sees a partial file."""
    os.makedirs(os.path.dirname(CONTROL_PATH), exist_ok=True)
    tmp = CONTROL_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, CONTROL_PATH)


def dynamic_openrouter_routes() -> list[tuple[str, str]]:
    """(path prefix, model id) from the dashboard config URLs.

    A URL like http://localhost:8013/luna/api/floor/v1/chat/completions
    registers /luna/api/floor -> openai/gpt-6-luna:floor. Longest prefixes
    first so /x/api/floor wins over /x/api.
    """
    reserved = {"/ds", "/small", "/dashboard", "/hy4/api", "/glm5.3/api"}
    routes: list[tuple[str, str]] = []
    for entry in load_control_config().get("openrouter", []):
        name = str(entry.get("name") or "")
        url = str(entry.get("url") or "")
        if not name or not url:
            continue
        path = urlparse(url).path
        for suffix in ("/v1/chat/completions", "/v1/completions", "/infill"):
            if path.endswith(suffix):
                prefix = path[: -len(suffix)]
                if prefix and prefix not in reserved:
                    routes.append((prefix, name))
                break
    routes.sort(key=lambda item: -len(item[0]))
    return routes


def parse_json(body: bytes) -> Any:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def infill_messages(prefix: str, suffix: str) -> list[dict[str, str]]:
    """The fixed chat turn that makes a chat-only model answer like a FIM one."""
    return [
        {"role": "system", "content": INFILL_SYSTEM},
        {"role": "user", "content": prefix[-INFILL_PREFIX_CHARS:] + "<CURSOR>"
                                   + suffix[:INFILL_SUFFIX_CHARS]},
        {"role": "assistant", "content": ""},
    ]


def infill_payload(request: Any) -> dict[str, Any]:
    """Rewrite a llama.cpp /infill or /v1/completions body into a chat request.

    llama.vscode splits the text before the cursor in two: input_prefix holds the
    finished lines, prompt holds the line being typed. Reading only input_prefix
    hides what the user is writing, so the model is asked to complete an empty
    line and answers with prose.
    """
    payload = request if isinstance(request, dict) else {}
    prefix = payload.get("input_prefix")
    if prefix is None:
        prefix = payload.get("prompt") or ""
    else:
        prefix = str(prefix) + str(payload.get("prompt") or "")
    suffix = payload.get("input_suffix")
    if suffix is None:
        suffix = payload.get("suffix") or ""
    wanted = payload.get("n_predict") or payload.get("max_tokens") or INFILL_MAX_TOKENS
    if not isinstance(wanted, int) or wanted <= 0:
        wanted = INFILL_MAX_TOKENS
    temperature = payload.get("temperature")
    return {
        "model": QWEN4_MODEL,
        "messages": infill_messages(str(prefix), str(suffix)),
        "max_tokens": max(16, min(wanted, INFILL_MAX_TOKENS)),
        "temperature": 0 if temperature is None else temperature,
        # a thinking block means the model missed the task: stop before it costs
        # the whole budget, the extractor then returns nothing to insert
        "stop": ["<think>"],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": INFILL_THINKING},
    }


def strip_fence(text: str) -> str:
    """Drop a markdown fence the model added anyway, keeping the code as typed."""
    lines = text.strip("\n").splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].lstrip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def stripThinking(text: str) -> str:
    """Drop a reasoning block so the parser only sees the answer.

    With thinking on, the engine usually moves the block into reasoning_content,
    but it can also leave it inline or echo the closing tag, and a fence written
    inside that block is not the completion. Everything before the last closing
    tag is therefore discarded, and an unterminated block means nothing to insert.
    """
    lowered = text.lower()
    end = lowered.rfind("</think>")
    if end >= 0:
        return text[end + len("</think>"):].strip()
    if "<think>" in lowered:
        return ""
    return text


def extractCode(text: str, suffix: str) -> str:
    """The code inside the fenced block, or nothing when the model narrated.

    A chat model answers in prose when it has no idea what to write, and prose
    inserted into the editor is worse than no completion at all. Anything without
    a fence is therefore dropped, and a trailing echo of the suffix is trimmed so
    the insertion does not duplicate the text that already follows the cursor.
    """
    match = re.search(r"```[A-Za-z0-9_+-]*[ \t]*\n?(.*?)(?:```|$)", stripThinking(text), re.S)
    if not match:
        return ""
    code = strip_fence(match.group(1).strip("\n"))
    for size in range(min(len(suffix), len(code)), 0, -1):
        if code.endswith(suffix[:size]):
            code = code[:-size]
            break
    lines = [line for line in code.strip().splitlines()]
    if not lines or all(line.lstrip().startswith("#") for line in lines):
        return ""
    return code


def reasoning_only_chunk(line: bytes) -> dict[str, Any] | None:
    """Parsed SSE chunk when it carries reasoning and no answer/tool call."""
    text = line.strip()
    if not text.startswith(b"data:"):
        return None
    try:
        obj = json.loads(text[5:])
        delta = ((obj.get("choices") or [{}])[0].get("delta")) or {}
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError, IndexError, TypeError):
        return None
    if not (delta.get("reasoning_content") or delta.get("reasoning")) \
            or delta.get("content") or delta.get("tool_calls"):
        return None
    return obj


def _capped(value: Any) -> tuple[Any, bool]:
    if value is None:
        return None, False
    try:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(value)
    encoded = text.encode("utf-8", "ignore")
    if len(encoded) <= LOG_MAX_BYTES:
        return value, False
    return encoded[:LOG_MAX_BYTES].decode("utf-8", "ignore") + "\n...[truncated]", True


def raise_token_budget(body: bytes, for_cloud: bool) -> tuple[bytes, dict[str, Any] | None]:
    """Lift a too-small response budget so thinking models can still answer.

    Returns the possibly rewritten body and a note describing the change.
    """
    if MIN_MAX_TOKENS <= 0:
        return body, None
    payload = parse_json(body)
    if not isinstance(payload, dict):
        return body, None
    if "max_tokens" in payload:
        key = "max_tokens"
    elif "max_completion_tokens" in payload:
        key = "max_completion_tokens"
    else:
        key = "max_tokens"
    current = payload.get(key)
    if isinstance(current, bool) or not isinstance(current, int):
        current = None
    if current is None and not for_cloud:
        # local servers pick their own generous default
        return body, None
    if current is not None and current >= MIN_MAX_TOKENS:
        return body, None
    payload[key] = MIN_MAX_TOKENS
    note = {"field": key, "from": current, "to": MIN_MAX_TOKENS}
    return json.dumps(payload).encode("utf-8"), note


def enable_thinking(body: bytes) -> tuple[bytes, dict[str, Any] | None]:
    """Turn the chat template's reasoning mode on unless the client set it."""
    payload = parse_json(body)
    if not isinstance(payload, dict):
        return body, None
    kwargs = payload.get("chat_template_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {}
        payload["chat_template_kwargs"] = kwargs
    if "enable_thinking" in kwargs:
        return body, None
    kwargs["enable_thinking"] = True
    return json.dumps(payload).encode("utf-8"), {"enable_thinking": True}


def setLoraScale(body: bytes, scale: float) -> bytes:
    """Pin the adapter scale for one request.

    The 8030 server loads the FIM adapter for the whole process, so chat would
    run through it too. A request that lists `lora` overrides the server default
    for itself only and the next request returns to the default; adapters left
    out of the list are disabled.
    """
    payload = parse_json(body)
    if not isinstance(payload, dict):
        return body
    payload["lora"] = [{"id": 0, "scale": scale}]
    return json.dumps(payload).encode("utf-8")


def forceModel(body: bytes, model: str) -> bytes:
    """Pin the model id: an engine refuses a request that names another model."""
    payload = parse_json(body)
    if not isinstance(payload, dict) or payload.get("model") == model:
        return body
    payload["model"] = model
    return json.dumps(payload).encode("utf-8")


def mergePromptLine(body: bytes, request_obj: Any) -> bytes:
    """Fold the typed line into input_prefix for the 8031 proxy.

    llama.vscode splits the text before the cursor into input_prefix (finished
    lines) and prompt (the line being typed). The proxy reads only input_prefix,
    so without this Ornith is asked to complete an empty line.
    """
    if not isinstance(request_obj, dict):
        return body
    prompt = request_obj.get("prompt")
    if not prompt:
        return body
    merged = dict(request_obj)
    merged["input_prefix"] = str(merged.get("input_prefix") or "") + str(prompt)
    merged["prompt"] = ""
    return json.dumps(merged).encode("utf-8")


def infillUsage(raw: bytes) -> bytes:
    """Add the usage block that llama.cpp /infill omits.

    The reply carries tokens_evaluated and tokens_predicted instead, so without
    this the dashboard row for an Ornith completion shows zero input, zero output
    and no tps, even though the answer was served.
    """
    payload = parse_json(raw)
    if not isinstance(payload, dict) or payload.get("usage"):
        return raw
    prompt = payload.get("tokens_evaluated")
    output = payload.get("tokens_predicted")
    if not isinstance(prompt, int) and not isinstance(output, int):
        return raw
    payload["usage"] = {"prompt_tokens": int(prompt or 0),
                        "completion_tokens": int(output or 0),
                        "total_tokens": int(prompt or 0) + int(output or 0)}
    return json.dumps(payload).encode("utf-8")


def callSignature(call: dict) -> tuple[str, str]:
    """(tool name, canonical arguments) so two calls compare equal only when identical."""
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    try:
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        canonical = repr(args)
    return str(fn.get("name")), canonical


def repeatedToolRun(messages: list) -> tuple[int, dict | None]:
    """Length of the trailing run of assistant turns issuing one identical tool call.

    Tool results sit between those turns and are skipped, because they are what the call
    produced rather than a new decision by the model.
    """
    run, previous, current = 0, None, None
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not calls or not isinstance(calls[0], dict):
            continue
        signature = callSignature(calls[0])
        if signature == previous:
            run += 1
        else:
            run, previous, current = 1, signature, calls[0]
    return run, current


def toolArguments(call: dict) -> dict:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return {}
    return args if isinstance(args, dict) else {}


def fileHint(call: dict) -> tuple[str, bool] | None:
    """Explain a file-range call that cannot succeed, so the nudge is actionable.

    VS Code's read_file clamps an out-of-range startLine to the last line instead of
    failing, which is what traps the model: it cannot tell a wrong range from a short
    file. Giving it the real line count is the piece of information the tool withholds.
    """
    args = toolArguments(call)
    path = next((args[name] for name in ("filePath", "file_path", "path")
                 if isinstance(args.get(name), str)), None)
    if not path:
        return None
    if not os.path.isfile(path):
        return f"{path} does not exist", True
    try:
        if os.path.getsize(path) > TOOL_GUARD_MAX_BYTES:
            return None
        with open(path, "rb") as handle:
            lines = sum(1 for _ in handle)
    except OSError:
        return None
    wanted = next((args[name] for name in ("startLine", "start_line")
                   if isinstance(args.get(name), int)), None)
    if wanted is not None and wanted > lines:
        # provably impossible, so the result can be replaced without losing anything
        return (f"{os.path.basename(path)} has only {lines} lines, so startLine "
                f"{wanted} is out of range"), True
    return f"{os.path.basename(path)} has {lines} lines", False


def breakToolLoop(body: bytes) -> tuple[bytes, dict[str, Any] | None]:
    """Append one corrective turn when the model has issued the same tool call repeatedly.

    A client tool that answers a bad request with a silently clamped result can never
    satisfy the model, so the model retries forever; nothing downstream of the router can
    be changed, and the model cannot see that its request was impossible. Naming the
    repetition and the real reason is the only lever available here. Appended as a user
    turn because every chat template renders that, whereas a synthetic tool message needs
    a matching tool_call_id that may already be spent.
    """
    if TOOL_GUARD == "off":
        return body, None
    payload = parse_json(body)
    if not isinstance(payload, dict):
        return body, None
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) < TOOL_GUARD_RUNS:
        return body, None
    run, call = repeatedToolRun(messages)
    if call is None or run < TOOL_GUARD_RUNS:
        return body, None
    # a turn that produced an answer instead of another call already broke the loop;
    # correcting it again would only add noise to an ordinary follow-up question
    lastAssistant = next((m for m in reversed(messages)
                          if isinstance(m, dict) and m.get("role") == "assistant"), None)
    if not lastAssistant or not lastAssistant.get("tool_calls"):
        return body, None

    name = callSignature(call)[0]
    found = fileHint(call)
    hint, blocked = found if found else (None, False)
    text = (f"[tool guard] Your last {run} turns called {name} with identical arguments and "
            f"got identical results back. Repeating it cannot produce a different answer.")
    if hint:
        text += f" {hint[0].upper()}{hint[1:]}."
    text += (" Change the arguments (for example drop the line range and read the whole "
             "file) or answer from the information you already have.")
    note = {"tool": name, "runs": run, "hint": hint, "mode": TOOL_GUARD}
    if TOOL_GUARD == "dry":
        return body, {"triggered": False, "dry_run": note}
    patched = dict(payload)
    messages = list(messages)
    # the strongest correction is to answer the call the way the tool should have: an
    # appended aside is easy for the model to talk past, a changed tool result is not.
    # Only the newest result is rewritten, and only when the call is provably impossible:
    # rewriting the whole run was measured and made things worse, because forty identical
    # error strings are as regular a pattern as forty identical fragments.
    replaced = 0
    if blocked:
        errorText = f"error: {hint}. Repeating this call will return this error again."
        # Only the newest result is rewritten. Rewriting the whole run was measured and
        # made things worse: forty identical error strings are as regular a pattern as
        # forty identical fragments, and the model copied them just as faithfully.
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, dict) and message.get("role") == "tool":
                messages[index] = dict(message, content=errorText)
                replaced = 1
                break
    if not replaced:
        messages.append({"role": "user", "content": text})
    patched["messages"] = messages
    return json.dumps(patched).encode("utf-8"), {"triggered": True, "replaced": replaced, **note}


def log_directory() -> str:
    """Prefer the external drive; never create it when the drive is unmounted."""
    if os.path.isdir(LOG_DIR) and os.access(LOG_DIR, os.W_OK):
        return LOG_DIR
    parent = os.path.dirname(LOG_DIR.rstrip("/"))
    if parent and os.path.isdir(parent):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            if os.access(LOG_DIR, os.W_OK):
                return LOG_DIR
        except OSError:
            pass
    os.makedirs(LOG_FALLBACK_DIR, exist_ok=True)
    return LOG_FALLBACK_DIR


def write_log(record: dict[str, Any]) -> None:
    if LOG_SKIP_INFILL and record.get("path") == "/infill":
        return
    try:
        stamp = datetime.now().astimezone()
        record.setdefault("ts", stamp.isoformat(timespec="milliseconds"))
        try:
            annotateCost(record)
        except Exception as error:
            print(f"llama-router: cost annotation failed: {error}", file=sys.stderr, flush=True)
        directory = log_directory()
        name = f"requests-{stamp:%Y-%m-%d}.jsonl"
        line = json.dumps(record, ensure_ascii=False)
        with LOG_LOCK:
            with open(os.path.join(directory, name), "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            try:
                router_dashboard.appendMetrics(directory, record)
            except Exception as error:
                print(f"llama-router: metrics index failed: {error}", file=sys.stderr, flush=True)
    except Exception as error:
        print(f"llama-router: request log write failed: {error}", file=sys.stderr, flush=True)


class StreamCapture:
    """Accumulate a response so the request log records what was answered."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: Any = None
        self.finish_reason: Any = None
        self.response_obj: Any = None
        self.raw_sse: list[str] = []
        self.client_gone = False

    def feed(self, line: bytes) -> None:
        if LOG_RAW_SSE:
            self.raw_sse.append(line.decode("utf-8", "replace"))
        text = line.decode("utf-8", "replace").strip()
        if not text.startswith("data:"):
            return
        payload = text[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return
        if obj.get("usage"):
            self.usage = obj["usage"]
        choices = obj.get("choices") or []
        for choice in choices:
            delta = choice.get("delta") or choice.get("message") or {}
            if delta.get("content"):
                self.content.append(delta["content"])
            # openrouter streams reasoning as delta.reasoning, deepseek as
            # delta.reasoning_content: keep both as reasoning_content
            thought = delta.get("reasoning_content")
            if thought is None:
                thought = delta.get("reasoning")
            if thought:
                self.reasoning.append(thought)
            if choice.get("text"):
                self.content.append(choice["text"])
            for call in delta.get("tool_calls") or []:
                index = call.get("index", 0)
                entry = self.tool_calls.setdefault(index, {"id": None, "name": "", "arguments": ""})
                if call.get("id"):
                    entry["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    entry["name"] += function["name"]
                if function.get("arguments"):
                    entry["arguments"] += function["arguments"]
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        if not choices and "content" in obj:
            self.content.append(str(obj.get("content") or ""))

    def feed_response(self, data: bytes) -> None:
        if not data:
            return
        try:
            self.response_obj = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.response_obj = data.decode("utf-8", "replace")
        if isinstance(self.response_obj, dict) and self.response_obj.get("usage"):
            self.usage = self.response_obj["usage"]

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.response_obj is not None:
            result["body"] = self.response_obj
        else:
            if self.content:
                result["content"] = "".join(self.content)
            if self.reasoning:
                result["reasoning_content"] = "".join(self.reasoning)
            if self.tool_calls:
                result["tool_calls"] = [self.tool_calls[key] for key in sorted(self.tool_calls)]
            if self.usage is not None:
                result["usage"] = self.usage
            if self.finish_reason is not None:
                result["finish_reason"] = self.finish_reason
        if LOG_RAW_SSE and self.raw_sse:
            result["raw_sse"] = "".join(self.raw_sse)
        if self.client_gone:
            result["client_disconnected"] = True
        return result


class RouterError(RuntimeError):
    pass


class LocalDisabled(RouterError):
    """The dashboard has local models off: this endpoint has no local backend."""


class Router:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.state_lock = threading.Lock()
        self.mode = "fast"
        self.big_activity = time.monotonic()
        self.stop_event = threading.Event()
        self.inflight_local = 0
        self.inflight_qwen4 = 0
        self.warming = False

    @staticmethod
    def run_systemctl(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        command = [SYSTEMCTL, "--user", *args]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if check and result.returncode:
            raise RouterError(result.stderr.strip() or result.stdout.strip() or str(command))
        return result

    def active(self, unit: str) -> bool:
        return self.run_systemctl("is-active", unit, check=False).stdout.strip() == "active"

    @staticmethod
    def log(message: str) -> None:
        print(f"llama-router: {message}", file=sys.stderr, flush=True)

    # --- cloud overflow / load-through policy -------------------------------

    @staticmethod
    def cloud_enabled() -> bool:
        return bool(DEEPSEEK_KEY)

    def begin_local(self) -> None:
        with self.state_lock:
            self.inflight_local += 1

    def end_local(self) -> None:
        with self.state_lock:
            self.inflight_local = max(0, self.inflight_local - 1)

    # --- qwen4: secondary model and the /infill backend ----------------------

    def qwen4_port(self) -> int:
        """Port of the qwen4 engine that answers right now, 0 when none does."""
        for port in (QWEN4_BIG_PORT, QWEN4_SMALL_PORT):
            try:
                status, _, _ = self.request(port, "GET", "/health", timeout=0.6)
                if status == 200:
                    return port
            except Exception:
                continue
        return 0

    def probe(self, port: int) -> bool:
        try:
            status, _, _ = self.request(port, "GET", "/health", timeout=0.6)
            return status == 200
        except Exception:
            return False

    def reserve_qwen4(self) -> bool:
        """Claim qwen4 for one request; False when it is already serving one.

        Strata answers one request at a time, so an infill waiting for a slot
        behind a chat would blow its latency budget. Holding the slot here makes
        that visible to the caller, which sends the infill to Ornith instead.
        """
        with self.state_lock:
            if self.inflight_qwen4:
                return False
            self.inflight_qwen4 = 1
            return True

    def release_qwen4(self) -> None:
        with self.state_lock:
            self.inflight_qwen4 = 0

    def ensure_qwen4(self, want: str) -> int:
        """Put qwen4 on the card the current mode allows; return its port.

        want is "big" (3090, main unloaded) or "small" (3060, main owns the 3090).
        Only one placement may be up: both would load the same 32 GB of weights
        twice and the 3060 one cannot bind while the 3090 one holds the cache.
        """
        for unit in ((QWEN4_SMALL_UNIT,) if want == "big" else (QWEN4_BIG_UNIT,)):
            if self.active(unit):
                self.run_systemctl("stop", unit, check=False)
                self.wait_inactive(unit)
        unit, port = ((QWEN4_BIG_UNIT, QWEN4_BIG_PORT) if want == "big"
                      else (QWEN4_SMALL_UNIT, QWEN4_SMALL_PORT))
        if not self.active(unit):
            self.run_systemctl("reset-failed", unit, check=False)
            self.run_systemctl("start", unit)
        self.health(port, timeout=240)
        return port

    def stop_qwen4(self) -> None:
        for unit in (QWEN4_BIG_UNIT, QWEN4_SMALL_UNIT):
            if self.active(unit):
                self.run_systemctl("stop", unit, check=False)
                self.wait_inactive(unit)

    # --- the dashboard's local on/off switch --------------------------------

    def apply_local(self, enabled: bool) -> None:
        """Toggle the local stack from the dashboard.

        The config is written first so requests stop using the local units at
        once; the shutdown then runs in the background because stopping five
        units takes longer than a dashboard POST should wait.
        """
        config = load_control_config()
        config["local"] = enabled
        save_control_config(config)
        with self.lock:
            self.mode = "fast" if enabled else "off"
            # enabling must not look like "idle for hours", or the first monitor
            # tick stops the unit the toggle was meant to bring back
            self.big_activity = time.monotonic()
        if enabled:
            self.log("local models enabled; the first request warms what it needs")
        else:
            self.log("local models disabled; freeing both cards")
            threading.Thread(target=self.stop_local_units, daemon=True).start()

    def stop_local_units(self) -> None:
        """Free both cards: unload qwen4 and the big model, stop every local unit."""
        deadline = time.monotonic() + LOCAL_DRAIN_S
        while time.monotonic() < deadline:
            with self.state_lock:
                if not self.inflight_qwen4 and not self.inflight_local:
                    break
            time.sleep(0.2)
        headers = {"Content-Type": "application/json"}
        for port in (QWEN4_BIG_PORT, QWEN4_SMALL_PORT, BIG_PORT):
            try:
                self.request(port, "POST", "/unload", body=b"{}", headers=headers, timeout=60)
            except Exception:
                pass
        for unit in (FAST_UNIT, SHARED_UNIT, QWEN4_BIG_UNIT, QWEN4_SMALL_UNIT, BIG_UNIT):
            self.run_systemctl("stop", unit, check=False)
        self.log("local models stopped; both cards are free")

    def warm_local(self) -> None:
        """Bring the big profile up in the background without blocking anyone."""
        if not local_enabled():
            self.log("warm-up skipped: local models are disabled")
            return
        with self.state_lock:
            if self.warming:
                return
            self.warming = True
        threading.Thread(target=self._warm_worker, daemon=True).start()

    def _warm_worker(self) -> None:
        try:
            with self.lock:
                self.ensure_shared_and_big()
            self.log("background warm-up finished; big model is ready")
        except Exception as error:
            self.log(f"background warm-up failed: {error}")
        finally:
            with self.state_lock:
                self.warming = False

    def route_chat(self) -> tuple[str, str]:
        """Choose 'cloud' or 'local' for a chat request, plus the reason."""
        if not self.cloud_enabled():
            return "local", "cloud-disabled"
        with self.state_lock:
            busy = self.inflight_local >= MAX_LOCAL_INFLIGHT
            warming = self.warming
        if busy:
            return "cloud", "local-busy"
        if warming:
            return "cloud", "warming"
        mode = self.mode
        if mode == "fast":
            self.warm_local()
            return "cloud", "cold-start"
        if mode == "switching":
            return "cloud", "switching"
        try:
            sleeping = self.big_is_sleeping()
        except Exception as error:
            self.log(f"status probe failed ({error}); treating the big model as unloaded")
            sleeping = True
        if sleeping:
            self.warm_local()
            deadline = time.monotonic() + LOCAL_WAIT_S
            while time.monotonic() < deadline:
                time.sleep(0.5)
                try:
                    if not self.big_is_sleeping():
                        return "local", "local-woke"
                except Exception:
                    pass
            return "cloud", "strata-idle-unloaded"
        return "local", "local-ready"

    def wait_inactive(self, unit: str, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.stop_event.is_set():
            if not self.active(unit):
                return
            time.sleep(0.5)
        raise RouterError(f"{unit} did not stop within {timeout:.0f}s")

    @staticmethod
    def request(port: int, method: str, path: str, body: bytes = b"",
                headers: dict[str, str] | None = None, timeout: float = 1800.0
                ) -> tuple[int, bytes, dict[str, str]]:
        connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
        try:
            connection.request(method, path, body=body or None, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read(), {
                name.lower(): value for name, value in response.getheaders()
            }
        finally:
            connection.close()

    def health(self, port: int, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline and not self.stop_event.is_set():
            try:
                status, _, _ = self.request(port, "GET", "/health", timeout=2)
                if status == 200:
                    return
                last_error = RouterError(f"health on {port}: HTTP {status}")
            except Exception as error:
                last_error = error
            time.sleep(0.5)
        raise RouterError(f"server on {port} failed health check: {last_error}")

    def big_is_sleeping(self) -> bool:
        """True when the Strata model is not loaded (its server may be up)."""
        if not self.active(BIG_UNIT):
            return True
        try:
            status, data, _ = self.request(BIG_PORT, "GET", "/props", timeout=4)
            if status == 200:
                props = json.loads(data)
                if "is_sleeping" in props:
                    return bool(props["is_sleeping"])
        except Exception:
            pass
        # older servers: /v1/status "loaded" is the inverse
        status, data, _ = self.request(BIG_PORT, "GET", "/v1/status", timeout=4)
        if status != 200:
            raise RouterError(f"big status returned HTTP {status}")
        return not bool(json.loads(data).get("loaded"))

    def ensure_shared_and_big(self) -> None:
        # ROUTER_NO_LOCAL: never start/park local units or /load Strata. Both the request
        # path and the background warm-up land here, so this is the single choke point.
        # TEMPORARY (2026-11-24): set by llama-qwen-auto-router.service.d/no-local.conf so a
        # LoRA training run can own the 3090. REMOVE the drop-in once training finishes -
        # with the flag set, /small/, /infill and local chat answer 502 by design.
        if os.environ.get("ROUTER_NO_LOCAL"):
            raise RouterError("local models are disabled (ROUTER_NO_LOCAL set); use /ds/...")
        if not local_enabled():
            raise RouterError("local models are disabled (enable them in the dashboard)")
        if (self.mode == "shared" and self.active(QWEN4_SMALL_UNIT)
                and self.active(BIG_UNIT) and not self.big_is_sleeping()):
            return
        self.mode = "switching"
        try:
            # 1) Unload the 3090-only small model so Strata gets the full card.
            self.run_systemctl("stop", FAST_UNIT, check=False)
            self.wait_inactive(FAST_UNIT)
            # 2) qwen4 moves down to the 3060, which frees the 3090 for the big
            #    model and keeps /infill alive (about 36 s cold). Ornith cannot
            #    stay: qwen4 alone takes 10.9 GB of the 12 GB card.
            self.run_systemctl("stop", SHARED_UNIT, check=False)
            self.wait_inactive(SHARED_UNIT, 120)
            self.ensure_qwen4("small")
            # 3) Ensure the Strata server is up, then load its model if it is
            #    unloaded (cold ~2 min, warm ~30 s) so the forwarded request
            #    does not wait behind a silent load.
            if not self.active(BIG_UNIT):
                self.run_systemctl("reset-failed", BIG_UNIT, check=False)
                self.run_systemctl("start", BIG_UNIT)
                self.health(BIG_PORT, timeout=180)
            if self.big_is_sleeping():
                try:
                    self.request(BIG_PORT, "POST", "/load", body=b"{}",
                                 headers={"Content-Type": "application/json"}, timeout=10)
                except Exception:
                    pass
                deadline = time.monotonic() + 300
                while self.big_is_sleeping():
                    if time.monotonic() > deadline:
                        raise RouterError("Strata did not load within 300 s")
                    time.sleep(1.0)
            self.mode = "shared"
            self.big_activity = time.monotonic()
        except Exception:
            self.log("switch to shared failed; rolling back to fast profile")
            self.run_systemctl("stop", BIG_UNIT, check=False)
            self.run_systemctl("stop", SHARED_UNIT, check=False)
            self.wait_inactive(SHARED_UNIT, 120)
            self.run_systemctl("reset-failed", FAST_UNIT, check=False)
            self.run_systemctl("start", FAST_UNIT)
            self.health(FAST_PORT)
            self.mode = "fast"
            raise

    def restore_fast(self) -> None:
        if self.mode != "shared":
            return
        self.mode = "switching"
        try:
            # Free both cards first: qwen4 leaves the 3060, Ornith leaves the 3090.
            self.stop_qwen4()
            self.run_systemctl("stop", FAST_UNIT, check=False)
            self.wait_inactive(FAST_UNIT)
            # Fast mode keeps /small and the infill fallback on the 3060.
            if not self.active(SHARED_UNIT):
                self.run_systemctl("reset-failed", SHARED_UNIT, check=False)
                self.run_systemctl("start", SHARED_UNIT)
            self.health(FAST_PORT)
            # Keep the Strata server up (model unloaded) so the next big
            # request is a warm reload instead of a cold start.
            if not self.active(BIG_UNIT):
                self.run_systemctl("reset-failed", BIG_UNIT, check=False)
                self.run_systemctl("start", BIG_UNIT)
            self.ensure_qwen4("big")
            self.mode = "fast"
        except Exception:
            self.log("fast restore failed; restarting the 3060 companion profile")
            self.run_systemctl("start", SHARED_UNIT, check=False)
            self.mode = "shared"
            raise

    def initial_setup(self) -> None:
        """Settle the mode indicated by the current units and the big model."""
        with self.lock:
            try:
                if not local_enabled():
                    # nothing may start at boot while the dashboard has local off
                    self.mode = "off"
                    self.log("initial mode: off (local models disabled)")
                    return
                # The Strata HTTP server should always be up (its model loads
                # on demand); start it if it is not running.
                if not self.active(BIG_UNIT):
                    self.run_systemctl("reset-failed", BIG_UNIT, check=False)
                    self.run_systemctl("start", BIG_UNIT)
                # Wait for the HTTP server even when the unit is merely "active":
                # at login both units start together and 8080 may still be
                # binding - probing it too early fails the whole setup.
                self.health(BIG_PORT, timeout=180)
                if self.big_is_sleeping():
                    if self.active(QWEN4_SMALL_UNIT):
                        # The router restarted while a big-model session was
                        # running (model loading or idle-unloaded): keep qwen4
                        # on the 3060 and finish the warm-up instead of
                        # yanking it back onto the 3090.
                        self.mode = "shared"
                        self.warm_local()
                    else:
                        # Big model resting: qwen4 owns the 3090, /small and the
                        # infill fallback stay on the 3060 companion.
                        self.run_systemctl("stop", FAST_UNIT, check=False)
                        if not self.active(SHARED_UNIT):
                            self.run_systemctl("reset-failed", SHARED_UNIT, check=False)
                            self.run_systemctl("start", SHARED_UNIT)
                        self.health(FAST_PORT, timeout=300)
                        self.ensure_qwen4("big")
                        self.mode = "fast"
                else:
                    # Strata is awake: qwen4 must be on the 3060, which leaves no
                    # room for Ornith on the 12 GB card.
                    self.run_systemctl("stop", SHARED_UNIT, check=False)
                    self.wait_inactive(SHARED_UNIT, 120)
                    self.ensure_qwen4("small")
                    self.mode = "shared"
                self.log(f"initial mode: {self.mode}")
            except Exception as error:
                self.log(f"initial setup failed: {error}")

    def monitor(self) -> None:
        while not self.stop_event.wait(2.0):
            try:
                if not local_enabled():
                    continue
                with self.lock:
                    if (self.mode == "shared"
                            and time.monotonic() - self.big_activity >= IDLE_UNLOAD_S
                            and self.big_is_sleeping()):
                        self.log(f"Strata idle-slept for {IDLE_UNLOAD_S}s; restoring the fast profile")
                        self.restore_fast()
            except Exception as error:
                self.log(f"idle monitor: {error}")


router = Router()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"llama-router {self.client_address[0]} {fmt % args}", file=sys.stderr, flush=True)

    def respond(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        content_type = headers.get("content-type", "application/json")
        self.send_header("Content-Type", content_type)
        if "text/event-stream" not in content_type.lower():
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self._headers_sent = True
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in {"/dashboard", "/dashboard/data", "/dashboard/detail", "/dashboard/control"}:
            if not self.dashboardAllowed():
                self.respond(403, b'{"error":"dashboard is loopback only"}',
                             {"content-type": "application/json"})
                return
            self.serveDashboard(path)
            return
        if path == "/health":
            self.respond(200, b'{"status":"ok"}', {"content-type": "application/json"})
            return
        small = path == SMALL_PREFIX or path.startswith(SMALL_PREFIX + "/")
        target = self.path[len(SMALL_PREFIX):] if small else self.path
        try:
            with router.lock:
                port = FAST_PORT
                if small:
                    # /small is an alias of /qwen4, so its metadata is qwen4's too
                    port = router.qwen4_port() or FAST_PORT
                elif path in {"/props", "/models", "/v1/models", "/metrics"}:
                    # Report Strata while its model is loaded, the small model otherwise.
                    try:
                        if router.active(BIG_UNIT) and not router.big_is_sleeping():
                            port = BIG_PORT
                    except Exception:
                        pass
                status, body, headers = router.request(port, "GET", target, timeout=8)
            self.respond(status, body, headers)
        except Exception as error:
            self.respond(502, json.dumps({"error": str(error)}).encode(),
                         {"content-type": "application/json"})

    def stream_upstream(self, response: http.client.HTTPResponse, capture: StreamCapture,
                        merge_reasoning: bool = False) -> None:
        """Forward the upstream response to the client without buffering tokens.

        merge_reasoning holds the reasoning deltas back and emits them as one SSE
        event right before the answer: VS Code opens a new collapsible "Thought
        for Xs" block for every read that carries reasoning, so a per-token
        reasoning stream renders as hundreds of fragments.
        """
        content_type = response.getheader("Content-Type", "application/json")
        self.send_response(response.status)
        self.send_header("Content-Type", content_type)
        value = response.getheader("Cache-Control")
        if value:
            self.send_header("Cache-Control", value)
        self.send_header("Connection", "close")
        self.end_headers()
        self._headers_sent = True
        self.close_connection = True
        if "text/event-stream" in content_type.lower():
            template: dict[str, Any] = {}
            pending: list[str] = []
            pending_chars = 0

            def flush_reasoning() -> None:
                nonlocal pending_chars
                text = "".join(pending)
                pending.clear()
                pending_chars = 0
                if not text:
                    return
                event = dict(template)
                event.pop("usage", None)
                event["choices"] = [{"index": 0, "delta": {"reasoning_content": text},
                                     "finish_reason": None}]
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            while line := response.readline():
                capture.feed(line)
                try:
                    if merge_reasoning:
                        chunk = reasoning_only_chunk(line)
                        if chunk is not None:
                            template.clear()
                            template.update(chunk)
                            delta = chunk["choices"][0]["delta"]
                            # the merged event is always re-emitted as reasoning_content
                            piece = delta.get("reasoning_content") or delta.get("reasoning")
                            pending.append(piece)
                            pending_chars += len(piece)
                            # a blank line ends the block; a very long paragraph is
                            # cut so the thought still shows progress
                            paragraph = "\n\n" in piece or (
                                piece.startswith("\n") and len(pending) > 1
                                and pending[-2].endswith("\n"))
                            if (paragraph and pending_chars >= REASONING_MIN_BLOCK) \
                                    or pending_chars >= REASONING_BLOCK_CHARS:
                                flush_reasoning()
                            continue
                        # SSE blank lines and keep-alive comments separate every
                        # delta: only an answer/tool/finish event ends the thought.
                        if line.lstrip().startswith(b"data:"):
                            flush_reasoning()
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    capture.client_gone = True
                    return
            if merge_reasoning:
                try:
                    flush_reasoning()
                except (BrokenPipeError, ConnectionResetError):
                    capture.client_gone = True
        else:
            data = response.read()
            capture.feed_response(data)
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                capture.client_gone = True

    def relay_local(self, path: str, body: bytes, headers: dict[str, str], port: int,
                    capture: StreamCapture) -> int:
        connection = http.client.HTTPConnection(HOST, port, timeout=1800)
        try:
            connection.request("POST", path, body=body or None, headers=headers)
            response = connection.getresponse()
            self.stream_upstream(response, capture, merge_reasoning=True)
            return response.status
        finally:
            connection.close()

    def qwen4_infill(self, port: int, request_obj: Any, capture: StreamCapture) -> int:
        """Answer /infill from qwen4 and reply in the llama.cpp /infill shape."""
        started = time.monotonic()
        data = json.dumps(infill_payload(request_obj)).encode("utf-8")
        connection = http.client.HTTPConnection(HOST, port, timeout=120)
        try:
            connection.request("POST", "/v1/chat/completions", body=data,
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
            status = response.status
        finally:
            connection.close()
        text, usage = "", {}
        if status == 200:
            parsed = parse_json(raw) or {}
            if not isinstance(parsed, dict):
                parsed = {}
            request_body = request_obj if isinstance(request_obj, dict) else {}
            suffix = str(request_body.get("input_suffix") or request_body.get("suffix") or "")
            choice = (parsed.get("choices") or [{}])[0]
            text = extractCode(((choice.get("message") or {}).get("content") or "").strip(),
                               suffix)
            usage = parsed.get("usage") or {}
            out = {
                "content": text,
                "stop": True,
                "id_slot": 0,
                "truncated": False,
                "stop_type": "eos" if text else "limit",
                "tokens_predicted": usage.get("completion_tokens"),
                "tokens_evaluated": usage.get("prompt_tokens"),
                "usage": usage,
                "timings": {"predicted_ms": round((time.monotonic() - started) * 1000)},
            }
            raw = json.dumps(out).encode("utf-8")
        capture.feed_response(raw)
        self.respond(status, raw, {"content-type": "application/json"})
        return status

    def ornith_infill(self, path: str, body: bytes, headers: dict[str, str],
                      capture: StreamCapture) -> tuple[int, bytes]:
        """Buffered /infill attempt on Ornith.

        The answer is read before it is sent so a failure can still fall through
        to qwen4; relay_local streams and cannot be retried once it answered.
        A timeout returns status 0 instead of raising, otherwise the exception
        escapes the loop and the client gets a 502 with no fallback.
        """
        connection = http.client.HTTPConnection(HOST, FIM_PORT, timeout=INFILL_ORNITH_TIMEOUT_S)
        try:
            connection.request("POST", path, body=body or None, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            status = response.status
        except (OSError, http.client.HTTPException):
            return 0, b""
        finally:
            connection.close()
        if status == 200:
            raw = infillUsage(raw)
            capture.feed_response(raw)
            self.respond(status, raw, {"content-type": "application/json"})
        return status, raw

    def relay_infill(self, upstream_path: str, body: bytes, headers: dict[str, str],
                     request_obj: Any, capture: StreamCapture) -> tuple[int, str, int]:
        """Answer /infill from Ornith, qwen4, or a short queue. (status, reason, wait_ms).

        The order follows placement. With qwen4 on the 3090 the 3060 is free, so
        Ornith, the better FIM model (judge 5.03 against 2.82), answers first and
        qwen4 is the fallback. With qwen4 on the 3060 Ornith cannot load next to
        it, so qwen4 answers and Ornith is only reachable when that engine is
        absent. Nothing available means waiting INFILL_WAIT_S and then dropping:
        an editor retries on the next keystroke, it does not want a stale answer.
        """
        order = ("ornith", "qwen4") if router.mode != "shared" else ("qwen4", "ornith")
        ornith_body = mergePromptLine(body, request_obj)
        started = time.monotonic()
        deadline = started + INFILL_WAIT_S
        ornith_attempted = False
        while True:
            for target in order:
                if target == "ornith":
                    if ornith_attempted or not router.probe(FIM_PORT):
                        continue
                    ornith_attempted = True
                    status, _ = self.ornith_infill(upstream_path, ornith_body, headers, capture)
                    if status == 200:
                        return 200, "infill-ornith", round((time.monotonic() - started) * 1000)
                    continue
                port = router.qwen4_port()
                if port and router.reserve_qwen4():
                    try:
                        reason = "infill-qwen4-fallback" if ornith_attempted else "infill"
                        return self.qwen4_infill(port, request_obj, capture), reason, 0
                    finally:
                        router.release_qwen4()
            if time.monotonic() >= deadline:
                waited = round((time.monotonic() - started) * 1000)
                self.respond(503, json.dumps({
                    "error": "no local infill model is available",
                    "wait_ms": waited,
                }).encode(), {"content-type": "application/json"})
                return 503, "infill-drop", waited
            time.sleep(0.15)

    def relay_cloud(self, path: str, body: bytes, capture: StreamCapture) -> tuple[bool, int, bytes]:
        """POST to the DeepSeek API. Returns (relayed, status, error_body)."""
        payload = parse_json(body)
        if isinstance(payload, dict):
            payload["model"] = DEEPSEEK_MODEL
            if DEEPSEEK_EFFORT and not payload.get("reasoning_effort"):
                payload["reasoning_effort"] = DEEPSEEK_EFFORT
            # without this the streaming API may omit usage and the request cannot be priced
            if payload.get("stream"):
                payload["stream_options"] = dict(payload.get("stream_options") or {},
                                                 include_usage=True)
            # llama.cpp-only fields the cloud API does not understand
            for key in ("id_slot", "n_cmpl", "n_predict", "cache_prompt", "t_max_prompt_ms",
                        "t_max_predict_ms", "input_prefix", "input_suffix", "input_extra",
                        "n_indent", "top_k", "min_p", "repeat_penalty", "repeat_last_n"):
                payload.pop(key, None)
            data = json.dumps(payload).encode("utf-8")
        else:
            data = body
        try:
            connection = http.client.HTTPSConnection(DEEPSEEK_HOST, 443, timeout=1800)
            try:
                connection.request("POST", path, body=data, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {DEEPSEEK_KEY}",
                })
                response = connection.getresponse()
                if response.status != 200:
                    return False, response.status, response.read()[:4096]
                self.stream_upstream(response, capture, merge_reasoning=True)
                return True, response.status, b""
            finally:
                connection.close()
        except Exception as error:
            return False, 0, str(error).encode("utf-8", "replace")

    def relay_openrouter(self, path: str, model: str, body: bytes,
                         capture: StreamCapture) -> tuple[bool, int, bytes]:
        """POST to the OpenRouter API. Returns (relayed, status, error_body)."""
        payload = parse_json(body)
        if isinstance(payload, dict):
            payload["model"] = model
            if not payload.get("reasoning"):
                payload["reasoning"] = {"effort": "high"}
            # usage accounting: the upstream reports token counts and its exact cost
            payload["usage"] = dict(payload.get("usage") or {}, include=True)
            if payload.get("stream"):
                payload["stream_options"] = dict(payload.get("stream_options") or {},
                                                 include_usage=True)
            for key in ("id_slot", "n_cmpl", "n_predict", "cache_prompt", "t_max_prompt_ms",
                        "t_max_predict_ms", "input_prefix", "input_suffix", "input_extra",
                        "n_indent", "top_k", "min_p", "repeat_penalty", "repeat_last_n"):
                payload.pop(key, None)
            data = json.dumps(payload).encode("utf-8")
        else:
            data = body
        try:
            connection = http.client.HTTPSConnection(OPENROUTER_HOST, 443, timeout=1800)
            try:
                connection.request("POST", path, body=data, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {OPENROUTER_KEY}",
                })
                response = connection.getresponse()
                if response.status != 200:
                    return False, response.status, response.read()[:4096]
                self.stream_upstream(response, capture, merge_reasoning=True)
                return True, response.status, b""
            finally:
                connection.close()
        except Exception as error:
            return False, 0, str(error).encode("utf-8", "replace")

    def dashboardAllowed(self) -> bool:
        return DASHBOARD_OPEN or self.client_address[0] in {"127.0.0.1", "::1"}

    def serveDashboard(self, path: str) -> None:
        directory = log_directory()
        if path == "/dashboard":
            try:
                with open(router_dashboard.DASHBOARD_PATH, "rb") as handle:
                    body = handle.read()
            except OSError as error:
                self.respond(500, json.dumps({"error": str(error)}).encode(),
                             {"content-type": "application/json"})
                return
            self.respond(200, body, {"content-type": "text/html; charset=utf-8"})
            return
        query = parse_qs(urlparse(self.path).query)
        if path == "/dashboard/control":
            # no router.lock here: a manual load holds it for minutes while the
            # model starts, and the status poll must keep answering
            try:
                sleeping = router.big_is_sleeping()
            except Exception:
                sleeping = True
            config = load_control_config()
            payload = {
                "mode": router.mode,
                "big_unit_active": router.active(BIG_UNIT),
                "big_loaded": not sleeping,
                "warming": router.warming,
                "local": local_enabled(),
                "local_locked": bool(os.environ.get("ROUTER_NO_LOCAL")),
                "log_dir": directory,
                "idle_s": IDLE_UNLOAD_S,
                "idle_left_s": max(0, round(IDLE_UNLOAD_S - (time.monotonic() - router.big_activity))),
                "overflow": config.get("overflow", {}),
                "openrouter": config.get("openrouter", []),
            }
            self.respond(200, json.dumps(payload).encode(), {"content-type": "application/json"})
            return
        if path == "/dashboard/detail":
            record = router_dashboard.recordById(directory, (query.get("id") or [""])[0])
            if record is None:
                self.respond(404, b'{"error":"record not found"}',
                             {"content-type": "application/json"})
                return
            self.respond(200, json.dumps(record).encode(), {"content-type": "application/json"})
            return
        payload = router_dashboard.aggregate(directory, **router_dashboard.queryArgs(query))
        self.respond(200, json.dumps(payload).encode(), {"content-type": "application/json"})

    def handleControl(self, body: bytes) -> None:
        """Dashboard control actions: load/unload the big model, edit model config."""
        payload = parse_json(body) or {}
        action = payload.get("action")
        try:
            if action in {"load-big", "unload-big"} and not local_enabled():
                raise ValueError("enable local models first: the cards are released while local is off")
            if action == "set-local":
                enabled = bool(payload.get("enabled"))
                router.apply_local(enabled)
                result = {"ok": True, "action": action, "local": enabled}
            elif action == "load-big":
                # non-blocking: same background warm-up a small request triggers;
                # requests arriving during the load overflow to the selected model
                router.warm_local()
                result = {"ok": True, "action": action, "started": True}
            elif action == "unload-big":
                # free the GPU first: restore_fast() starts the 3090-only small
                # model, which cannot bind while Strata still holds its VRAM
                try:
                    router.request(BIG_PORT, "POST", "/unload", body=b"{}",
                                   headers={"Content-Type": "application/json"}, timeout=60)
                except Exception as error:
                    router.log(f"manual unload: Strata /unload failed: {error}")
                with router.lock:
                    router.restore_fast()
                    router.big_activity = time.monotonic()
                result = {"ok": True, "action": action}
            elif action == "set-overflow":
                provider = payload.get("provider")
                model = payload.get("model")
                if provider not in {"deepseek", "openrouter"} or not model:
                    raise ValueError("provider must be deepseek/openrouter and model is required")
                config = load_control_config()
                config["overflow"] = {"provider": provider, "model": model}
                save_control_config(config)
                result = {"ok": True, "action": action, "overflow": config["overflow"]}
            elif action == "save-openrouter":
                models = payload.get("models")
                if not isinstance(models, list):
                    raise ValueError("models must be a list")
                clean = []
                for entry in models:
                    if not isinstance(entry, dict) or not entry.get("name") or not entry.get("url"):
                        raise ValueError("each model needs name and url")
                    clean.append({"name": str(entry["name"]), "url": str(entry["url"]),
                                  "tag": str(entry.get("tag") or "")})
                config = load_control_config()
                config["openrouter"] = clean
                save_control_config(config)
                result = {"ok": True, "action": action, "count": len(clean)}
            else:
                raise ValueError("unknown action")
            self.respond(200, json.dumps(result).encode(), {"content-type": "application/json"})
        except Exception as error:
            self.respond(400, json.dumps({"ok": False, "error": str(error)}).encode(),
                         {"content-type": "application/json"})

    def do_POST(self) -> None:
        started = time.monotonic()
        self._headers_sent = False
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path.split("?", 1)[0] == "/dashboard/control":
            if not self.dashboardAllowed():
                self.respond(403, b'{"error":"dashboard is loopback only"}',
                             {"content-type": "application/json"})
                return
            self.handleControl(body)
            return
        upstream_path = self.path
        path = self.path.split("?", 1)[0]
        # /ds/... is the explicit DeepSeek endpoint: same API, but the request
        # never goes through route_chat() and never falls back to a local model.
        force_cloud = path.startswith("/ds/")
        if force_cloud:
            path = path[3:]
            upstream_path = upstream_path[3:]
        # /hy4/api/... and /glm5.3/api/... are forced OpenRouter endpoints, like /ds/
        # but for a different provider. /model/api/floor/... pins the :floor variant.
        # Dashboard-configured URLs add more prefixes at request time, so adding a
        # model in the UI creates its API immediately without a router restart.
        openrouter_model: str | None = None
        all_routes = list(OPENROUTER_ROUTES.items()) + dynamic_openrouter_routes()
        for prefix, base_model in all_routes:
            floor = prefix + "/floor"
            if path == floor or path.startswith(floor + "/"):
                openrouter_model = base_model + ":floor"
                path = path[len(floor):]
                upstream_path = upstream_path[len(floor):]
                break
            if path == prefix or path.startswith(prefix + "/"):
                openrouter_model = base_model
                path = path[len(prefix):]
                upstream_path = upstream_path[len(prefix):]
                break
        if openrouter_model and not OPENROUTER_KEY:
            self.send_error(503, "openrouter key is not configured")
            return
        # /small/... is an alias of /qwen4: strip the prefix and keep the rest of
        # the path for the backend.
        small = path == SMALL_PREFIX or path.startswith(SMALL_PREFIX + "/")
        if small:
            path = path[len(SMALL_PREFIX):] or "/"
            upstream_path = upstream_path[len(SMALL_PREFIX):] or "/"
        # /qwen4/... names the secondary model explicitly, so it never answers
        # from the overflow provider the way a plain chat request may.
        qwen4 = path == QWEN4_PREFIX or path.startswith(QWEN4_PREFIX + "/")
        if qwen4:
            path = path[len(QWEN4_PREFIX):] or "/"
            upstream_path = upstream_path[len(QWEN4_PREFIX):] or "/"
        if small:
            qwen4 = True
        if path not in {"/infill", "/v1/completions", "/v1/chat/completions"}:
            self.send_error(404, "unsupported model-router endpoint")
            return
        headers = {key: value for key, value in self.headers.items() if key.lower() not in HOP}
        request_obj = parse_json(body)
        record: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "client": self.client_address[0],
            "tag": self.headers.get("X-Router-Tag"),
            "path": self.path.split("?", 1)[0],
            "query": upstream_path.partition("?")[2] or None,
            "forced": "openrouter" if openrouter_model else ("deepseek" if force_cloud else None),
            "model_requested": request_obj.get("model") if isinstance(request_obj, dict) else None,
            "stream": bool(request_obj.get("stream")) if isinstance(request_obj, dict) else False,
            "request": request_obj if request_obj is not None else body.decode("utf-8", "replace"),
        }
        capture = StreamCapture()
        route, reason, status = "local-fast", "fim", None
        served_model: str | None = None
        local_on = local_enabled()
        model_body = body
        budget_note: dict[str, Any] | None = None
        if path == "/v1/chat/completions":
            model_body, budget_note = raise_token_budget(body, for_cloud=False)
            # applied before the route is chosen so a looping request is corrected whether
            # it ends up local or on the cloud model
            model_body, guard_note = breakToolLoop(model_body)
            if guard_note:
                budget_note = dict(budget_note or {}, tool_guard=guard_note)
        try:
            if not local_on and (small or qwen4 or path in {"/infill", "/v1/completions"}):
                # /small and /qwen4 promise a local model: answering from the overflow
                # model would silently label a cloud run as the local one in a benchmark
                reason = "local-off"
                raise LocalDisabled("local models are disabled (enable them in the dashboard)")
            if qwen4 and router.reserve_qwen4():
                # explicit secondary model: served here while the slot is free
                try:
                    port = router.ensure_qwen4("big" if router.mode != "shared" else "small")
                    route, reason = "local-qwen4", "qwen4"
                    # clients that reach qwen4 through /small still send the old id
                    model_body = forceModel(model_body, QWEN4_MODEL)
                    status = self.relay_local(upstream_path, model_body, headers, port, capture)
                finally:
                    router.release_qwen4()
            elif qwen4 and path != "/v1/chat/completions":
                # only chat has an overflow provider: report the busy slot elsewhere
                reason = "qwen4-busy"
                raise RouterError("qwen4 is serving another request")
            elif path == "/infill":
                # FIM: qwen4 first, Ornith with its LoRA as the fallback
                status, reason, infill_wait = self.relay_infill(
                    upstream_path, body, headers, request_obj, capture)
                if reason == "infill":
                    route = "local-qwen4"
                    served_model = QWEN4_MODEL
                elif reason == "infill-ornith":
                    route = "local-fast"
                    served_model = ORNITH_MODEL
                if infill_wait:
                    record["wait_ms"] = infill_wait
            elif path == "/v1/completions":
                # native completions keep the proxy: it answers in the completion
                # shape, and only this model needs the chat rewrite anyway
                status = self.relay_local(upstream_path, body, headers, FIM_PORT, capture)
            else:
                if qwen4:
                    # the named model is busy: overflow keeps the request alive
                    route, reason = "cloud", "qwen4-busy"
                elif openrouter_model:
                    route, reason = "cloud", "openrouter"
                elif force_cloud:
                    route, reason = "cloud", "forced-deepseek"
                elif not local_on:
                    route, reason = "cloud", "local-off"
                else:
                    route, reason = router.route_chat()
                if route == "cloud":
                    cloud_body, cloud_note = raise_token_budget(model_body, for_cloud=True)
                    budget_note = cloud_note or budget_note
                    if openrouter_model:
                        served_model = openrouter_model
                        ok, status, detail = self.relay_openrouter(
                            "/api/v1/chat/completions", openrouter_model, cloud_body, capture)
                        if not ok:
                            record["cloud_error"] = {"status": status,
                                                     "body": detail.decode("utf-8", "replace")}
                            # an explicit /model/api endpoint promises that provider:
                            # report the error instead of answering from elsewhere
                            router.log(f"openrouter failed ({status}): {detail[:200]!r}")
                            if not self._headers_sent:
                                self.respond(status or 502,
                                             detail or b'{"error":"openrouter unavailable"}',
                                             {"content-type": "application/json"})
                    else:
                        # /ds/ always promises DeepSeek; only automatic overflow
                        # (busy/cold/starting) follows the dashboard selection
                        overflow = {} if force_cloud else load_control_config().get("overflow", {})
                        if overflow.get("provider") == "openrouter" and OPENROUTER_KEY \
                                and overflow.get("model"):
                            served_model = overflow["model"]
                            ok, status, detail = self.relay_openrouter(
                                "/api/v1/chat/completions", served_model, cloud_body, capture)
                        else:
                            served_model = DEEPSEEK_MODEL
                            ok, status, detail = self.relay_cloud(upstream_path, cloud_body, capture)
                        if not ok:
                            record["cloud_error"] = {"status": status,
                                                     "body": detail.decode("utf-8", "replace")}
                            if force_cloud:
                                # the /ds endpoint promises DeepSeek: report the error
                                # instead of quietly answering from a local model
                                router.log(f"forced cloud failed ({status}): {detail[:200]!r}")
                                if not self._headers_sent:
                                    self.respond(status or 502,
                                                 detail or b'{"error":"deepseek unavailable"}',
                                                 {"content-type": "application/json"})
                            elif not local_on:
                                # local is off: there is no second chance
                                router.log(f"cloud failed ({status}) with local off: {detail[:200]!r}")
                                if not self._headers_sent:
                                    self.respond(status or 502,
                                                 detail or b'{"error":"overflow unavailable"}',
                                                 {"content-type": "application/json"})
                            elif qwen4:
                                # a named-model request must not be answered by the
                                # shared model: report the overflow error instead
                                if not self._headers_sent:
                                    self.respond(status or 502,
                                                 detail or b'{"error":"overflow unavailable"}',
                                                 {"content-type": "application/json"})
                            else:
                                router.log(f"cloud rejected ({status}); falling back to local: {detail[:200]!r}")
                                route, reason = "local", reason + "+cloud-failed"
                if route == "local":
                    with router.lock:
                        router.ensure_shared_and_big()
                    router.begin_local()
                    try:
                        router.big_activity = time.monotonic()
                        status = self.relay_local(upstream_path, model_body, headers, BIG_PORT, capture)
                    finally:
                        router.end_local()
                        router.big_activity = time.monotonic()
        except Exception as error:
            record["error"] = str(error)
            status = status or (503 if isinstance(error, LocalDisabled) else 502)
            if not self._headers_sent:
                self.respond(status, json.dumps({"error": str(error)}).encode(),
                             {"content-type": "application/json"})
        finally:
            record.update({
                "route": route,
                "reason": reason,
                "status": status,
                "duration_s": round(time.monotonic() - started, 3),
                "model_served": served_model if served_model else (
                    record.get("model_requested") or "local"),
                "cloud_effort": "high" if (served_model and served_model != DEEPSEEK_MODEL) else (
                    DEEPSEEK_EFFORT if route == "cloud" else None),
                "budget": budget_note,
                "response": capture.as_dict(),
            })
            request_value, request_big = _capped(record.get("request"))
            response_value, response_big = _capped(record.get("response"))
            record["request"], record["response"] = request_value, response_value
            if request_big or response_big:
                record["truncated"] = True
            meta = self.headers.get("X-Router-Meta")
            if meta:
                record["meta"] = meta
            write_log(record)


def main() -> None:
    # Log records contain prompts and answers: keep them readable by this user only.
    os.umask(0o077)
    # Listen immediately; settle the profile in the background so a slow model
    # start never keeps port 8013 (and /health) down. Requests that arrive
    # early run through ensure_shared_and_big() themselves.
    # ROUTER_NO_LOCAL=1 keeps the cloud-only endpoints (/ds/...) serving without starting or
    # stopping any local llama.cpp unit, so the router can run while training owns the GPUs.
    # TEMPORARY (2026-11-24): enabled by llama-qwen-auto-router.service.d/no-local.conf.
    # REMOVE that drop-in to get the normal 3090 fast profile / Strata switching back.
    if not os.environ.get("ROUTER_NO_LOCAL"):
        threading.Thread(target=router.initial_setup, daemon=True).start()
        threading.Thread(target=router.monitor, daemon=True).start()
    threading.Thread(target=router_dashboard.backfill, args=(log_directory(),),
                     kwargs={"days": 1000}, daemon=True).start()
    server = ThreadingHTTPServer((BIND_HOST, LISTEN_PORT), Handler)
    server.daemon_threads = True
    print(f"small-model fast/companion switcher listening on {BIND_HOST}:{LISTEN_PORT} "
          f"(cloud={'on:' + DEEPSEEK_MODEL if DEEPSEEK_KEY else 'off'}, log={LOG_DIR})", flush=True)
    try:
        server.serve_forever()
    finally:
        router.stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
