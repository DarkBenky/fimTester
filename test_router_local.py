#!/usr/bin/env python3
"""Tests for the local on/off switch and the qwen4 /infill adapter.

    python3 test_router_local.py          # unit tests only, no network
    python3 test_router_e2e.py            # live router on 8014 against qwen4

Everything here runs in-process and patches module constants, so no systemctl
unit is ever started or stopped and no GPU is touched.
"""

import json
import os
import stat
import sys
import tempfile

import llama_model_router as r

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"ok   {name}")
        return
    FAILURES.append(name)
    print(f"FAIL {name} {detail}")


def test_infill_messages() -> None:
    prefix = "x" * 3000
    suffix = "y" * 2000
    messages = r.infill_messages(prefix, suffix)
    check("messages has three turns", len(messages) == 3, str(len(messages)))
    check("system is the fixed text", messages[0]["content"] == r.INFILL_SYSTEM)
    check("system asks for one fence", "exactly one fenced code block" in messages[0]["content"])
    user = messages[1]["content"]
    check("cursor splits prefix and suffix", "<CURSOR>" in user)
    before, _, after = user.partition("<CURSOR>")
    check("prefix keeps the tail", before == prefix[-r.INFILL_PREFIX_CHARS:], before[:20])
    check("prefix is capped", len(before) == 2500, str(len(before)))
    check("suffix keeps the head", after == suffix[:r.INFILL_SUFFIX_CHARS], after[-20:])
    check("suffix is capped", len(after) == 1200, str(len(after)))
    check("last turn is empty assistant", messages[2] == {"role": "assistant", "content": ""})
    short = r.infill_messages("a", "b")
    check("short prefix is not padded", short[1]["content"] == "a<CURSOR>b", short[1]["content"])


def test_infill_payload() -> None:
    payload = r.infill_payload({"input_prefix": "def f():\n", "input_suffix": "    return 1\n"})
    check("model is qwen4", payload["model"] == r.QWEN4_MODEL, payload["model"])
    check("non-streaming", payload["stream"] is False)
    check("thinking off", payload["chat_template_kwargs"] == {"enable_thinking": False})
    check("temperature 0", payload["temperature"] == 0)
    check("thinking stop", payload["stop"] == ["<think>"], str(payload["stop"]))
    check("budget is 160", payload["max_tokens"] == 160, str(payload["max_tokens"]))
    check("messages carried over", payload["messages"][1]["content"].startswith("def f():"))
    joined = r.infill_payload({"input_prefix": "import numpy as np\n\n",
                              "prompt": "def fibonaci(", "input_suffix": ")\n\n"})
    check("the typed line is part of the prefix",
          joined["messages"][1]["content"].startswith("import numpy as np\n\ndef fibonaci(<CURSOR>"),
          joined["messages"][1]["content"][:60])
    big = r.infill_payload({"prompt": "p", "suffix": "s", "n_predict": 1024})
    check("n_predict clamped to the budget", big["max_tokens"] == 160, str(big["max_tokens"]))
    small = r.infill_payload({"prompt": "p", "suffix": "s", "n_predict": 24})
    check("smaller client budget respected", small["max_tokens"] == 24, str(small["max_tokens"]))
    check("prompt alias works", small["messages"][1]["content"] == "p<CURSOR>s")
    garbage = r.infill_payload("not a dict")
    check("garbage body still builds a request", isinstance(garbage.get("messages"), list))
    check("garbage body has empty sides", garbage["messages"][1]["content"] == "<CURSOR>")


def test_strip_fence() -> None:
    check("plain code untouched", r.strip_fence("    x = 1") == "    x = 1")
    fenced = "```python\n    x = 1\n```"
    check("fence removed", r.strip_fence(fenced) == "    x = 1", repr(r.strip_fence(fenced)))
    no_close = "```\n    x = 1"
    check("open fence removed", r.strip_fence(no_close) == "    x = 1", repr(r.strip_fence(no_close)))
    check("blank lines trimmed", r.strip_fence("\n\nx\n\n") == "x", repr(r.strip_fence("\n\nx\n\n")))
    indented = "```\n\ty\n"
    check("indentation kept", r.strip_fence(indented) == "\ty", repr(r.strip_fence(indented)))


def test_extract_code() -> None:
    check("fenced code is unwrapped",
          r.extractCode("```python\nreturn a + b\n```", "") == "return a + b")
    check("prose without a fence is dropped",
          r.extractCode("The cursor is right after import numpy as np", "") == "")
    check("prose around a fence keeps the code",
          r.extractCode("Thinking Process:\n```python\nreturn sum(prices)\n```", "") == "return sum(prices)")
    check("comment-only answer is dropped",
          r.extractCode("```python\n# Your code here\n```", "") == "")
    check("suffix echo is trimmed", r.extractCode("```python\ni]\n```", "]\n") == "i")
    check("unterminated fence still parses", r.extractCode("```python\nx = 1", "") == "x = 1")


def test_merge_prompt_line() -> None:
    request = {"input_prefix": "import numpy as np\n\n", "prompt": "def fibonaci(",
               "input_suffix": ")\n\n"}
    merged = r.parse_json(r.mergePromptLine(b"{}", request))
    check("prompt folded into the prefix",
          merged["input_prefix"] == "import numpy as np\n\ndef fibonaci(",
          merged["input_prefix"][:40])
    check("prompt cleared", merged["prompt"] == "")
    check("suffix untouched", merged["input_suffix"] == ")\n\n")
    body = b'{"input_prefix": "x", "prompt": ""}'
    check("empty prompt keeps the body", r.mergePromptLine(body, r.parse_json(body)) == body)
    check("garbage request keeps the body", r.mergePromptLine(body, None) == body)


def test_local_toggle() -> None:
    original = (r.CONTROL_PATH, r.SYSTEMCTL, r.BIG_PORT, r.QWEN4_BIG_PORT, r.QWEN4_SMALL_PORT)
    directory = tempfile.mkdtemp()
    calls: list[list[str]] = []
    stub = os.path.join(directory, "systemctl")
    with open(stub, "w", encoding="utf-8") as handle:
        handle.write(f"#!/bin/sh\necho \"$@\" >> {directory}/calls\n")
    os.chmod(stub, stat.S_IRWXU)
    try:
        r.CONTROL_PATH = os.path.join(directory, "router_models.json")
        r.SYSTEMCTL = stub
        # closed ports so the /unload POSTs fail immediately
        r.BIG_PORT = 1
        r.QWEN4_BIG_PORT = 1
        r.QWEN4_SMALL_PORT = 1
        check("defaults to on", r.local_enabled() is True)
        router = r.Router()
        router.apply_local(False)
        check("toggle off is persisted", r.local_enabled() is False)
        check("mode follows the toggle", router.mode == "off", router.mode)
        config = json.load(open(r.CONTROL_PATH, encoding="utf-8"))
        check("config keeps the flag", config.get("local") is False, str(config))
        router.stop_local_units()
        stopped = [line.strip() for line in open(os.path.join(directory, "calls"), encoding="utf-8")]
        for unit in (r.FAST_UNIT, r.SHARED_UNIT, r.QWEN4_BIG_UNIT, r.QWEN4_SMALL_UNIT, r.BIG_UNIT):
            check(f"{unit} stopped", any(f"stop {unit}" in line for line in stopped), str(stopped))
        router.apply_local(True)
        check("toggle on is persisted", r.local_enabled() is True)
        check("mode back to fast", router.mode == "fast", router.mode)
    finally:
        r.CONTROL_PATH, r.SYSTEMCTL, r.BIG_PORT, r.QWEN4_BIG_PORT, r.QWEN4_SMALL_PORT = original


def test_qwen4_slot() -> None:
    original = (r.QWEN4_BIG_PORT, r.QWEN4_SMALL_PORT)
    try:
        r.QWEN4_BIG_PORT = r.QWEN4_SMALL_PORT = 1
        router = r.Router()
        check("no engine means port 0", router.qwen4_port() == 0, str(router.qwen4_port()))
        check("first reservation wins", router.reserve_qwen4() is True)
        check("second reservation is refused", router.reserve_qwen4() is False)
        router.release_qwen4()
        check("slot is reusable", router.reserve_qwen4() is True)
    finally:
        r.QWEN4_BIG_PORT, r.QWEN4_SMALL_PORT = original


def main() -> int:
    test_infill_messages()
    test_infill_payload()
    test_strip_fence()
    test_merge_prompt_line()
    test_extract_code()
    test_local_toggle()
    test_qwen4_slot()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        return 1
    print("all unit tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
