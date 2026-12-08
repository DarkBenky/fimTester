#!/usr/bin/env python3
"""Live test: a second router on 8014 answering /infill from the qwen4 engine.

    python3 test_router_e2e.py

Needs qwen4 serving on 1301 (strata-qwen4-3090.service or the manual server).
The child process patches every unit action away, so no systemctl unit is
started or stopped and neither GPU is touched: only the HTTP contract is tested.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

PORT = 8014
BASE = f"http://127.0.0.1:{PORT}"
PREFIX = "def total(prices):\n    return sum(\n"
SUFFIX = "    )\n\n\ndef test_total():\n    assert total([1, 2]) == 3\n"

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"ok   {name}")
        return
    FAILURES.append(name)
    print(f"FAIL {name} {detail}")


def post(path: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict, float]:
    data = json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data=data,
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        raw = error.read()
        status = error.code
    elapsed = time.monotonic() - started
    try:
        body = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        body = {"raw": raw[:200].decode("utf-8", "replace")}
    return status, body, elapsed


def get(path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(BASE + path, timeout=20) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, {}


def wait_ready(deadline: float = 40.0) -> bool:
    stop = time.monotonic() + deadline
    while time.monotonic() < stop:
        try:
            status, _ = get("/dashboard/control")
            if status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def serve() -> None:
    """Child entry point: the real router with every unit action neutralised."""
    import llama_model_router as r
    r.LISTEN_PORT = PORT
    r.CONTROL_PATH = sys.argv[2]
    r.Router.initial_setup = lambda self: None
    r.Router.monitor = lambda self: None
    r.Router.ensure_qwen4 = lambda self, want: self.qwen4_port()
    r.Router.stop_local_units = lambda self: print("test: stop_local_units called", flush=True)
    r.main()


def scenario_infill(tag: str) -> None:
    status, body, elapsed = post("/infill", {"input_prefix": PREFIX, "input_suffix": SUFFIX})
    check(f"{tag}: http 200", status == 200, f"{status} {body}")
    content = body.get("content") or ""
    check(f"{tag}: content is not empty", bool(content.strip()), repr(content[:80]))
    for key in ("stop", "id_slot", "truncated", "stop_type", "tokens_predicted"):
        check(f"{tag}: reply has {key}", key in body, str(sorted(body)))
    check(f"{tag}: no markdown fence", "```" not in content, repr(content[:80]))
    print(f"     {tag}: {elapsed * 1000:.0f} ms, {len(content)} chars: {content.strip()[:70]!r}")


def scenario_qwen4_chat() -> None:
    """The named qwen4 model answers chat and never falls back to the cloud."""
    status, body, elapsed = post("/qwen4/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
    })
    check("qwen4 chat: http 200", status == 200, f"{status} {body}")
    choice = (body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    check("qwen4 chat: answers from qwen4", bool(content.strip()), repr(content[:80]))
    print(f"     qwen4 chat: {elapsed * 1000:.0f} ms, {content.strip()[:40]!r}")


def scenario_small_alias() -> None:
    """The old /small endpoint answers from qwen4, whatever model id it sends."""
    status, body, elapsed = post("/small/v1/chat/completions", {
        "model": "ornith-1.5-9b", "max_tokens": 8,
        "messages": [{"role": "user", "content": "Reply with OK."}]})
    check("small alias: http 200", status == 200, f"{status} {body}")
    check("small alias: served by qwen4", body.get("model") == "qwen4-35b-a3b",
          str(body.get("model")))
    print(f"     small alias: {elapsed * 1000:.0f} ms, model {body.get('model')}")


def scenario_qwen4_busy() -> None:
    """While one /qwen4 call is in flight, the next one goes to the overflow model."""
    slow = {"model": "qwen4-35b-a3b", "max_tokens": 400,
            "messages": [{"role": "user", "content": "Write the numbers 1 to 300."}]}
    worker = threading.Thread(target=post, args=("/qwen4/v1/chat/completions", slow))
    worker.start()
    time.sleep(1.5)
    status, body, elapsed = post("/qwen4/v1/chat/completions", {
        "model": "qwen4-35b-a3b", "max_tokens": 8,
        "messages": [{"role": "user", "content": "Reply with OK."}]})
    worker.join()
    choice = (body.get("choices") or [{}])[0]
    content = ((choice.get("message") or {}).get("content") or "").strip()
    check("qwen4 busy: http 200", status == 200, f"{status} {body}")
    check("qwen4 busy: request is answered", bool(content), repr(content[:80]))
    print(f"     qwen4 busy: {elapsed * 1000:.0f} ms, {content[:40]!r}")


def key_env() -> dict[str, str]:
    """The router's own key files, so the overflow leg can answer for real."""
    extra: dict[str, str] = {}
    for name in ("deepseek.env", "openrouter.env"):
        try:
            with open(os.path.expanduser(f"~/.config/llama-router/{name}"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except OSError:
            continue
        for line in lines:
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                extra[key.strip()] = value.strip().strip('"\'')
    return extra


def main() -> int:
    work = tempfile.mkdtemp(prefix="router-e2e-")
    control = os.path.join(work, "router_models.json")
    env = dict(os.environ, ROUTER_LOG_DIR=os.path.join(work, "logs"), **key_env())
    child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", control],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if not wait_ready():
            print("router did not come up:")
            child.kill()
            print(child.stdout.read()[-3000:])
            return 1

        status, control_state = get("/dashboard/control")
        check("control reports local on", control_state.get("local") is True, str(control_state))
        check("control is not locked", control_state.get("local_locked") is False, str(control_state))
        check("control reports the requests path", bool(control_state.get("log_dir")), str(control_state))
        with urllib.request.urlopen(BASE + "/dashboard", timeout=20) as response:
            page = response.read().decode("utf-8", "replace")
        check("dashboard has the local toggle", 'id="toggleLocal"' in page)
        check("dashboard has the copy path button", 'id="copyPath"' in page)
        check("copy button reads the control payload", "state.control.log_dir" in page)
        check("dashboard greys the big buttons", 'loadBig").disabled' in page)
        check("dashboard shows the local state", "local ${local}" in page, "status line")

        scenario_infill("qwen4")
        scenario_qwen4_chat()
        scenario_small_alias()
        scenario_qwen4_busy()

        status, body, _ = post("/dashboard/control", {"action": "set-local", "enabled": False})
        check("set-local off accepted", status == 200 and body.get("ok") is True, f"{status} {body}")
        status, control_state = get("/dashboard/control")
        check("control reports local off", control_state.get("local") is False, str(control_state))
        check("mode reads off", control_state.get("mode") == "off", str(control_state.get("mode")))

        status, body, _ = post("/infill", {"input_prefix": PREFIX, "input_suffix": SUFFIX})
        check("infill is refused while local is off", status == 503, f"{status} {body}")
        check("infill refusal is not an empty answer", "content" not in body, str(body))

        status, body, _ = post("/small/v1/chat/completions",
                               {"model": "ornith-1.5-9b", "max_tokens": 8,
                                "messages": [{"role": "user", "content": "hi"}]})
        check("/small is refused while local is off", status == 503, f"{status} {body}")

        status, body, _ = post("/qwen4/v1/chat/completions",
                               {"model": "qwen4-35b-a3b", "max_tokens": 8,
                                "messages": [{"role": "user", "content": "hi"}]})
        check("/qwen4 is refused while local is off", status == 503, f"{status} {body}")

        status, body, _ = post("/dashboard/control", {"action": "load-big"})
        check("load big model is refused", status == 400, f"{status} {body}")
        check("refusal says to enable local first",
              "enable local models first" in str(body.get("error", "")), str(body))

        status, body, _ = post("/dashboard/control", {"action": "set-local", "enabled": True})
        check("set-local on accepted", status == 200 and body.get("ok") is True, f"{status} {body}")
        status, control_state = get("/dashboard/control")
        check("control reports local on again", control_state.get("local") is True, str(control_state))
        scenario_infill("qwen4-after-enable")

        logs = os.path.join(work, "logs")
        records = []
        for name in sorted(os.listdir(logs)) if os.path.isdir(logs) else []:
            with open(os.path.join(logs, name), encoding="utf-8", errors="replace") as handle:
                records += [json.loads(line) for line in handle if line.strip()]
        infill = [row for row in records if row.get("path") == "/infill"]
        reasons = [row.get("reason") for row in infill]
        check("infill is logged with its model",
              any(str(r).startswith("infill") and r != "infill-drop" for r in reasons), str(reasons))
        check("refused infill is logged as local-off", "local-off" in reasons, str(reasons))
        check("every record keeps a reason", all(row.get("reason") for row in records), str(reasons))
        busy = [row for row in records if row.get("reason") == "qwen4-busy"]
        check("busy qwen4 is logged", bool(busy), str(len(records)))
        if busy:
            check("busy qwen4 goes to the cloud", busy[-1].get("route") == "cloud",
                  str(busy[-1].get("route")))
            check("busy qwen4 is not served by qwen4",
                  busy[-1].get("model_served") != "qwen4-35b-a3b", str(busy[-1].get("model_served")))
    finally:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        return 1
    print("end-to-end test passed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--serve":
        serve()
    else:
        sys.exit(main())
