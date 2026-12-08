"""Run the v3 improvement suite: every adapter over every slice, then judge the results.

One llama-server per adapter on the idle 3060, port 8050. Slice files are built by
make_slices.py; the judge config is the same DeepSeek endpoint used for v2/v3 so the
scores stay comparable.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FIM = Path("/home/user/Desktop/fimTester")
RUNS = FIM / "runs"
CONFIGS = FIM / "configs"
SERVER = "/home/user/Desktop/llama.cpp/build/bin/llama-server"
BASE = ("/media/user/2TB/huggingface_cache/hub/models--ornith-ai--Ornith-1.5-9B-GGUF/"
        "snapshots/abdd624b12ebf020b767fff532ff44fe552b28c3/Ornith-1.5-9B-Q5_K_M.gguf")
PORT = 8050
LORA = {
    "base": None,
    "v1": "/media/user/2TB/ornith-fim-lora-v1.gguf",
    "v2": "/media/user/2TB/ornith-fim-lora-v2.gguf",
    "v3": "/media/user/2TB/ornith-fim-lora-v3.gguf",
}
SLICES = [
    ("s1_control", "data/suite_s1_samples.json"),
    ("s2a_nl2", "data/slice_s2a_nl2_samples.json"),
    ("s3_k1", "data/slice_s3_k1_samples.json"),
    ("s3_k2", "data/slice_s3_k2_samples.json"),
    ("s2b_empty", "data/slice_s2b_empty_samples.json"),
    ("s2c_tail", "data/slice_s2c_tail_samples.json"),
    ("s3_k4", "data/slice_s3_k4_samples.json"),
    ("s3_k8", "data/slice_s3_k8_samples.json"),
    ("s4_deep", "data/slice_s4_deep_samples.json"),
]
FULL = {"s1_control", "s2a_nl2", "s3_k1", "s3_k2"}      # every adapter
ADAPTERS = ("base", "v1", "v2", "v3")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def waitHealth(timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        done = subprocess.run(["curl", "-fsS", "-m", "2", f"http://127.0.0.1:{PORT}/health"],
                              capture_output=True)
        if done.returncode == 0:
            return True
        time.sleep(2)
    return False


def startServer(adapter):
    cmd = [SERVER, "-m", BASE, "--host", "127.0.0.1", "--port", str(PORT),
           "-c", "32768", "-b", "2048", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0",
           "--parallel", "1", "--jinja", "--n-gpu-layers", "99", "--flash-attn", "on"]
    if LORA[adapter]:
        cmd += ["--lora", LORA[adapter]]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    handle = open(RUNS / f"suite_server_{adapter}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if not waitHealth():
        proc.terminate()
        raise SystemExit(f"server for {adapter} never became healthy")
    log(f"server up: {adapter}")
    return proc


def stopServer(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def configFor(adapter):
    name = f"ornith-q5-{adapter}"
    path = CONFIGS / f"suite_config_{adapter}.json"
    path.write_text(json.dumps([{
        "name": name, "model": "ornith-1.5-9b", "modes": ["fim"], "device_type": "gpu",
        "endpoint": f"http://127.0.0.1:{PORT}/v1/chat/completions",
        "fim_endpoint": f"http://127.0.0.1:{PORT}/infill",
        "fim_protocol": "llamacpp_infill", "api_key_env": None,
        "max_context_size": 32768, "max_tokens": 128, "timeout": 180,
    }], indent=1))
    return name, path


def runSlice(adapter, name, samples):
    out = RUNS / f"suite_{adapter}_{name}.jsonl"
    if out.exists():
        log(f"skip {adapter}/{name} (exists)")
        return
    model, config = configFor(adapter)
    cmd = [sys.executable, "-u", str(FIM / "suite" / "eval_completions.py"), "--path", "/home/user/Desktop/gengin",
           "--config", str(config), "--samples-file", str(FIM / samples), "--models", model,
           "--workers", "1", "--jsonl", str(out),
           "--csv", str(RUNS / f"suite_{adapter}_{name}.csv"),
           "--per-file-csv", str(RUNS / f"suite_{adapter}_{name}_per_file.csv")]
    result = subprocess.run(cmd, cwd=FIM, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"FAILED {adapter}/{name}: {result.stderr.strip()[:300]}")
        return
    log(f"done {adapter}/{name}")


def judge(adapter, name):
    src = RUNS / f"suite_{adapter}_{name}.jsonl"
    out = RUNS / f"suite_{adapter}_{name}_judged.jsonl"
    if not src.exists() or out.exists():
        return
    log(f"judge {adapter}/{name}")
    result = subprocess.run([sys.executable, "-u", str(FIM / "suite" / "judge.py"), "--results", str(src),
                             "--config", "data/judge.config.local.json", "--workers", "4",
                             "--out", str(out),
                             "--csv", str(RUNS / f"suite_{adapter}_{name}_judged.csv")],
                            cwd=FIM, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"judge FAILED {adapter}/{name}: {result.stderr.strip()[:300]}")


def main():
    for adapter in ADAPTERS:
        todo = [s for s in SLICES if adapter in ("v2", "v3") or s[0] in FULL]
        if all((RUNS / f"suite_{adapter}_{n}.jsonl").exists() for n, _ in todo):
            continue
        proc = startServer(adapter)
        try:
            for name, samples in todo:
                runSlice(adapter, name, samples)
        finally:
            stopServer(proc)
            log(f"server stopped: {adapter}")
    for adapter in ADAPTERS:
        for name, _ in SLICES:
            judge(adapter, name)
    log("SUITE_DONE")


if __name__ == "__main__":
    main()
