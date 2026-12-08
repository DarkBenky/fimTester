"""Write the slice results into results/*.csv from the judged suite files."""
import csv
import json
from pathlib import Path

FIM = Path("/home/user/Desktop/fimTester")
OUT = Path("/home/user/Desktop/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF-FIM-LORA-AND-MODEL-FINETUNE/results")
COMMIT = "e712ecb0ec"

SLICES = [
    ("s1_control", 0, ""),
    ("s2a_nl2", 2, ""),
    ("s2b_empty", 0, ""),
    ("s2c_tail", "1-3", ""),
    ("s3_k1", 0, 1),
    ("s3_k2", 0, 2),
    ("s3_k4", 0, 4),
    ("s3_k8", 0, 8),
    ("s4_deep", 0, ""),
]
ADAPTERS = ["base", "v1", "v2", "v3"]
NOTE = {
    "s1_control": "full suffix, line-aligned holes (regression control)",
    "s2a_nl2": 'suffix truncated to "\\n\\n" - the shape 75% of real /infill requests send',
    "s2b_empty": "empty suffix - never sent by the vscode client, reachable by a direct caller",
    "s2c_tail": "suffix 1-3 tokens",
    "s3_k1": "hole shrunk to 1 token, leading indent skipped",
    "s3_k2": "hole shrunk to 2 tokens",
    "s3_k4": "hole shrunk to 4 tokens",
    "s3_k8": "hole shrunk to 8 tokens",
    "s4_deep": "hole starts past the old 8182-token training cap",
}
FIELDS = ["suite", "suite_commit", "slice", "adapter", "note", "suffix_bytes", "hole_tokens",
          "n", "ok", "err", "em", "emn", "sim", "simt", "med", "judge", "perfect", "zero", "nj"]


def stats(adapter, slice_name):
    p = FIM / f"suite_{adapter}_{slice_name}_judged.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in open(p)]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("similarity_char") is not None]
    if not ok:
        return None
    judged = [r["judge_score"] for r in ok if r.get("judge_score") is not None]
    lat = sorted(r["latency_ms"] for r in ok if r.get("latency_ms"))
    return {
        "n": len(ok), "ok": len(ok), "err": len(rows) - len(ok),
        "em": 100 * sum(1 for r in ok if r["exact_match_raw"]) / len(ok),
        "emn": 100 * sum(1 for r in ok if r["exact_match_norm"]) / len(ok),
        "sim": sum(r["similarity_char"] for r in ok) / len(ok),
        "simt": sum(r["similarity_token"] for r in ok if r.get("similarity_token") is not None) / len(ok),
        "med": lat[len(lat) // 2] if lat else "",
        "judge": sum(judged) / len(judged) if judged else "",
        "perfect": 100 * sum(1 for j in judged if j == 10) / len(judged) if judged else "",
        "zero": 100 * sum(1 for j in judged if j == 0) / len(judged) if judged else "",
        "nj": len(judged),
    }


def main():
    rows = []
    for slice_name, suffix_bytes, hole_tokens in SLICES:
        for adapter in ADAPTERS:
            s = stats(adapter, slice_name)
            if not s:
                continue
            rows.append({"suite": "v3-improvement", "suite_commit": COMMIT, "slice": slice_name,
                         "adapter": adapter, "note": NOTE[slice_name],
                         "suffix_bytes": suffix_bytes, "hole_tokens": hole_tokens, **s})
    path = OUT / "ornith_v3_slices.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}")

    # headline rows: the control slice, one per adapter
    all_path = OUT / "ornith_vs_nemotron_ALL.csv"
    label = {"base": "Ornith base", "v1": "Ornith +LoRA v1", "v2": "Ornith +LoRA v2",
             "v3": "Ornith +LoRA v3"}
    with open(all_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        for adapter in ADAPTERS:
            s = stats(adapter, "s1_control")
            writer.writerow([f"{label[adapter]} (suite v3, s1 control)", "Ornith", "llamacpp_infill",
                             f"ornith-q5-{adapter}",
                             f"Q5_K_M 32k; new 400-hole control at {COMMIT}; RTX 3060+3090; MTP off",
                             s["n"], s["ok"], s["err"], s["em"], s["emn"], s["sim"], s["simt"],
                             s["med"], s["judge"], s["perfect"], s["zero"], s["nj"]])
    print(f"appended 4 control rows -> {all_path}")


if __name__ == "__main__":
    main()
