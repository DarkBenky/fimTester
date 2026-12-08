"""Compare line-aligned holes against mid-line holes for the same files and models.

If the adapter was trained on token-random cuts it should do relatively better on the
mid-line set; if the line-aligned set wins, the training distribution is what the model
actually learned and the gap lies elsewhere.
"""
import json, statistics as st, sys


def load(path):
    return [json.loads(line) for line in open(path)]


def groupByFile(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r.get("file"), []).append(r)
    return groups


def summarise(rows):
    ok = [r for r in rows if r.get("status") != "error" and not r.get("error")]
    lat = sorted(r["latency_ms"] for r in ok if r.get("latency_ms"))
    return {
        "n": len(ok),
        "em": 100 * sum(1 for r in ok if r.get("exact_match_raw")) / max(len(ok), 1),
        "emn": 100 * sum(1 for r in ok if r.get("exact_match_norm")) / max(len(ok), 1),
        "sim": st.mean([r["similarity_char"] for r in ok if r.get("similarity_char") is not None] or [0]),
        "simt": st.mean([r["similarity_token"] for r in ok if r.get("similarity_token") is not None] or [0]),
        "med": lat[len(lat) // 2] if lat else 0,
    }


def main(alignedPath, midlinePath):
    aligned, midline = load(alignedPath), load(midlinePath)
    models = sorted({r["model"] for r in aligned})
    print(f"{'model':22s} {'set':10s} {'n':>4} {'EM%':>6} {'EMn%':>6} {'sim':>6} {'simT':>6} {'med ms':>7}")
    for model in models:
        for label, data in (("aligned", aligned), ("mid-line", midline)):
            rows = [r for r in data if r["model"] == model]
            s = summarise(rows)
            print(f"{model:22s} {label:10s} {s['n']:>4} {s['em']:>6.2f} {s['emn']:>6.2f} "
                  f"{s['sim']:>6.4f} {s['simt']:>6.4f} {s['med']:>7.0f}")

    print("\npaired, same file (the twin re-cuts the same region, so removed_text differs):")
    for model in models:
        a = groupByFile([r for r in aligned if r["model"] == model])
        b = groupByFile([r for r in midline if r["model"] == model])
        keys = [k for k in a if k in b]
        if not keys:
            continue
        pairs = [(a[k][0], b[k][0]) for k in keys]
        delta = [y["similarity_char"] - x["similarity_char"] for x, y in pairs
                 if x.get("similarity_char") is not None and y.get("similarity_char") is not None]
        better = sum(1 for d in delta if d > 0.02)
        worse = sum(1 for d in delta if d < -0.02)
        emA = sum(1 for k in keys if a[k][0].get("exact_match_raw"))
        emB = sum(1 for k in keys if b[k][0].get("exact_match_raw"))
        mean = st.mean(delta) if delta else 0
        se = (st.stdev(delta) / len(delta) ** 0.5) if len(delta) > 2 else 0
        print(f"  {model:22s} n={len(keys)}  sim delta (mid-line - aligned) {mean:+.4f} "
              f"± {1.96*se:.4f}    EM {emA} -> {emB}    better {better} / worse {worse}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ab_aligned.jsonl",
         sys.argv[2] if len(sys.argv) > 2 else "data/ab_midline.jsonl")
