"""Build the slices that measure what v3 changed: short suffix, short hole, deep window.

Every slice reuses the pinned ab_aligned sample set where possible so that a v2-vs-v3 delta
on a slice is attributable to the slice's variable and nothing else.
"""
import json, os, random, sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/media/user/2TB/huggingface_cache")
from transformers import AutoTokenizer
from files import EXTENSIONS

BASE = Path("data/suite_s1_samples.json")
SHORT_N = 150
DEEP_MIN_BYTES = 32768          # ~8182 tokens, the old 2*FIM_NEED training cap
DEEP_SPAN_LINES = (1, 10)
DEEP_SKIP = ("node_modules", "/.git", "/deps/", "/.dsh/", "/.hermes/", "/venv/", "/scratch/")
DEEP_EXT = tuple(EXTENSIONS)     # only extensions the harness can name and syntax-check
DEEP_TARGET = 80


def suffixBytesForTokens(text, tokens):
    """Byte length of the first `tokens` tokens of `text`."""
    ids = tok(text, add_special_tokens=False)["input_ids"][:tokens]
    if not ids:
        return 0
    return len(tok.decode(ids).encode("utf-8"))


def write(name, samples):
    Path(name).write_text(json.dumps(samples, ensure_ascii=False, indent=0))
    print(f"  {name}: {len(samples)} samples")


def main():
    base = json.loads(BASE.read_text())
    files = {}
    for s in base:
        if s["file"] not in files:
            files[s["file"]] = open(s["file"], encoding="utf-8", errors="ignore").read()

    # S2a: the dominant production shape. "\n\n" is one token, so this is a 2-byte suffix.
    write("data/slice_s2a_nl2_samples.json", [dict(s, suffix_bytes=2) for s in base])

    # S2b: a literally empty suffix - production never sends it, but a direct /infill caller can
    subset = base[:SHORT_N]
    write("data/slice_s2b_empty_samples.json", [dict(s, suffix_bytes=0) for s in subset])

    # S2c: 1-3 token tails, matching the makeFim tail distribution
    rng = random.Random(0)
    s2c = []
    for s in subset:
        tail = rng.choice((1, 1, 1, 2, 2, 3))
        s2c.append(dict(s, suffix_bytes=suffixBytesForTokens(files[s["file"]][s["end_byte"]:], tail)))
    write("data/slice_s2c_tail_samples.json", s2c)

    # S3: holes shrunk to k tokens. Leading indentation is skipped, otherwise every target would
    # be whitespace and the slice would measure nothing.
    for k in (1, 2, 4, 8):
        out = []
        for s in subset:
            src = files[s["file"]]
            removed = s["removed_text"]
            stripped = removed.lstrip()
            if not stripped:
                continue
            start = s["start_byte"] + (len(removed) - len(stripped))
            ids = tok(stripped, add_special_tokens=False)["input_ids"][:k]
            if not ids:
                continue
            target = tok.decode(ids)
            if not src[start:start + len(target)] == target:
                continue                      # tokenizer boundary quirk, skip rather than guess
            end = start + len(target)
            line = src.count("\n", 0, start) + 1
            out.append(dict(s, start_byte=start, end_byte=end, removed_text=target,
                            start_line=line, end_line=line + target.count("\n"), cut="block"))
        write(f"slice_s3_k{k}_samples.json", out)

    # S4: holes past the old 8182-token training cap, first-party files only
    rng = random.Random(0)
    candidates = []
    for root, _dirs, names in os.walk("/home/user/Desktop/gengin"):
        if any(skip in root + "/" for skip in DEEP_SKIP):
            continue
        for name in names:
            if not name.endswith(DEEP_EXT):
                continue
            path = os.path.join(root, name)
            try:
                if os.path.getsize(path) <= DEEP_MIN_BYTES * 1.5:
                    continue
                text = open(path, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            candidates.append((path, text))
    deep = []
    while candidates and len(deep) < DEEP_TARGET:
        path, text = candidates.pop(rng.randrange(len(candidates)))
        lines = text.split("\n")
        starts = [i for i, line in enumerate(lines)
                  if sum(len(l) + 1 for l in lines[:i]) > DEEP_MIN_BYTES]
        if not starts:
            continue
        rng.shuffle(starts)
        # a few holes per large file: only ~19 first-party files clear the size bar
        for start in starts[:8]:
            if len(deep) >= DEEP_TARGET:
                break
            span = rng.randint(*DEEP_SPAN_LINES)
            if start + span >= len(lines):
                continue
            removed = "\n".join(lines[start:start + span])
            if not removed.strip():
                continue
            start_byte = sum(len(l) + 1 for l in lines[:start])
            end_byte = sum(len(l) + 1 for l in lines[:start + span]) - 1
            if text[start_byte:end_byte] != removed:
                continue
            deep.append({"file": path, "language": EXTENSIONS[Path(path).suffix],
                         "start_line": start + 1, "end_line": start + span,
                         "start_byte": start_byte, "end_byte": end_byte,
                         "cut": "lines", "removed_text": removed})
    write("data/slice_s4_deep_samples.json", deep)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("ornith-ai/Ornith-1.5-9B", local_files_only=True)
    main()
