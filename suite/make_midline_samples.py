"""Build a mid-line-hole twin of fim_440_samples.json.

The 440-hole set cuts at line boundaries, because the extension sends whole lines. The
trainer cuts at a uniform token offset, which lands on a newline only ~7% of the time, so
the two distributions differ. This produces the same files and the same number of holes but
cuts at arbitrary token positions, so the two sets isolate exactly that difference.

usage: make_midline_samples.py [out.json]
"""
import json, os, random, sys
from transformers import AutoTokenizer

BASE = "/home/user/Desktop/fimTester/fim_440_samples.json"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/Desktop/fimTester/fim_440_midline.json"
SNAP = ("/media/user/2TB/huggingface_cache/hub/models--ornith-ai--Ornith-1.5-9B/"
        "snapshots/489cb97981b8654bcfcf30ce1f94ed1b62e07b53")

tokenizer = AutoTokenizer.from_pretrained(SNAP)
base = json.load(open(BASE))
random.seed(20261128)


def tokenOffset(text, byteOffset):
    """Convert a character offset into a token index for the same text."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    # walk tokens until their decoded length covers the character offset
    covered, index = 0, 0
    while index < len(ids) and covered < byteOffset:
        covered += len(tokenizer.decode([ids[index]]))
        index += 1
    return ids, max(0, min(index, len(ids) - 1))


out = []
skipped = 0
for sample in base:
    path = sample["file"]
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        skipped += 1
        continue
    ids, start = tokenOffset(text, sample["start_byte"])
    _, end = tokenOffset(text, sample["end_byte"])
    if end <= start:
        skipped += 1
        continue
    # keep the same hole length in tokens, but move the cut off the line boundary when it
    # happens to land on one, so the set is unambiguously mid-line
    holeLen = end - start
    for _ in range(6):
        shift = random.randint(1, 40)
        newStart = start + shift
        if newStart + holeLen >= len(ids):
            newStart = start - shift
        if newStart < 1 or newStart + holeLen >= len(ids):
            continue
        decoded = tokenizer.decode(ids[newStart:newStart + 1])
        if not decoded.startswith("\n"):
            break
    else:
        skipped += 1
        continue
    newEnd = newStart + holeLen
    prefix = tokenizer.decode(ids[:newStart])
    suffix = tokenizer.decode(ids[newEnd:])
    if not prefix or not suffix:
        skipped += 1
        continue
    record = dict(sample)
    record.update({
        "start_line": None, "end_line": None,
        "start_byte": len(prefix), "end_byte": len(prefix) + len(tokenizer.decode(ids[newStart:newEnd])),
        "cut": "tokens",
        "removed_text": tokenizer.decode(ids[newStart:newEnd]),
    })
    out.append(record)

json.dump(out, open(OUT, "w"), indent=1)
print(f"wrote {len(out)} samples to {OUT} ({skipped} skipped)")
lens = sorted(len(s["removed_text"]) for s in out)
print(f"  hole chars: median {lens[len(lens)//2]}  min {lens[0]}  max {lens[-1]}")
midline = sum(1 for s in out if not s["removed_text"].startswith("\n"))
print(f"  holes NOT starting at a newline: {midline}/{len(out)} "
      f"({100*midline/max(len(out),1):.1f}%)")
