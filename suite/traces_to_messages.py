"""Convert router request logs into Unsloth-ready `messages` JSONL.

Each stored request is a full prompt plus the model's reply. The reply is either text
or tool calls, and everything before it is context, so one output record carries the
history and the turn to predict.

Two shapes need fixing on the way out, both of which Ornith's chat template rejects:
`arguments` arrives as a JSON string from every OpenAI-compatible client but the
template iterates it as a mapping, and the reply's tool calls are flat
`{id, name, arguments}` instead of `{type, function}`.

Incremental by design: per-file byte offsets and a hash set let a timer append only
what is new, and hashing the finished record drops the repeats that a trajectory
leaves behind when every later request re-sends the whole history.

usage:
    traces_to_messages.py --src DIR --out FILE [--state DIR] [--mode final|all-turns]
"""
import argparse, glob, hashlib, json, os, sys

STALE_SNAPSHOT = "supersedes earlier runtime-context"
LOG_GLOB = "requests-*.jsonl"


def log(msg):
    print(f"[{os.path.basename(__file__)}] {msg}", file=sys.stderr)


def textOf(content):
    """Plain string, or the concatenated text parts of a multimodal content list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content)


def parseArguments(raw):
    """`arguments` must become a mapping; Ornith's template does `|items` on it.

    Returns None when the payload cannot be recovered, and the caller drops the record
    rather than training on a tool call with invented arguments.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def normalizeToolCalls(raw):
    """Flat or nested input, always `{type, function: {name, arguments: dict}}` out."""
    calls = []
    for tc in raw or []:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name") or fn.get("tool")
        args = parseArguments(fn.get("arguments"))
        if not name or args is None:
            return None
        call = {"type": "function", "function": {"name": name, "arguments": args}}
        # tool messages point back at the id, so keep it when the client sent one
        if tc.get("id"):
            call["id"] = tc["id"]
        calls.append(call)
    return calls or None


def normalizeMessage(msg):
    role = msg.get("role")
    if role not in ("system", "user", "assistant", "tool"):
        return None
    out = {"role": role, "content": textOf(msg.get("content"))}
    if role == "assistant":
        calls = normalizeToolCalls(msg.get("tool_calls"))
        if msg.get("tool_calls") and calls is None:
            return None
        if calls:
            out["tool_calls"] = calls
        # the template folds this into the <think> block it emits for every turn
        if msg.get("reasoning_content"):
            out["reasoning_content"] = textOf(msg["reasoning_content"])
    if role == "tool" and msg.get("tool_call_id"):
        out["tool_call_id"] = msg["tool_call_id"]
    return out


def dropStaleSnapshots(msgs):
    """Keep only the newest runtime-context snapshot; older ones declare themselves void."""
    last = max((i for i, m in enumerate(msgs)
                if m["role"] == "user" and STALE_SNAPSHOT in m["content"]), default=-1)
    return [m for i, m in enumerate(msgs)
            if last < 0 or i == last or STALE_SNAPSHOT not in m["content"]]


def replyTurn(response):
    """The assistant turn to learn, or None when the record carries no reply."""
    if not isinstance(response, dict):
        return None
    turn = {"role": "assistant", "content": textOf(response.get("content"))}
    calls = normalizeToolCalls(response.get("tool_calls"))
    if response.get("tool_calls") and calls is None:
        return None
    if calls:
        turn["tool_calls"] = calls
    if response.get("reasoning_content"):
        turn["reasoning_content"] = textOf(response["reasoning_content"])
    if not turn["content"].strip() and "tool_calls" not in turn:
        return None
    return turn


def buildExamples(record, mode):
    """Yield one record per learned turn. Mode `final` learns only the stored reply."""
    request = record.get("request")
    if not isinstance(request, dict):
        return []
    raw = request.get("messages")
    if not isinstance(raw, list) or not raw:
        return []
    msgs = [normalizeMessage(m) for m in raw]
    if any(m is None for m in msgs):
        return []
    msgs = dropStaleSnapshots(msgs)
    if not msgs:
        return []

    if mode == "final":
        turn = replyTurn(record.get("response"))
        if turn is None:
            return []
        messages = msgs + [turn]
    else:
        # every assistant turn already in the history is a target too; the tool results
        # that follow it stay in the prompt because the model must see what it produced
        messages, pending = [], []
        for m in msgs:
            pending.append(m)
            if m["role"] == "assistant":
                messages.append(list(pending))
        if not messages:
            return []

    tools = request.get("tools")
    out = []
    for history in ([messages] if mode == "final" else messages):
        example = {"messages": history}
        if tools:
            example["tools"] = tools
        out.append(example)
    return out


def iterNewRecords(path, offset):
    """Yield (record, nextOffset) for complete lines only, so a file being written
    concurrently cannot hand us half a JSON object."""
    size = os.path.getsize(path)
    if size <= offset:
        return
    with open(path, "rb") as f:
        f.seek(offset)
        blob = f.read(size - offset)
    end = blob.rfind(b"\n")
    if end < 0:
        return
    consumed = offset + end + 1
    for line in blob[:end].split(b"\n"):
        if not line.strip():
            continue
        try:
            yield json.loads(line), consumed
        except json.JSONDecodeError:
            continue
    yield None, consumed              # sentinel: position advanced with no record


def loadOffsets(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("offsets", {})


def loadSeen(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


def rebuildSeen(outPath):
    """Recover the dedupe set from the output file.

    A hard kill can leave the two files out of step, because a record reaches the output
    a moment before its digest reaches seen.txt. Duplicates in training data are worse
    than the seconds this costs, and it only runs when the bookkeeping already disagrees.
    """
    seen = set()
    if os.path.exists(outPath):
        for line in open(outPath):
            if line.strip():
                seen.add(hashlib.md5(line.strip().encode()).hexdigest())
    log(f"rebuilt dedupe set from output: {len(seen)} records")
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/media/user/sde1/conversationsLLM")
    ap.add_argument("--out", default=None, help="default <src>/unsloth/messages.jsonl")
    ap.add_argument("--state", default=None, help="default <src>/unsloth")
    ap.add_argument("--mode", choices=("final", "all-turns"), default="final")
    ap.add_argument("--restart", action="store_true", help="ignore offsets, reprocess all")
    args = ap.parse_args()

    outPath = args.out or os.path.join(args.src, "unsloth", "messages.jsonl")
    stateDir = args.state or os.path.join(args.src, "unsloth")
    os.makedirs(os.path.dirname(outPath) or ".", exist_ok=True)
    os.makedirs(stateDir, exist_ok=True)

    offsetPath = os.path.join(stateDir, "offsets.json")
    seenPath = os.path.join(stateDir, "seen.txt")

    offsets = {} if args.restart else loadOffsets(offsetPath)
    seen = loadSeen(seenPath)

    # the digests in seen.txt are the md5 of each output line, so a disagreement between
    # the two files means a previous run was killed mid-record; rebuild rather than
    # risk re-appending rows that are already there
    if not args.restart:
        recorded = 0
        if os.path.exists(offsetPath):
            with open(offsetPath) as f:
                recorded = json.load(f).get("rows", 0)
        if recorded != len(seen):
            seen = rebuildSeen(outPath)
            with open(seenPath, "w") as f:
                f.write("\n".join(sorted(seen)) + ("\n" if seen else ""))

    files = sorted(glob.glob(os.path.join(args.src, LOG_GLOB)))
    added = dupes = skipped = 0
    # line buffering keeps the output and the digest log in step: with the default block
    # buffer a kill can drop the tail of one and not the other
    with open(outPath, "a", buffering=1) as out, open(seenPath, "a", buffering=1) as seenOut:
        for path in files:
            name = os.path.basename(path)
            start = offsets.get(name, 0)
            for record, consumed in iterNewRecords(path, start):
                if record is not None:
                    examples = buildExamples(record, args.mode)
                    if not examples:
                        skipped += 1
                    for example in examples:
                        digest = hashlib.md5(
                            json.dumps(example, sort_keys=True).encode()).hexdigest()
                        if digest in seen:
                            dupes += 1
                            continue
                        seen.add(digest)
                        out.write(json.dumps(example) + "\n")
                        seenOut.write(digest + "\n")
                        added += 1
                offsets[name] = consumed
            # records are on disk before the offsets that cover them, so a crash here
            # re-reads those lines and the hash set drops them
            with open(offsetPath + ".tmp", "w") as f:
                json.dump({"offsets": offsets, "rows": len(seen)}, f)
            os.replace(offsetPath + ".tmp", offsetPath)

    log(f"{added} examples appended, {dupes} duplicates, {skipped} unusable records, "
        f"{len(files)} logs -> {outPath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
