"""Pin a FIM sample set to the exact source tree it was cut from, and verify that later.

Samples store byte offsets into files under the corpus root. Those offsets are only valid
for the tree they were taken from: a later commit that inserts a line shifts every sample
below it and the holes stop matching their recorded text. Recording the commit and a
per-file content hash turns "the benchmark silently drifted" into a checkable fact.

usage:
    pin_corpus.py --samples ab_aligned_samples.json            # write the manifest
    pin_corpus.py --verify ab_aligned_samples.json             # 0 = unchanged
"""
import argparse, hashlib, json, os, subprocess, sys


def sha256File(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(repo, *args):
    try:
        out = subprocess.run(["git", "-C", repo, *args], capture_output=True,
                             text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def corpusRoot(samples):
    """Deepest directory shared by every sampled file."""
    paths = [os.path.dirname(s["file"]) for s in samples]
    return os.path.commonpath(paths) if paths else ""


def buildManifest(samplesPath):
    samples = json.load(open(samplesPath))
    files = sorted({s["file"] for s in samples})
    root = corpusRoot(samples)
    # walk up until we find the repository that actually contains the corpus
    repo, probe = None, root
    while probe and probe != "/":
        if os.path.isdir(os.path.join(probe, ".git")):
            repo = probe
            break
        probe = os.path.dirname(probe)
    blobs = {}
    for path in files:
        try:
            blobs[os.path.relpath(path, root)] = sha256File(path)
        except OSError:
            blobs[os.path.relpath(path, root)] = None
    # the sample set itself must be fingerprinted too, or a changed hole set looks "valid"
    canonical = json.dumps(samples, sort_keys=True).encode()
    return {
        "samples": os.path.basename(samplesPath),
        "count": len(samples),
        "samples_sha256": hashlib.sha256(canonical).hexdigest(),
        "corpus_root": root,
        "repo": repo,
        "commit": git(repo, "rev-parse", "HEAD") if repo else None,
        "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD") if repo else None,
        "dirty": bool(git(repo, "status", "--porcelain")) if repo else None,
        "files": blobs,
    }


def verify(samplesPath):
    manifestPath = samplesPath + ".meta.json"
    if not os.path.exists(manifestPath):
        print(f"no manifest at {manifestPath}; run --samples first")
        return 2
    manifest = json.load(open(manifestPath))
    samples = json.load(open(samplesPath))
    canonical = json.dumps(samples, sort_keys=True).encode()
    problems = 0

    if hashlib.sha256(canonical).hexdigest() != manifest["samples_sha256"]:
        print(f"the sample set changed since it was pinned "
              f"({len(samples)} now, {manifest['count']} then)")
        problems += 1
    else:
        print(f"sample set unchanged ({manifest['count']} holes)")

    drifted = []
    for relative, expected in manifest["files"].items():
        path = os.path.join(manifest["corpus_root"], relative)
        actual = sha256File(path) if os.path.exists(path) else None
        if actual != expected:
            drifted.append(relative)
    if drifted:
        print(f"{len(drifted)}/{len(manifest['files'])} sampled files no longer match:")
        for relative in drifted[:10]:
            print(f"  {relative}")
        affected = sum(1 for s in samples
                       if os.path.relpath(s["file"], manifest["corpus_root"]) in drifted)
        print(f"  -> {affected} samples have stale offsets")
        problems += 1
    else:
        print(f"all {len(manifest['files'])} sampled files byte-identical")

    commit = git(manifest["repo"], "rev-parse", "HEAD") if manifest["repo"] else None
    if commit and manifest["commit"] and commit != manifest["commit"]:
        print(f"repo moved: pinned {manifest['commit'][:10]}, now {commit[:10]}")
        if not drifted:
            problems += 1
    if problems:
        print(f"\nrestore with: git -C {manifest['corpus_root']} checkout {manifest['commit'][:10]}")
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        sys.exit(verify(args.samples))
    manifest = buildManifest(args.samples)
    path = args.samples + ".meta.json"
    json.dump(manifest, open(path, "w"), indent=1)
    print(f"pinned {manifest['count']} samples -> {path}")
    print(f"  corpus {manifest['corpus_root']}")
    print(f"  commit {manifest['commit']}  branch {manifest['branch']}  dirty {manifest['dirty']}")
    print(f"  {len(manifest['files'])} file hashes")
