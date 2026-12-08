"""Request-log aggregation for the router dashboard.

A window is a time range (1h .. all), an interval is the bucket size (1m .. 1d).
Re-parsing the request logs for that is too slow, so each day also gets a compact
metrics-YYYY-MM-DD.jsonl with one short line per request. A day without one is
indexed on first use, so history works immediately; afterwards every new request
appends its own line.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from router_pricing import annotateCost, parseStamp

DASHBOARD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")
WINDOWS = {"1h": 3600, "24h": 86400, "7d": 604800, "30d": 2592000, "all": None}
INTERVALS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}
AUTO_INTERVALS = {"1h": "1m", "24h": "1h", "7d": "6h", "30d": "1d", "all": "1d"}
TABLE_ROWS = 500
MAX_BUCKETS = 1000
BACKFILL_DAYS = 3
BUILD_LOCK = threading.Lock()


def providerOf(record: dict[str, Any]) -> str:
    if record.get("route") == "cloud":
        path = str(record.get("path") or "")
        served = str(record.get("model_served") or record.get("model") or "")
        # any request served by an OpenRouter model is labelled by that model;
        # this covers the hardcoded /hy4/api, /glm5.3/api and dashboard-added paths
        if served and ("/" in served or served.endswith((":floor", ":nitro", ":free"))):
            return f"openrouter ({served})"
        if path.startswith("/hy4/api") or path.startswith("/glm5.3/api"):
            return f"openrouter ({served or 'unknown'})"
        return "deepseek (ds)" if path.startswith("/ds/") else "deepseek (v1)"
    return record.get("route") or "local"


def compactRecord(record: dict[str, Any]) -> dict[str, Any]:
    """One short request summary: what the dashboard needs, nothing it does not."""
    if "cost" not in record:
        annotateCost(record)
    cost = record.get("cost") or {}
    return {
        "ts": record.get("ts"),
        "id": record.get("id"),
        "path": record.get("path"),
        "route": record.get("route"),
        "reason": record.get("reason"),
        "tag": record.get("tag"),
        "meta": record.get("meta"),
        "model": record.get("model_served"),
        "status": record.get("status"),
        "duration_s": record.get("duration_s"),
        "usage_missing": bool(record.get("usage_missing")),
        "hit": cost.get("hit_tokens") or 0,
        "miss": cost.get("miss_tokens") or 0,
        "output": cost.get("output_tokens") or 0,
        "cost": cost.get("cost_usd"),
        "saved": cost.get("saved_usd") or 0.0,
        "cost_hit": cost.get("cost_hit_usd") or 0.0,
        "cost_miss": cost.get("cost_miss_usd") or 0.0,
        "cost_output": cost.get("cost_output_usd") or 0.0,
    }


def metricsPath(directory: str, day: str) -> str:
    return os.path.join(directory, f"metrics-{day}.jsonl")


def appendMetrics(directory: str, record: dict[str, Any], lock: threading.Lock | None = None) -> None:
    """Index one finished request. Best effort: the request log stays the source."""
    stamp = parseStamp(record.get("ts")) or datetime.now().astimezone()
    path = metricsPath(directory, stamp.astimezone().strftime("%Y-%m-%d"))
    line = json.dumps(compactRecord(record), ensure_ascii=False) + "\n"
    if lock is None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line)
        return
    with lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line)


def recordRow(record: dict[str, Any]) -> dict[str, Any]:
    hit = int(record.get("hit") or 0)
    miss = int(record.get("miss") or 0)
    return {
        "id": record.get("id"),
        "ts": record.get("ts"),
        "path": record.get("path"),
        "route": record.get("route"),
        "reason": record.get("reason"),
        "status": record.get("status"),
        "duration_s": record.get("duration_s"),
        "model": record.get("model"),
        "tag": record.get("tag"),
        "meta": record.get("meta"),
        "provider": providerOf(record),
        "hit": hit,
        "miss": miss,
        "input": hit + miss,
        "output": int(record.get("output") or 0),
        "cost": record.get("cost"),
        "cost_hit": record.get("cost_hit") or 0.0,
        "cost_miss": record.get("cost_miss") or 0.0,
        "cost_output": record.get("cost_output") or 0.0,
        "saved": record.get("saved") or 0.0,
        "hit_pct": round(hit / (hit + miss), 4) if hit + miss else 0.0,
        "usage_missing": bool(record.get("usage_missing")),
    }


def dayEntries(directory: str, days: int | None = None) -> list[dict[str, Any]]:
    """Request and metrics paths per day, oldest first."""
    try:
        names = sorted(name for name in os.listdir(directory)
                       if name.startswith("requests-") and name.endswith(".jsonl"))
    except OSError:
        return []
    if days:
        names = names[-days:]
    entries = []
    for name in names:
        day = name[len("requests-"):-len(".jsonl")]
        entries.append({
            "day": day,
            "log": os.path.join(directory, name),
            "metrics": metricsPath(directory, day),
        })
    return entries


def buildMetrics(entry: dict[str, Any]) -> int:
    """Index one request log into its compact metrics file."""
    directory = os.path.dirname(entry["metrics"])
    handle, temp = tempfile.mkstemp(dir=directory, prefix=".metrics-", suffix=".tmp")
    written = 0
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            try:
                source = open(entry["log"], "r", encoding="utf-8", errors="replace")
            except OSError:
                return 0
            with source:
                for line in source:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        out.write(json.dumps(compactRecord(record), ensure_ascii=False) + "\n")
                        written += 1
        os.replace(temp, entry["metrics"])
        return written
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def ensureMetrics(entry: dict[str, Any]) -> str | None:
    if os.path.exists(entry["metrics"]):
        return entry["metrics"]
    with BUILD_LOCK:
        if os.path.exists(entry["metrics"]):
            return entry["metrics"]
        try:
            buildMetrics(entry)
        except OSError:
            return entry["log"] if os.path.exists(entry["log"]) else None
        return entry["metrics"] if os.path.exists(entry["metrics"]) else None


def iterCompacts(directory: str, since: datetime | None = None,
                 until: datetime | None = None) -> Iterable[dict[str, Any]]:
    """Compact records in ascending time order, oldest day first."""
    floor = (since.astimezone(timezone.utc) - timedelta(days=1)).date() if since else None
    for entry in dayEntries(directory):
        if floor is not None:
            try:
                day = datetime.strptime(entry["day"], "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < floor:
                continue
        path = ensureMetrics(entry)
        if path is None:
            continue
        try:
            handle = open(path, "r", encoding="utf-8", errors="replace")
        except OSError:
            continue
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                when = parseStamp(record.get("ts"))
                if when is None:
                    continue
                if since and when < since:
                    continue
                if until and when > until:
                    continue
                yield record


def matches(record: dict[str, Any], query: dict[str, Any]) -> bool:
    if query.get("path") and record.get("path") != query["path"]:
        return False
    if query.get("route") and record.get("route") != query["route"]:
        return False
    if query.get("model") and record.get("model") != query["model"]:
        return False
    if query.get("tag") and record.get("tag") != query["tag"]:
        return False
    if query.get("meta") and not str(record.get("meta") or "").startswith(query["meta"]):
        return False
    return True


def emptyBucket(key: int) -> dict[str, Any]:
    return {"t": key, "requests": 0, "hit": 0, "miss": 0, "output": 0, "cost": 0.0,
            "cost_hit": 0.0, "cost_miss": 0.0, "cost_output": 0.0, "saved": 0.0,
            "cloud": 0, "cloud_hit": 0, "cloud_miss": 0, "cloud_output": 0,
            "tags": set()}


BUCKET_FLOATS = ("cost", "cost_hit", "cost_miss", "cost_output", "saved")
BUCKET_INTS = ("requests", "hit", "miss", "output", "cloud", "cloud_hit", "cloud_miss",
               "cloud_output")


def mergeBucket(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in BUCKET_INTS:
        target[key] += source[key]
    for key in BUCKET_FLOATS:
        target[key] += source[key]
    target["tags"] |= source["tags"]


def summarise(buckets: list[dict[str, Any]], sessions: int) -> dict[str, Any]:
    totals = emptyBucket(0)
    for bucket in buckets:
        mergeBucket(totals, bucket)
    inputTokens = totals["hit"] + totals["miss"]
    naive = totals["cost"] + totals["saved"]
    return {
        "requests": totals["requests"],
        "sessions": sessions,
        "cost_usd": round(totals["cost"], 6),
        "saved_usd": round(totals["saved"], 6),
        "saved_pct": round(totals["saved"] / naive, 4) if naive else 0.0,
        "input_tokens": inputTokens,
        "cached_tokens": totals["hit"],
        "hit_tokens": totals["hit"],
        "miss_tokens": totals["miss"],
        "output_tokens": totals["output"],
        "cloud_calls": totals["cloud"],
        "cloud_hit_tokens": totals["cloud_hit"],
        "cloud_miss_tokens": totals["cloud_miss"],
        "cloud_output_tokens": totals["cloud_output"],
        "hit_pct": round(totals["hit"] / inputTokens, 4) if inputTokens else 0.0,
    }


def aggregate(directory: str, window: str = "24h", interval: str = "auto",
              path: str | None = None, route: str | None = None,
              model: str | None = None, tag: str | None = None, meta: str | None = None,
              since: str | None = None, until: str | None = None,
              rows: int = TABLE_ROWS) -> dict[str, Any]:
    windowName = window if window in WINDOWS else "24h"
    sinceStamp = parseStamp(since)
    untilStamp = parseStamp(until)
    if sinceStamp is None and WINDOWS[windowName] is not None:
        sinceStamp = datetime.now(timezone.utc) - timedelta(seconds=WINDOWS[windowName])
    intervalName = interval if interval in INTERVALS else AUTO_INTERVALS[windowName]
    step = INTERVALS[intervalName]
    query = {"path": path, "route": route, "model": model, "tag": tag, "meta": meta}

    buckets: dict[int, dict[str, Any]] = {}
    sessions: set[str] = set()
    table: deque[dict[str, Any]] = deque(maxlen=max(1, min(rows, 20000)))
    for record in iterCompacts(directory, sinceStamp, untilStamp):
        if not matches(record, query):
            continue
        when = parseStamp(record.get("ts"))
        if when is None:
            continue
        key = int(when.timestamp()) // step * step
        bucket = buckets.setdefault(key, emptyBucket(key))
        bucket["requests"] += 1
        bucket["hit"] += int(record.get("hit") or 0)
        bucket["miss"] += int(record.get("miss") or 0)
        bucket["output"] += int(record.get("output") or 0)
        if record.get("route") == "cloud":
            bucket["cloud"] += 1
            bucket["cloud_hit"] += int(record.get("hit") or 0)
            bucket["cloud_miss"] += int(record.get("miss") or 0)
            bucket["cloud_output"] += int(record.get("output") or 0)
        for field in BUCKET_FLOATS:
            bucket[field] += record.get(field) or 0.0
        if record.get("tag"):
            bucket["tags"].add(record["tag"])
            sessions.add(record["tag"])
        table.append(recordRow(record))

    ordered = [buckets[key] for key in sorted(buckets)]
    startAt = sinceStamp or (datetime.fromtimestamp(ordered[0]["t"], timezone.utc) if ordered else None)
    endAt = untilStamp or datetime.now(timezone.utc)
    if ordered and startAt is not None:
        startKey = int(startAt.timestamp()) // step * step
        endKey = int(endAt.timestamp()) // step * step
        while (endKey - startKey) // step + 1 > MAX_BUCKETS:
            step *= 2
            startKey = int(startAt.timestamp()) // step * step
            endKey = int(endAt.timestamp()) // step * step
        rebuilt: dict[int, dict[str, Any]] = {}
        for bucket in ordered:
            key = bucket["t"] // step * step
            mergeBucket(rebuilt.setdefault(key, emptyBucket(key)), bucket)
        filled = []
        key = startKey
        while key <= endKey:
            filled.append(rebuilt.get(key) or emptyBucket(key))
            key += step
        ordered = filled

    series = [{
        "t": bucket["t"],
        "requests": bucket["requests"],
        "hit": bucket["hit"],
        "miss": bucket["miss"],
        "input": bucket["hit"] + bucket["miss"],
        "output": bucket["output"],
        "cost": round(bucket["cost"], 6),
        "cost_hit": round(bucket["cost_hit"], 6),
        "cost_miss": round(bucket["cost_miss"], 6),
        "cost_output": round(bucket["cost_output"], 6),
        "saved": round(bucket["saved"], 6),
        "sessions": len(bucket["tags"]),
    } for bucket in ordered]
    return {
        "rows": list(table)[::-1],
        "tiles": summarise(ordered, len(sessions)),
        "buckets": series,
        "window": windowName,
        "interval": step,
        "since": sinceStamp.isoformat() if sinceStamp else None,
    }


def queryArgs(query: dict[str, list[str]]) -> dict[str, Any]:
    def one(name: str, default: Any = None) -> Any:
        values = query.get(name) or []
        return values[0] if values else default

    def number(name: str, default: int) -> int:
        try:
            return int(one(name, default))
        except (TypeError, ValueError):
            return default

    return {
        "window": one("window", "24h"),
        "interval": one("interval", "auto"),
        "path": one("path"),
        "route": one("route"),
        "model": one("model"),
        "tag": one("tag"),
        "meta": one("meta"),
        "since": one("since"),
        "until": one("until"),
        "rows": max(1, min(number("rows", TABLE_ROWS), 20000)),
    }


def clip(value: Any, limit: int = 4000) -> Any:
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "...[clipped]"


def recordById(directory: str, recordId: str) -> dict[str, Any] | None:
    """Full stored request/response for one id, read from its request log."""
    if not recordId:
        return None
    marker = json.dumps(recordId)
    for entry in dayEntries(directory):
        path = ensureMetrics(entry)
        if path is None:
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                if not any(marker in line for line in handle):
                    continue
        except OSError:
            continue
        try:
            source = open(entry["log"], "r", encoding="utf-8", errors="replace")
        except OSError:
            return None
        with source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and record.get("id") == recordId:
                    if "cost" not in record:
                        annotateCost(record)
                    response = record.get("response") or {}
                    return {
                        "id": record.get("id"),
                        "ts": record.get("ts"),
                        "path": record.get("path"),
                        "route": record.get("route"),
                        "reason": record.get("reason"),
                        "tag": record.get("tag"),
                        "model": record.get("model_served"),
                        "provider": providerOf(record),
                        "status": record.get("status"),
                        "duration_s": record.get("duration_s"),
                        "usage": response.get("usage") if isinstance(response, dict) else None,
                        "cost": record.get("cost"),
                        "request": clip(record.get("request")),
                        "response": clip({key: value for key, value in response.items()
                                          if key != "usage"})
                        if isinstance(response, dict) else clip(response),
                        "compact": compactRecord(record),
                    }
    return None


def backfill(directory: str, days: int = BACKFILL_DAYS) -> int:
    """Index the recent days that have no metrics file yet."""
    built = 0
    for entry in dayEntries(directory, days=days):
        if os.path.exists(entry["metrics"]):
            continue
        count = buildMetrics(entry)
        print(f"indexed {entry['day']}: {count} requests")
        built += 1
    return built


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "ROUTER_LOG_DIR", "/media/user/sde1/conversationsLLM")
    print(f"metrics backfill: {target} ({backfill(target, days=1000)} day(s) indexed)")
