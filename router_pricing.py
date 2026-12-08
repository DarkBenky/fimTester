"""DeepSeek pricing for the router request log.

Peak hours are 01:00-04:00 and 06:00-10:00 UTC on weekdays; off-peak is half
price. Chinese public holidays are off-peak and cannot be derived, so list them
in DEEPSEEK_HOLIDAY_DATES (comma separated YYYY-MM-DD) to override the weekday rule.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

PEAK_WINDOWS = ((1, 4), (6, 10))
PEAK_RATES = {
    "deepseek-flash": {"hit": 0.006, "miss": 0.30, "output": 1.20},
    "deepseek-v4-pro": {"hit": 0.044, "miss": 1.32, "output": 3.96},
}
# OpenRouter models, USD per million tokens. No peak windows and no cache discount:
# hit and miss are priced the same as the plain input rate.
OPENROUTER_RATES = {
    "tencent/hy4-flash": {"input": 0.07, "output": 0.281},
    "z-ai/glm-5.3-flash": {"input": 0.15, "output": 0.50},
}
ALIASES = {
    "deepseek-v4-flash": "deepseek-flash",
    "deepseek-v4-flash-vision-exp": "deepseek-flash",
}
HOLIDAYS = {item.strip() for item in os.environ.get("DEEPSEEK_HOLIDAY_DATES", "").split(",")
            if item.strip()}


def parseStamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        when = value
    elif isinstance(value, str) and value:
        try:
            when = datetime.fromisoformat(value)
        except ValueError:
            return None
    else:
        return None
    return when if when.tzinfo else when.astimezone()


def canonicalModel(model: str | None) -> str:
    name = (model or "deepseek-flash").strip().lower()
    # routing suffixes like :floor must not change the price of the base model
    name = name.split(":", 1)[0]
    name = ALIASES.get(name, name)
    if name in OPENROUTER_RATES:
        return name
    return name if name in PEAK_RATES else "deepseek-flash"


def isPeak(stamp: Any = None) -> bool:
    when = parseStamp(stamp) or datetime.now(timezone.utc)
    when = when.astimezone(timezone.utc)
    if when.date().isoformat() in HOLIDAYS:
        return False
    if when.weekday() >= 5:
        return False
    return any(start <= when.hour < end for start, end in PEAK_WINDOWS)


def rateFor(model: str | None, stamp: Any = None) -> tuple[dict[str, float], bool]:
    canonical = canonicalModel(model)
    if canonical in OPENROUTER_RATES:
        rates = OPENROUTER_RATES[canonical]
        return {"hit": rates["input"], "miss": rates["input"],
                "output": rates["output"]}, False
    peak = isPeak(stamp)
    factor = 1.0 if peak else 0.5
    rates = {key: value * factor for key, value in PEAK_RATES[canonical].items()}
    return rates, peak


def usageParts(usage: Any) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    prompt = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    hit = int(usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)
    miss = int(usage.get("prompt_cache_miss_tokens") or max(prompt - hit, 0))
    output = int(usage.get("completion_tokens") or 0)
    completion = usage.get("completion_tokens_details") or {}
    reasoning = int(completion.get("reasoning_tokens") or 0)
    return {"hit": hit, "miss": miss, "output": output, "reasoning": reasoning,
            "input": hit + miss}


def usageCost(usage: Any, stamp: Any = None, model: str | None = None) -> dict[str, Any] | None:
    """Price one cloud request; None when the upstream reported no usage."""
    parts = usageParts(usage)
    if parts is None:
        return None
    if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
        # upstream (OpenRouter) reported its own exact price: trust it over local rates
        details = usage.get("cost_details") or {}
        outputCost = float(details.get("upstream_inference_completions_cost") or 0.0)
        inputCost = float(details.get("upstream_inference_prompt_cost") or 0.0)
        return {
            "cost_usd": round(float(usage["cost"]), 6),
            "cost_hit_usd": 0.0,
            "cost_miss_usd": round(inputCost, 6),
            "cost_output_usd": round(outputCost, 6),
            "saved_usd": 0.0,
            "hit_tokens": parts["hit"],
            "miss_tokens": parts["miss"],
            "output_tokens": parts["output"],
            "input_tokens": parts["input"],
            "reasoning_tokens": parts["reasoning"],
            "hit_pct": round(parts["hit"] / parts["input"], 4) if parts["input"] else 0.0,
            "saved_pct": 0.0,
            "peak": False,
            "rate_model": canonicalModel(model),
            "upstream_cost": True,
        }
    rates, peak = rateFor(model, stamp)
    hitCost = parts["hit"] / 1e6 * rates["hit"]
    missCost = parts["miss"] / 1e6 * rates["miss"]
    outputCost = parts["output"] / 1e6 * rates["output"]
    cost = hitCost + missCost + outputCost
    naive = (parts["hit"] + parts["miss"]) / 1e6 * rates["miss"] + outputCost
    return {
        "cost_usd": round(cost, 6),
        "cost_hit_usd": round(hitCost, 6),
        "cost_miss_usd": round(missCost, 6),
        "cost_output_usd": round(outputCost, 6),
        "saved_usd": round(naive - cost, 6),
        "hit_tokens": parts["hit"],
        "miss_tokens": parts["miss"],
        "output_tokens": parts["output"],
        "input_tokens": parts["input"],
        "reasoning_tokens": parts["reasoning"],
        "hit_pct": round(parts["hit"] / parts["input"], 4) if parts["input"] else 0.0,
        "saved_pct": round(1 - cost / naive, 4) if naive else 0.0,
        "peak": peak,
        "rate_model": canonicalModel(model),
    }


def annotateCost(record: dict[str, Any], model: str | None = None) -> None:
    """Attach cost and token counts to a request record before it is logged."""
    response = record.get("response")
    usage = response.get("usage") if isinstance(response, dict) else None
    if usage is None and isinstance(response, dict):
        # non-streaming upstream replies keep usage inside the captured body
        body = response.get("body")
        if isinstance(body, dict):
            usage = body.get("usage")
    record["usage_missing"] = usage is None
    if record.get("route") == "cloud":
        record["cost"] = usageCost(usage, record.get("ts"),
                                   model or record.get("model_served"))
        return
    parts = usageParts(usage)
    record["cost"] = None if parts is None else {
        "cost_usd": 0.0, "cost_hit_usd": 0.0, "cost_miss_usd": 0.0,
        "cost_output_usd": 0.0, "saved_usd": 0.0,
        "hit_tokens": parts["hit"], "miss_tokens": parts["miss"],
        "output_tokens": parts["output"], "input_tokens": parts["input"],
        "reasoning_tokens": parts["reasoning"],
        "hit_pct": round(parts["hit"] / parts["input"], 4) if parts["input"] else 0.0,
        "saved_pct": 0.0, "peak": False, "rate_model": "local",
    }
