#!/usr/bin/env python3
"""Placement tests: which card qwen4 and Ornith may occupy in each mode.

    python3 test_router_placement.py

systemctl is replaced by a shell stub that records calls and tracks state, and
every engine port is pointed at a closed port, so the real GPUs and the real
units are never touched. The assertions are about the ORDER of starts and stops,
which is what actually keeps two engines off the same card.
"""

import os
import stat
import sys
import tempfile

import llama_model_router as r

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"ok   {name}")
        return
    FAILURES.append(name)
    print(f"FAIL {name} {detail}")


class Harness:
    """A Router whose systemctl is a state machine and whose ports always fail."""

    KEYS = ("SYSTEMCTL", "BIG_PORT", "FAST_PORT", "FIM_PORT", "QWEN4_BIG_PORT",
            "QWEN4_SMALL_PORT")

    def __init__(self) -> None:
        self.saved = {key: getattr(r, key) for key in self.KEYS}
        self.dir = tempfile.mkdtemp()
        self.state = os.path.join(self.dir, "state")
        self.calls = os.path.join(self.dir, "calls")
        open(self.state, "w").close()
        open(self.calls, "w").close()
        stub = os.path.join(self.dir, "systemctl")
        with open(stub, "w", encoding="utf-8") as handle:
            handle.write(f"""#!/bin/sh
state={self.state}
calls={self.calls}
echo "$@" >> "$calls"
if [ "$1" = "--user" ]; then shift; fi
case "$1" in
  is-active)
    grep -qx "$2" "$state" && echo active || echo inactive ;;
  start)
    echo "$2" >> "$state" ;;
  stop)
    grep -vx "$2" "$state" > "$state.tmp"
    mv "$state.tmp" "$state" ;;
esac
exit 0
""")
        os.chmod(stub, stat.S_IRWXU)
        r.SYSTEMCTL = stub
        for key in ("BIG_PORT", "FAST_PORT", "FIM_PORT", "QWEN4_BIG_PORT", "QWEN4_SMALL_PORT"):
            setattr(r, key, 1)
        self.router = r.Router()
        # health() would raise on the closed ports; the placement logic is what
        # is under test, not the engines.
        self.router.health = lambda port, timeout=180: None
        # the big model reports itself already loaded, so the /load wait loop is
        # skipped: this test is about card placement, not about the load itself
        self.router.big_is_sleeping = lambda: False
        self.router.big_activity = 0.0

    def active(self) -> set[str]:
        with open(self.state, encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}

    def order(self) -> list[str]:
        with open(self.calls, encoding="utf-8") as handle:
            return [line.strip().replace("--user ", "") for line in handle]

    def stop(self) -> None:
        for key, value in self.saved.items():
            setattr(r, key, value)


def scenario_shared(h: Harness) -> None:
    """Main loads: 3090 goes to the big model, qwen4 moves down, Ornith leaves."""
    with open(h.state, "w", encoding="utf-8") as handle:
        handle.write("\n".join([r.QWEN4_BIG_UNIT, r.SHARED_UNIT]) + "\n")
    h.router.mode = "fast"
    h.router.ensure_shared_and_big()
    active = h.active()
    check("shared: qwen4 left the 3090", r.QWEN4_BIG_UNIT not in active, str(sorted(active)))
    check("shared: qwen4 is on the 3060", r.QWEN4_SMALL_UNIT in active, str(sorted(active)))
    check("shared: Ornith left the 3060", r.SHARED_UNIT not in active, str(sorted(active)))
    check("shared: Ornith left the 3090", r.FAST_UNIT not in active, str(sorted(active)))
    check("shared: big server active", r.BIG_UNIT in active, str(sorted(active)))
    check("shared: mode is shared", h.router.mode == "shared", h.router.mode)
    order = h.order()
    check("shared: Ornith stopped before qwen4 moved down",
          order.index(f"stop {r.SHARED_UNIT}") < order.index(f"start {r.QWEN4_SMALL_UNIT}"),
          str(order))
    check("shared: qwen4 stopped before it was restarted elsewhere",
          order.index(f"stop {r.QWEN4_BIG_UNIT}") < order.index(f"start {r.QWEN4_SMALL_UNIT}"),
          str(order))
    check("shared: ready check is skipped on a repeat call",
          h.router.ensure_shared_and_big() is None and h.router.mode == "shared")


def scenario_fast(h: Harness) -> None:
    """Main unloads: qwen4 gets the 3090 back and Ornith returns to the 3060."""
    with open(h.state, "w", encoding="utf-8") as handle:
        handle.write("\n".join([r.QWEN4_SMALL_UNIT, r.BIG_UNIT]) + "\n")
    h.router.mode = "shared"
    h.router.restore_fast()
    active = h.active()
    check("fast: qwen4 left the 3060", r.QWEN4_SMALL_UNIT not in active, str(sorted(active)))
    check("fast: qwen4 owns the 3090", r.QWEN4_BIG_UNIT in active, str(sorted(active)))
    check("fast: Ornith serves the 3060", r.SHARED_UNIT in active, str(sorted(active)))
    check("fast: Ornith does not take the 3090", r.FAST_UNIT not in active, str(sorted(active)))
    check("fast: mode is fast", h.router.mode == "fast", h.router.mode)
    order = h.order()
    check("fast: qwen4 stopped before the 3090 start",
          order.index(f"stop {r.QWEN4_SMALL_UNIT}") < order.index(f"start {r.QWEN4_BIG_UNIT}"),
          str(order))
    check("fast: Ornith starts before qwen4 takes the 3090",
          order.index(f"start {r.SHARED_UNIT}") < order.index(f"start {r.QWEN4_BIG_UNIT}"),
          str(order))


def scenario_local_off(h: Harness) -> None:
    """The dashboard switch stops everything and leaves both cards free."""
    with open(h.state, "w", encoding="utf-8") as handle:
        handle.write("\n".join([r.QWEN4_BIG_UNIT, r.SHARED_UNIT, r.BIG_UNIT]) + "\n")
    h.router.stop_local_units()
    check("off: every unit stopped", h.active() == set(), str(sorted(h.active())))


def scenario_off_blocks(h: Harness) -> None:
    """With local off, a warm-up must not start a unit behind the switch."""
    saved = r.CONTROL_PATH
    control = os.path.join(h.dir, "router_models.json")
    with open(control, "w", encoding="utf-8") as handle:
        handle.write('{"local": false}')
    try:
        r.CONTROL_PATH = control
        before = len(h.order())
        h.router.warm_local()
        check("off: warm-up is skipped", len(h.order()) == before, str(h.order()[before:]))
        try:
            h.router.ensure_shared_and_big()
            check("off: a local switch is refused", False, "no error raised")
        except r.RouterError as error:
            check("off: a local switch is refused", "disabled" in str(error), str(error))
    finally:
        r.CONTROL_PATH = saved


def main() -> int:
    h = Harness()
    try:
        scenario_shared(h)
        scenario_fast(h)
        scenario_local_off(h)
        scenario_off_blocks(h)
    finally:
        h.stop()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        return 1
    print("all placement tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
