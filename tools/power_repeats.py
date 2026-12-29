#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Compare cumulative Frey repeat counters from two paired runs.

    python3 tools/power_repeats.py capped/run.log stock/run.log 3600 4200

Both runs need FREY_HOT_FILE and identical unnamed FREY_SHOTS markers.
Choose the same FREY_SC_PC for both to count native conditional stores.
Counters measure events, never watts. Compare matched workloads first.
"""

import argparse
import csv
import sys
from pathlib import Path


PICKS = ("idle", "backoff", "memory", "fence", "retry", "stop")
REQUIRED = {"pick.no_dispatch", "wait.zero_miss", "miss.other", "gpu.wait", "gpu.retry",
            "gpu.same_wait", "gpu.draws", "pick.fence_continued", "pick.dispatch",
            *("pick." + kind for kind in PICKS)}


def store_fields(counts):
    return {key for key in counts if key.startswith("sc.")}


def validate(counts, where):
    missing = REQUIRED - counts.keys()
    if missing:
        raise ValueError(f"{where} missing {sorted(missing)}")
    if sum(counts["pick." + k] for k in PICKS) != counts["pick.no_dispatch"]:
        raise ValueError(f"{where} incomplete pick counts")
    if counts["wait.zero_miss"] != sum(v for k, v in counts.items() if k.startswith("miss.")):
        raise ValueError(f"{where} incomplete zero-timeout sites")
    if counts["pick.fence_continued"] > counts["pick.fence"]:
        raise ValueError(f"{where} more continuations than fence picks")
    if not counts["gpu.same_wait"] <= counts["gpu.retry"] <= counts["gpu.wait"]:
        raise ValueError(f"{where} inconsistent WAIT_REG_MEM counts")
    fields = store_fields(counts)
    if not fields:
        return
    selectors = [key for key in fields if key.startswith("sc.pc.")]
    # Earlier profiles lack a selector. Allow two complete legacy profiles
    # after checking FREY_SC_PC manually, never mix them with a tagged run.
    if len(selectors) > 1:
        raise ValueError(f"{where} multiple store selectors")
    for group in ("selected", "other"):
        prefix = f"sc.{group}."
        n = {key[len(prefix):]: value for key, value in counts.items() if key.startswith(prefix)}
        if not {"attempts", "success", "busy", "changed", "same_busy"} <= n.keys():
            raise ValueError(f"{where} incomplete store counts")
        if n["same_busy"] > n["busy"] or n["success"] + n["busy"] + n["changed"] > n["attempts"]:
            raise ValueError(f"{where} inconsistent store counts")


def delta(lines, start, end):
    if not 0 <= start < end:
        raise ValueError("expected 0 <= start < end")
    points = {start: {}, end: {}}
    for number, line in enumerate(lines, 1):
        if not line.startswith("repeat\t"):
            continue
        _, frame, name, text = line.rstrip("\r\n").split("\t")
        frame = int(frame)
        if frame not in points:
            continue
        if not name or not text.isdecimal() or name in points[frame]:
            raise ValueError(f"line {number} invalid or duplicate counter {name!r}")
        points[frame][name] = int(text)
    for frame, counts in points.items():
        validate(counts, f"frame {frame}")
    before, after = points[start], points[end]
    if store_fields(before) != store_fields(after):
        raise ValueError("store profiling changed during the interval")
    if before.keys() - after.keys() or any(after[key] < value for key, value in before.items()):
        raise ValueError("cumulative counters disappeared or decreased")
    result = {key: value - before.get(key, 0) for key, value in after.items()}
    validate(result, f"frames {start}..{end}")
    return result


def compare(first, second, frames, output):
    if store_fields(first) != store_fields(second):
        raise ValueError("store profiling is missing or uses different guest instructions")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(["counter", "a", "b", "a_per_frame", "b_per_frame", "delta_per_frame"])
    for key in sorted(first.keys() | second.keys()):
        if key.startswith("sc.pc."):
            continue
        a, b = first.get(key, 0), second.get(key, 0)
        writer.writerow([key, a, b, *(f"{value/frames:.6f}" for value in (a, b, b-a))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    pair = []
    for path in (args.a, args.b):
        try:
            with path.open(encoding="utf-8", errors="replace") as log:
                pair.append(delta(log, args.start, args.end))
        except (OSError, ValueError) as error:
            parser.error(f"{path} {error}")
    try:
        compare(*pair, args.end - args.start, sys.stdout)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
