#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Compare complete power_profile.py --group function TSVs for the same frames.

    python3 tools/power_diff.py --a capped1.tsv capped2.tsv --b free1.tsv free2.tsv

Use independent runs with the same sampling event, period, workload and symbols.
Each run gets equal weight. Deltas are B minus A, sorted by absolute change in
millions of sampled events per frame. Share differences are percentage points.
An absent function contributes zero sampled events and is flagged. This does
not prove it never ran. SD is the sample standard deviation across runs on
each side, blank for one run. These counters measure activity, not energy.
"""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


EVENTS = {"cpu-cycles": "cycles", "instructions": "instructions"}
MILLION = 1_000_000


def read_counts(source, event):
    unit = EVENTS[event]
    reader = csv.reader(source, delimiter="\t", strict=True)
    header = ["module", "function", "samples", f"sampled_{unit}", f"{unit}_per_frame", "share_pct"]
    if next(reader, None) != header:
        raise ValueError(f"expected a {event} function profile")
    rows = {}
    for module, name, hits, count, rate, share in reader:
        key = module, name
        if key in rows:
            raise ValueError(f"duplicate function {key}")
        hits, count, rate, share = int(hits), int(count), float(rate), float(share)
        if not (0 < hits <= count and 0 <= rate < math.inf and 0 <= share <= 100):
            raise ValueError(f"invalid values at row {reader.line_num}")
        rows[key] = hits, count, rate, share
    if not rows:
        raise ValueError("empty profile")

    # The TSV omits frame count. The largest count has the smallest relative
    # rounding error. Verify its inferred denominator against every row using
    # the exact decimal precision emitted by power_profile.report.
    _, count, rate, _ = max(rows.values(), key=lambda row: row[1])
    frames = round(count / rate) if rate else 0
    total = sum(row[1] for row in rows.values())
    for key, (hits, count, rate, share) in rows.items():
        if not frames or round(count / frames, 3) != rate:
            raise ValueError(f"inconsistent events per frame for {key}")
        if round(100 * count / total, 5) != share:
            raise ValueError(f"inconsistent share for {key}, use the full profile")
    return frames, rows


def read_profile(source, event):
    frames, rows = read_counts(source, event)
    total = sum(row[1] for row in rows.values())
    return frames, {key: (hits, count / frames / MILLION, 100 * count / total)
                    for key, (hits, count, _, _) in rows.items()}


def side(profiles, key):
    values = [profile.get(key, (0, 0, 0)) for profile in profiles]
    hits, rates, shares = zip(*values)
    seen = sum(n > 0 for n in hits)
    spread = statistics.stdev(rates) if len(values) > 1 else None
    return statistics.mean(rates), statistics.mean(shares), spread, seen, sum(hits)


def report(a, b, frames, event, out):
    unit = f"M{EVENTS[event]}_per_frame"
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["module", "function", "frames", "A_runs", "B_runs",
                     f"A_{unit}", f"B_{unit}", f"delta_{unit}",
                     "A_share_pct", "B_share_pct", "delta_share_pp",
                     f"A_sd_{unit}", f"B_sd_{unit}", "A_seen", "B_seen",
                     "A_samples", "B_samples", "flags"])
    rows = []
    for key in set().union(*a, *b):
        x, sx, sd_x, seen_x, hits_x = side(a, key)
        y, sy, sd_y, seen_y, hits_y = side(b, key)
        flags = []
        for label, seen, n in (("A", seen_x, len(a)), ("B", seen_y, len(b))):
            if seen < n:
                flags.append(f"{label}_absent" if not seen else f"{label}_partial")
        values = (x, y, y - x, sx, sy, sy - sx, sd_x, sd_y)
        fields = ["" if v is None else f"{v:.9g}" for v in values]
        rows.append((-abs(y - x), key, [*key, frames, len(a), len(b), *fields,
                                        seen_x, seen_y, hits_x, hits_y, ",".join(flags)]))
    for _, _, row in sorted(rows):
        writer.writerow(row)


def load_profiles(parser, inputs, reader=read_profile):
    profiles = []
    frames = None
    seen = set()
    for path, event in inputs:
        try:
            identity = path.resolve()
            if identity in seen:
                raise ValueError("profile reused")
            seen.add(identity)
            with path.open(encoding="utf-8-sig", newline="") as source:
                count, profile = reader(source, event)
            if frames is not None and count != frames:
                raise ValueError(f"expected {frames} frames, found {count}")
            frames = count
            profiles.append(profile)
        except (OSError, ValueError, OverflowError, csv.Error) as error:
            parser.error(f"{path}: {error}")
    return frames, profiles


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, action="extend", nargs="+", required=True,
                        metavar="TSV", help="baseline profiles")
    parser.add_argument("--b", type=Path, action="extend", nargs="+", required=True,
                        metavar="TSV", help="comparison profiles")
    parser.add_argument("--event", choices=EVENTS, default="cpu-cycles")
    args = parser.parse_args(argv)
    frames, profiles = load_profiles(parser, ((path, args.event) for path in args.a + args.b))
    report(profiles[:len(args.a)], profiles[len(args.a):], frames, args.event, sys.stdout)


if __name__ == "__main__":
    main()
