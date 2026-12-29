#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Compare instruction and cycle samples on matched frames, by function.

    python3 tools/power_cycles.py --pair A/ins.tsv A/cycles.tsv B/ins.tsv B/cycles.tsv

Repeat --pair for more independent comparisons. Record both events in the
same run on each side. All counts are sampled events per frame. Minimum
deltas retain the weakest B minus A result across pairs for each event.
"""
import argparse
import csv
import sys
from pathlib import Path

if __package__:
    from .power_diff import load_profiles, read_counts
else:
    from power_diff import load_profiles, read_counts


def split(ai, ac, bi, bc):
    """Split the cycle change using the pooled cycles per instruction as reference."""
    if not min(ai, ac, bi, bc):
        # A missing PMU sample cannot establish a zero execution count or a CPI.
        return None, None, bc - ac
    volume = (bi - ai) * (ac + bc) / (ai + bi)
    return volume, bc - ac - volume, 0


def report(profiles, frames, out):
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["module", "function", "frames", "pairs", "A_instructions", "A_cycles",
                     "B_instructions", "B_cycles", "delta_instructions", "delta_cycles",
                     "min_delta_instructions", "min_delta_cycles", "cycles_volume",
                     "cycles_cpi", "cycles_unclassified", "complete_pairs"])
    rows = []
    pairs = len(profiles) // 4
    for key in set().union(*profiles):
        counts = [p[key][1] if key in p else 0 for p in profiles]
        columns = [counts[j::4] for j in range(4)]
        ai, ac, bi, bc = map(sum, columns)
        observations = list(zip(*columns))
        complete = sum(all(row) for row in observations)
        min_i = min(b - a for a, _, b, _ in observations)
        min_c = min(b - a for _, a, _, b in observations)
        values = [ai, ac, bi, bc, bi - ai, bc - ac, min_i * pairs, min_c * pairs,
                  *split(ai, ac, bi, bc)]
        fields = ["" if v is None else f"{v / (frames * pairs):.12g}" for v in values]
        rows.append((-min_i, -min_c, key, fields, complete))
    for _, _, key, fields, complete in sorted(rows):
        writer.writerow([*key, frames, pairs, *fields, complete])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=4, type=Path, action="append", required=True,
                        metavar=("A_INS", "A_CYCLES", "B_INS", "B_CYCLES"))
    args = parser.parse_args(argv)
    events = ("instructions", "cpu-cycles") * 2
    inputs = (item for pair in args.pair for item in zip(pair, events))
    frames, profiles = load_profiles(parser, inputs, read_counts)
    report(profiles, frames, sys.stdout)


if __name__ == "__main__":
    main()
