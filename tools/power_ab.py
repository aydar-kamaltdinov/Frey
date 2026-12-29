#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Compare whole-device energy for one change at a time.

    python3 tools/power_ab.py runs.csv [--reference-fps FPS] [--format tsv]

CSV header (work is optional):
    run,variant,function,order,seconds,frames,energy_j,slow_frames,work

Each row covers one matched window of a unique run. Supply integrated discharge
energy in joules and optionally a count of calls, draws or other units of work.
Keep the slow_frames column. Leave it blank for the whole intervention if the
exact counts are unavailable. A zero means no slow frames were observed.
Use one function label per intervention, A for baseline and B for replacement.
Number runs consecutively within each intervention in actual execution order.
Use independent ABBA or BAAB blocks. A single AB or BA pair is descriptive only.

Use the same scene, warm-up, frame boundaries, slow-frame definition, hardware,
power mode and profiling settings. Changing the code can change clocks, other
threads and the GPU. The result measures that intervention on the whole device.
"""
import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass


REQUIRED = {"run", "variant", "function", "order", "seconds", "frames", "energy_j", "slow_frames"}
BLOCKS = ("ABBA", "BAAB")
BLOCK_SIZE = len(BLOCKS[0])
CONFIDENCE_PERCENT = 95
NOTES = (
    "Deltas are B minus A. Negative energy deltas indicate savings for the whole device. "
    "They cannot isolate the absolute cost of a function.",
    "W_at_ref_fps scales J/frame by the reference FPS. It assumes unchanged energy per frame. "
    "Check FPS, work/frame and slow-frame share before interpreting savings.",
    "Check scene, starting temperature, charge, clocks, background load and profiler overhead. "
    "The CSV cannot establish that these match.",
    "Each independent ABBA or BAAB block contributes one mean of two paired deltas. "
    "SE describes the mean across blocks. The two-sided 95% interval describes the median "
    "across blocks. Missing uncertainty means too few independent repeats.",
)


@dataclass(frozen=True)
class Run:
    name: str
    variant: str
    order: int
    seconds: float
    frames: int
    joules: float
    slow: int | None
    work: int | None

    @property
    def fps(self):
        return self.frames / self.seconds

    def metrics(self, reference):
        per_frame = self.joules / self.frames
        values = {
            "W": self.joules / self.seconds,
            "J/frame": per_frame,
            "W_at_ref_fps": per_frame * reference,
            "FPS": self.fps,
        }
        if self.slow is not None:
            values["slow_frames"] = self.slow
            values["slow_%"] = 100 * self.slow / self.frames
        if self.work is not None:
            values["work/frame"] = self.work / self.frames
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"{self.name}: non-finite derived metric")
        return values


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"expected a finite positive number, got {value!r}")
    return number


def parse_run(row):
    if row["variant"] not in ("A", "B"):
        raise ValueError("variant must be A or B")
    if not row["run"] or not row["function"]:
        raise ValueError("run and function must be nonempty")
    order, frames = int(row["order"]), int(row["frames"])
    if order < 1 or frames < 1:
        raise ValueError("order and frames must be positive")
    slow = int(row["slow_frames"]) if row["slow_frames"] else None
    if slow is not None and not 0 <= slow <= frames:
        raise ValueError("slow_frames must be in [0, frames] or blank")
    work = int(row["work"]) if row.get("work") else None
    if work is not None and work < 0:
        raise ValueError("work must be a nonnegative count")
    return Run(row["run"], row["variant"], order, positive(row["seconds"]),
               frames, positive(row["energy_j"]), slow, work)


def read_runs(source):
    reader = csv.DictReader(source, strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or set(fields) - {"work"} != REQUIRED:
        raise ValueError("expected run,variant,function,order,seconds,frames,energy_j,slow_frames[,work]")
    groups = {}
    seen = set()
    for row in reader:
        try:
            if None in row or None in row.values():
                raise ValueError("wrong number of columns")
            row = {key: value.strip() for key, value in row.items()}
            run = parse_run(row)
            if run.name in seen:
                raise ValueError(f"duplicate run {run.name!r}")
            seen.add(run.name)
            groups.setdefault(row["function"], []).append(run)
        except ValueError as error:
            raise ValueError(f"line {reader.line_num}: {error}") from error
    if not groups:
        raise ValueError("no measurements")
    return groups


def pairs(function, runs):
    runs = sorted(runs, key=lambda run: run.order)
    if any(b.order != a.order + 1 for a, b in zip(runs, runs[1:])):
        raise ValueError(f"{function}: duplicate or missing order")
    if len({r.work is None for r in runs}) != 1:
        raise ValueError(f"{function}: supply work for every run or omit it throughout")
    if len({r.slow is None for r in runs}) != 1:
        raise ValueError(f"{function}: supply slow_frames for every run or leave it blank throughout")
    sequence = "".join(run.variant for run in runs)
    if sequence not in ("AB", "BA"):
        for i in range(0, len(runs), BLOCK_SIZE):
            if sequence[i:i + BLOCK_SIZE] not in BLOCKS:
                raise ValueError(f"{function}: expected ABBA or BAAB at order {runs[i].order}")
    # Never choose pairs based on the observed performance or reuse the middle run.
    return [(x, y) if x.variant == "A" else (y, x) for x, y in zip(runs[::2], runs[1::2])]


def flags(a, b):
    result = []
    if a.frames != b.frames:
        result.append("different frame counts")
    if a.seconds != b.seconds:
        result.append("different durations")
    if a.work is None:
        result.append("work unknown")
    elif a.work * b.frames != b.work * a.frames:
        result.append("different work/frame")
    if b.fps < a.fps:
        result.append("lower FPS")
    if a.slow is None:
        result.append("slow frames unknown")
    elif b.slow * a.frames > a.slow * b.frames:
        result.append("higher slow share")
    return result


def median_interval(values):
    """Exact sign-test interval for a population median of independent block effects.

    For rank k (zero-based), the two tails have probability at most
    2 * sum(C(n,i), i=0..k) / 2**n. Use the tightest ranks with total <= 1/20.
    Even the endpoints give less than 95% coverage below six blocks.
    """
    ordered = sorted(values)
    n = len(ordered)
    tail = 0
    interval = (None, None)
    for k in range(n // 2):
        tail += math.comb(n, k)
        if 2 * tail * 100 > (100 - CONFIDENCE_PERCENT) * 2 ** n:
            break
        interval = ordered[k], ordered[-1 - k]
    return interval


def compare(function, runs, reference=None):
    matched = pairs(function, runs)
    if reference is None:
        reference = statistics.mean(a.fps for a, _ in matched)
    details = []
    for a, b in matched:
        left, right = a.metrics(reference), b.metrics(reference)
        details.append((a, b, flags(a, b), left, right))
    summary = {}
    for metric in details[0][3]:
        left = [x[metric] for _, _, _, x, _ in details]
        right = [y[metric] for _, _, _, _, y in details]
        deltas = [b - a for a, b in zip(left, right)]
        blocks = [(x + y) / 2 for x, y in zip(deltas[::2], deltas[1::2])]
        se = statistics.stdev(blocks) / math.sqrt(len(blocks)) if len(blocks) > 1 else None
        median = statistics.median(blocks) if blocks else None
        summary[metric] = (statistics.mean(left), statistics.mean(right),
                           statistics.mean(deltas), se, median, *median_interval(blocks))
    return function, reference, details, summary


def fmt(value):
    return "" if value is None else f"{value:.8g}"


def tsv(reports, output):
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(["function", "scope", "A_run", "B_run", "order", "pairs", "blocks",
                     "ref_fps", "metric", "A", "B", "delta_B_A", "se", "median_delta",
                     "median_lo95", "median_hi95", "flags"])
    for function, reference, details, summary in reports:
        warnings = set()
        for a, b, issues, left, right in details:
            warnings.update(issues)
            for key, x in left.items():
                y = right[key]
                writer.writerow([function, "pair", a.name, b.name, "AB" if a.order < b.order else "BA",
                                 1, 0, fmt(reference), key, fmt(x), fmt(y), fmt(y - x),
                                 "", "", "", "", ", ".join(issues)])
        for key, values in summary.items():
            writer.writerow([function, "summary", "", "", "", len(details), len(details) // 2,
                             fmt(reference), key, *map(fmt, values), ", ".join(sorted(warnings))])


def markdown(reports, output):
    def line(text=""):
        print(text, file=output)

    def row(*cells):
        line("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")

    for function, reference, details, summary in reports:
        line(f"## {function}")
        line()
        line(f"{len(details)} adjacent pairs, {len(details) // 2} complete blocks, "
             f"reference {fmt(reference)} FPS.")
        line()
        row("A run", "B run", "Order", *["Δ " + k for k in summary], "Checks")
        row(*(["---"] * (len(summary) + 4)))
        for a, b, issues, left, right in details:
            row(a.name, b.name, "AB" if a.order < b.order else "BA",
                *[fmt(right[k] - left[k]) for k in summary], ", ".join(issues))
        line()
        row("Metric", "A mean", "B mean", "Mean Δ", "SE", "Median Δ", "Median low 95%", "Median high 95%")
        row(*(["---"] * 8))
        for key, values in summary.items():
            row(key, *map(fmt, values))
        line()
        row("Run", "Order", "Seconds", "Frames", "J", "Slow frames", "Work")
        row(*(["---"] * 7))
        for a, b, *_ in details:
            for run in sorted([a, b], key=lambda r: r.order):
                row(run.name, run.order, run.seconds, run.frames, run.joules,
                    run.slow if run.slow is not None else "",
                    run.work if run.work is not None else "")
        line()
    for note in NOTES:
        line("- " + note)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="measurement CSV path or - for stdin")
    parser.add_argument("--reference-fps", type=positive, help="default is the mean FPS of A per intervention")
    parser.add_argument("--format", choices=("markdown", "tsv"), default="markdown")
    args = parser.parse_args(argv)
    try:
        if args.csv == "-":
            groups = read_runs(sys.stdin)
        else:
            with open(args.csv, encoding="utf-8-sig", newline="") as source:
                groups = read_runs(source)
        reports = [compare(key, runs, args.reference_fps) for key, runs in groups.items()]
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    if args.format == "tsv":
        tsv(reports, sys.stdout)
        for note in NOTES:
            print(note, file=sys.stderr)
    else:
        markdown(reports, sys.stdout)


if __name__ == "__main__":
    main()
