#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Integrate whole-device discharge between two actual frey-run frame markers.

    python3 tools/power_window.py run.log gauge.tsv 3600 4250

Use unnamed FREY_SHOTS markers and power_sample.c from the same run. Both
timestamps use CLOCK_MONOTONIC. Negative battery current means discharge.
The reported sample count includes the real readings bracketing the window.
The largest gap is measured before clipping, including at the edges.

The default output is JSON. For one power_ab.py row add
    --csv --run ID --variant A --function LABEL --order 1
Only supply --slow-frames when measured over these exact frames. The CSV
leaves this count blank if it is unknown.
"""
import argparse
import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path, PureWindowsPath


NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000
PICOWATTS_PER_WATT = 1_000_000_000_000  # µA × µV = pW
GAUGE_FIELDS = ["monotonic_ns", "current_ua", "voltage_uv"]
FRAME_CLOCK = re.compile(r"frame clock ([0-9]+) monotonic_ns ([0-9]+)")
OPEN_SUCCESS = re.compile(r'open "(.+?)(?: \(root [0-9A-Fa-f]+\))?" -> 00000000 at \d+\.\d+ s')


@dataclass(frozen=True)
class Window:
    start_ns: int
    end_ns: int
    seconds: float
    frames: int
    energy_j: float
    watts: float
    fps: float
    max_gap_ms: float
    samples: int


def frame_bounds(path: Path, start: int, end: int, *, require_open: str | None = None) -> tuple[int, int]:
    if not 0 <= start < end:
        raise ValueError("expected 0 <= start < end")
    if require_open is not None and (not require_open or PureWindowsPath(require_open).name != require_open):
        raise ValueError("--require-open expects a guest file basename")
    # The guest file log is printed at shutdown. Its position relative to the
    # frame markers says nothing about when the file was opened.
    opened = require_open is None
    clocks = {}
    previous_frame = previous_ns = -1
    with path.open(encoding="utf-8", errors="replace") as log:
        for number, line in enumerate(log, 1):
            line = line.strip()
            if not opened and (entry := OPEN_SUCCESS.fullmatch(line)):
                opened = PureWindowsPath(entry[1]).name.casefold() == require_open.casefold()
            if not line.startswith("frame clock"):
                continue
            match = FRAME_CLOCK.fullmatch(line)
            if not match:
                raise ValueError(f"{path}:{number}: malformed frame clock")
            frame, stamp = map(int, match.groups())
            if frame <= previous_frame or stamp <= previous_ns:
                raise ValueError(f"{path}:{number}: frames and clocks must increase strictly")
            previous_frame, previous_ns = frame, stamp
            if frame in (start, end):
                clocks[frame] = stamp
    if not opened:
        raise ValueError(f"{path}: no successful guest open of {require_open!r} in this run")
    for frame in (start, end):
        if frame not in clocks:
            raise ValueError(f"{path}: missing clock for actual frame {frame}")
    return clocks[start], clocks[end]


def readings(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter="\t", strict=True)
        header = next(reader, [])
        if header[:len(GAUGE_FIELDS)] != GAUGE_FIELDS:
            raise ValueError(f"{path}: expected power_sample TSV header")
        previous = -1
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{where}: wrong number of gauge fields")
            try:
                stamp, current, voltage = map(int, row[:len(GAUGE_FIELDS)])
            except ValueError as error:
                raise ValueError(f"{where}: expected integer gauge values") from error
            if stamp <= previous:
                raise ValueError(f"{where}: gauge clocks must increase strictly from a nonnegative time")
            previous = stamp
            if voltage <= 0:
                raise ValueError(f"{where}: expected positive battery voltage")
            yield stamp, -current * voltage / PICOWATTS_PER_WATT


def window(log_path: Path, gauge_path: Path, start: int, end: int, *, require_open: str | None = None) -> Window:
    """Interpolate instantaneous power linearly, without extrapolating either edge."""
    start_ns, end_ns = frame_bounds(log_path, start, end, require_open=require_open)
    energy, max_gap_ns, samples = integrate(readings(gauge_path), start_ns, end_ns)
    seconds = (end_ns - start_ns) / NS_PER_SECOND
    frames = end - start
    return Window(start_ns, end_ns, seconds, frames, energy, energy / seconds,
                  frames / seconds, max_gap_ns / NS_PER_MS, samples)


def integrate(points, start_ns: int, end_ns: int):
    """Return joules, largest gap in ns and number of readings, including edges."""
    if start_ns >= end_ns:
        raise ValueError("empty power interval")
    segments = []
    covered_ns = max_gap_ns = 0
    for (a, power_a), (b, power_b) in pairwise(points):
        left, right = max(a, start_ns), min(b, end_ns)
        if right <= left:
            continue
        if power_a <= 0 or power_b <= 0:
            raise ValueError(f"battery not discharging in interval {a}..{b} ns")
        # Subtract integer clock values before converting to fractional seconds.
        gap = b - a
        change = power_b - power_a
        first = power_a + change * ((left - a) / gap)
        last = power_a + change * ((right - a) / gap)
        segments.append((first + last) / 2 * (right - left) / NS_PER_SECOND)
        covered_ns += right - left
        max_gap_ns = max(max_gap_ns, gap)
    if covered_ns != end_ns - start_ns:
        raise ValueError("gauge readings must cover both frame clocks")
    return math.fsum(segments), max_gap_ns, len(segments) + 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("gauge", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--require-open", metavar="BASENAME",
                        help="require a successful guest open anywhere in this run (case insensitive)")
    parser.add_argument("--csv", action="store_true", help="emit one measurement for power_ab.py")
    parser.add_argument("--run")
    parser.add_argument("--variant", choices=("A", "B"))
    parser.add_argument("--function")
    parser.add_argument("--order", type=int)
    parser.add_argument("--slow-frames", type=int, help="measured count in this exact window, blank if omitted")
    parser.add_argument("--work", type=int, help="optional measured count of units of work")
    parser.add_argument("--no-header", action="store_true", help="omit the CSV header for subsequent rows")
    args = parser.parse_args(argv)
    try:
        result = window(args.log, args.gauge, args.start, args.end, require_open=args.require_open)
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    metadata = (args.run, args.variant, args.function, args.order)
    if not args.csv:
        if args.no_header or any(value is not None for value in (*metadata, args.slow_frames, args.work)):
            parser.error("measurement metadata and --no-header require --csv")
        print(json.dumps(asdict(result)))
        return
    if None in metadata:
        parser.error("--csv requires --run, --variant, --function and --order")
    if not args.run.strip() or not args.function.strip() or args.order < 1:
        parser.error("run and function must be nonempty and order must be positive")
    if args.slow_frames is not None and not 0 <= args.slow_frames <= result.frames:
        parser.error("--slow-frames must be between zero and the frame count")
    if args.work is not None and args.work < 0:
        parser.error("--work must be nonnegative")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not args.no_header:
        writer.writerow(("run", "variant", "function", "order", "seconds", "frames",
                         "energy_j", "slow_frames", "work"))
    writer.writerow((args.run, args.variant, args.function, args.order, result.seconds,
                     result.frames, result.energy_j, args.slow_frames, args.work))


if __name__ == "__main__":
    main()
