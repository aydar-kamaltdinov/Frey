#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Join Android simpleperf samples, Frey maps and battery readings.

Select cpu-cycles or instructions on CLOCK_MONOTONIC. Only exclusive samples
are counted. Never apportion device watts according to CPU sample shares.
See power_ab.py for measuring the effect of replacing one function.
"""
import argparse
import csv
import re
import subprocess
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

if __package__:
    from .power_symbols import GuestMap
    from .power_window import NS_PER_SECOND, integrate, readings, window
else:
    from power_symbols import GuestMap
    from power_window import NS_PER_SECOND, integrate, readings, window


EVENTS = {"cpu-cycles": "cycles", "instructions": "instructions"}


def raw_samples(dump, event="cpu-cycles"):
    """The dump has absolute JIT IPs. report-sample has DSO-relative addresses."""
    result = {}
    monotonic = False
    sample = None
    attribute = None
    id_events = {}
    for line in dump.splitlines():
        if "event_attr: for event type " in line:
            attribute = line.split()[-1]
            if attribute not in EVENTS:
                raise ValueError(f"unsupported event {attribute}")
        if line.startswith("  ids:"):
            for value in line.split()[1:]:
                id_events[int(value)] = attribute
        if line.startswith("record sample:"):
            sample = {}
        elif line.startswith("record "):
            sample = None
        elif line.strip() in ("clockid = monotonic", "clockid 1"):
            monotonic = True
        elif "record_stat =" in line:
            if any(int(v) for v in re.findall(r"lost_\w+=(\d+)", line)):
                raise ValueError(f"lost perf records: {line.strip()}")
        elif sample is not None:
            field = line.split()
            if line.startswith("  ip "):
                sample["ip"] = int(field[1], 16)
            elif line.startswith("  pid "):
                sample["tid"] = int(field[3])
            elif line.startswith("  time "):
                sample["time"] = int(field[1])
            elif line.startswith("  id "):
                sample["id"] = int(field[1])
            elif line.startswith("  cpu "):
                sample["cpu"] = int(field[1].rstrip(","))
            elif line.startswith("  period "):
                kind = id_events[sample["id"]] if id_events else attribute or "cpu-cycles"
                if kind != event:
                    sample = None
                    continue
                key = sample["tid"], sample["time"]
                if key in result:
                    raise ValueError(f"duplicate sample {key}")
                result[key] = sample["ip"], sample["cpu"], int(field[1])
                sample = None
    if not monotonic or not result:
        raise ValueError("need simpleperf samples on CLOCK_MONOTONIC")
    return result


def joined(raw, report, event="cpu-cycles"):
    entries = ("\n" + report).split("\nsample:\n")[1:]
    if not entries:
        raise ValueError("no simpleperf sample report")
    threads = {}
    for entry in entries:
        data = dict(line.strip().split(": ", 1) for line in entry.splitlines() if ": " in line)
        if data["event_type"] != event:
            continue
        key = int(data["thread_id"]), int(data["time"])
        ip, cpu, cycles = raw.pop(key)
        if cycles <= 0 or cycles != int(data["event_count"]):
            raise ValueError(f"inconsistent period for sample {key}")
        threads[key[0]] = data["thread_name"]
        yield key[1], data["thread_name"], cpu, cycles, ip, data
    if not threads:
        raise ValueError(f"missing report for {event}")
    if raw:
        # A short-lived thread can appear in dump but have no entry in
        # report-sample. Preserve its period, CPU, time and JIT lookup. Never
        # guess a native module from a nearby address or drop those cycles.
        print(f"Warning: {len(raw)} raw samples without report metadata", file=sys.stderr)
        for (tid, stamp), (ip, cpu, cycles) in raw.items():
            if cycles <= 0:
                raise ValueError("invalid raw sample period")
            yield (stamp, threads.get(tid, f"tid {tid}"), cpu, cycles, ip,
                   {"file": "[unknown]", "symbol": "[unresolved]"})


class Native:
    """llvm-nm symbols from the matching unstripped executable."""

    def __init__(self, nm):
        by_start = {}
        for line in nm.splitlines():
            fields = line.split(maxsplit=3)
            if len(fields) == 4 and fields[2] in ("t", "T", "w", "W"):
                start, size = (int(s, 16) for s in fields[:2])
                if size and (start not in by_start or size > by_start[start][0]):
                    by_start[start] = size, fields[3]
        if not by_start:
            raise ValueError("no text symbols, use the matching unstripped executable")
        self.starts = sorted(by_start)
        self.names = by_start

    def lookup(self, addr):
        index = bisect_right(self.starts, addr) - 1
        if index >= 0:
            start = self.starts[index]
            size, name = self.names[start]
            if addr < start + size:
                return name
        return "[unresolved]"


def resolve(ip, data, native, guest):
    mapped = guest.lookup(ip)
    if mapped:
        return "guest", *mapped
    file = Path(data["file"]).name
    if file == "frey-run":
        return file, native.lookup(int(data["vaddr_in_file"], 16)), ""
    name = data["symbol"]
    if name.startswith("*") or name.startswith("[unknown"):
        name = "[unresolved]"
    return file, name, ""


def profile(samples, bounds, native, guest, screen=None):
    """Keep unknown, driver and kernel samples in the denominator."""
    first = last = None
    rows = Counter()
    for stamp, thread, cpu, cycles, ip, data in samples:
        first = stamp if first is None else min(stamp, first)
        last = stamp if last is None else max(stamp, last)
        if bounds.start_ns <= stamp < bounds.end_ns:
            module, name, block = resolve(ip, data, native, guest)
            rows[module, name, block, thread, cpu, cycles] += 1
            if screen is not None:
                screen.add(stamp, (module, name), cycles)
    if not rows or first > bounds.start_ns or last < bounds.end_ns:
        raise ValueError(f"perf samples {first}..{last} do not bracket "
                         f"frame clocks {bounds.start_ns}..{bounds.end_ns}")
    return rows


class Screen:
    """Compare adjacent equal-time bins within a single phase, without overlapping pairs.

    Rank by extra cycles/s in the higher-power half, averaged over *all* pairs.
    For each function, report the mean device W difference between its busier
    and quieter half. Ties in activity carry no directional information.
    Co-scheduled work and changing clocks can produce the same association.
    """

    def __init__(self, bounds, points, pairs):
        span = bounds.end_ns - bounds.start_ns
        bins = 2 * pairs
        if pairs < 1 or span / bins <= bounds.max_gap_ms * 1_000_000:
            raise ValueError("use positive pair count and bins wider than the largest gauge gap")
        # Round boundaries down to ns. Equal exposure to within one nanosecond.
        self.edges = [bounds.start_ns + span * i // bins for i in range(bins + 1)]
        self.seconds = span / bins / NS_PER_SECOND
        self.power = []
        for a, b in zip(self.edges, self.edges[1:]):
            energy, _, _ = integrate(points, a, b)
            self.power.append(energy * NS_PER_SECOND / (b - a))
        self.activity = [Counter() for _ in self.power]
        self.hits = Counter()

    def add(self, stamp, key, cycles):
        self.activity[bisect_right(self.edges, stamp) - 1][key] += cycles
        self.hits[key] += 1

    def write(self, out):
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["module", "function", "samples", "pairs", "unequal_activity_pairs",
                         "same_direction", "extra_Mcycles_s_when_higher_W", "device_delta_W_when_busier"])
        extra, delta, changed, same = Counter(), Counter(), Counter(), Counter()
        pairs = len(self.activity) // 2
        for i in range(0, len(self.power), 2):
            first, second = self.activity[i:i + 2]
            dw = self.power[i + 1] - self.power[i]
            for key in first.keys() | second.keys():
                dc = second[key] - first[key]
                extra[key] += dc * ((dw > 0) - (dw < 0))
                if dc:
                    changed[key] += 1
                    delta[key] += dw if dc > 0 else -dw
                    same[key] += int(dc * dw > 0)
        for key, cycles in sorted(extra.items(), key=lambda item: (-item[1], item[0])):
            mean_w = f"{delta[key] / changed[key]:.5f}" if changed[key] else ""
            writer.writerow([*key, self.hits[key], pairs, changed[key], same[key],
                             f"{cycles / pairs / self.seconds / 1e6:.5f}", mean_w])


def report(rows, frames, group, out, event="cpu-cycles"):
    aggregated = Counter()
    hits = Counter()
    for (module, name, block, thread, cpu, cycles), count in rows.items():
        key = {"function": (module, name), "thread": (thread,), "module": (module,),
               "detail": (module, name, block, thread, cpu)}[group]
        aggregated[key] += cycles * count
        hits[key] += count
    keys = {"function": ["module", "function"], "thread": ["thread"], "module": ["module"],
            "detail": ["module", "function", "block", "thread", "cpu"]}
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    unit = EVENTS[event]
    writer.writerow([*keys[group], "samples", f"sampled_{unit}", f"{unit}_per_frame", "share_pct"])
    total = sum(aggregated.values())
    for key, cycles in aggregated.most_common():
        writer.writerow([*key, hits[key], cycles, f"{cycles / frames:.3f}",
                         f"{100 * cycles / total:.5f}"])


def output(*args):
    return subprocess.check_output(args, text=True, errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="contains run.log, gauge.tsv, guest.tsv and map")
    parser.add_argument("perf", type=Path, help="simpleperf record file from that run")
    parser.add_argument("executable", type=Path, help="matching unstripped frey-run")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--simpleperf", default="simpleperf")
    parser.add_argument("--nm", default="llvm-nm")
    parser.add_argument("--event", choices=EVENTS, default="cpu-cycles")
    parser.add_argument("--group", default="function", choices=["function", "module", "thread", "detail"])
    parser.add_argument("--screen-pairs", type=int, help="screen functions using N adjacent pairs of "
                        "equal-time bins. Reports association with device power, not savings")
    args = parser.parse_args()
    base = args.directory
    try:
        bounds = window(base / "run.log", base / "gauge.tsv", args.start, args.end)
        screen = None
        if args.screen_pairs is not None:
            if args.group != "function" or args.event != "cpu-cycles":
                raise ValueError("screening groups cpu-cycles by function")
            screen = Screen(bounds, list(readings(base / "gauge.tsv")), args.screen_pairs)
        maps = [base / "map", *(p for p in base.glob("map.*") if p.suffix[1:].isdigit())]
        guest = GuestMap(maps, base / "guest.tsv")
        native = Native(output(args.nm, "--demangle", "-S", "--defined-only", args.executable))
        raw = raw_samples(output(args.simpleperf, "dump", "-i", args.perf), args.event)
        samples = joined(raw, output(args.simpleperf, "report-sample", "-i", args.perf), args.event)
        rows = profile(samples, bounds, native, guest, screen)
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError, csv.Error) as err:
        parser.error(str(err))
    print(f"Device: {bounds.watts:.4f} W, {1000 * bounds.energy_j / bounds.frames:.3f} mJ/frame, "
          f"{bounds.fps:.3f} FPS, max gauge gap {bounds.max_gap_ms:.2f} ms. "
          f"Process: {sum(rows.values())} {args.event} samples.", file=sys.stderr)
    if screen is None:
        report(rows, bounds.frames, args.group, sys.stdout, args.event)
    else:
        print(f"Adjacent {screen.seconds:.3f} s bins. Device associations only. "
              "Use matched A/B tests for intervention effects.", file=sys.stderr)
        screen.write(sys.stdout)


if __name__ == "__main__":
    main()
