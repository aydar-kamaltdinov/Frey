# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic samples for the Frey CPU and energy profile."""
import csv
import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock

if __package__:
    from . import power_profile as pp
else:
    import power_profile as pp


DUMP = """    clockid 1
record sample: type 9, misc 0x2, size 56
  sample_type: 0x1c7
  ip 0x550000
  pid 1, tid 27
  time 200
  id 1000
  cpu 6, res 0
  period 300
"""
REPORT = """sample:
  event_type: cpu-cycles
  time: 200
  event_count: 300
  thread_id: 27
  thread_name: frey-cpu-1
  vaddr_in_file: 10
  file: /bin/frey-run
  symbol: *frey-run[+10]
"""


class PowerProfile(unittest.TestCase):
    def setUp(self):
        self.native = pp.Native("00000010 00000008 t queue::prepare\n")
        self.guest = Mock()
        self.guest.lookup.return_value = None
        self.bounds = SimpleNamespace(start_ns=200, end_ns=300)
        self.sample = next(pp.joined(pp.raw_samples(DUMP), REPORT))

    def test_instruction_and_thread(self):
        self.assertEqual(self.sample[:5], (200, "frey-cpu-1", 6, 300, 0x550000))
        self.assertEqual(pp.resolve(0x550000, self.sample[-1], self.native, self.guest),
                         ("frey-run", "queue::prepare", ""))
        self.assertEqual(self.native.lookup(0x18), "[unresolved]")
        self.assertEqual(self.native.lookup(0xf), "[unresolved]")

    def test_bad_recordings(self):
        for text in [DUMP + DUMP, DUMP.replace("clockid 1", "clockid 7"),
                     DUMP + "    record_stat = kernelspace_lost_records=1"]:
            with self.assertRaises(ValueError):
                pp.raw_samples(text)
        for text in [REPORT.replace("cpu-cycles", "instructions"), "",
                     REPORT.replace("300", "100")]:
            with self.assertRaises(ValueError):
                list(pp.joined(pp.raw_samples(DUMP), text))

    def test_same_time_different_threads(self):
        raw = pp.raw_samples(DUMP + DUMP.replace("tid 27", "tid 30"))
        self.assertEqual(len(list(pp.joined(raw, REPORT.replace("27", "30") + REPORT))), 2)

    def test_select_pmu_event_by_id_when_period_and_timestamp_match(self):
        headers = ("  event_attr: for event type cpu-cycles\n  ids: 1000 1001\n"
                   "  event_attr: for event type instructions\n  ids: 1002 1003\n")
        dump = headers + DUMP + DUMP.replace("id 1000", "id 1003").replace("0x550000", "0x660000")
        report = REPORT.replace("cpu-cycles", "instructions") + REPORT
        for event, ip in [("cpu-cycles", 0x550000), ("instructions", 0x660000)]:
            row, = pp.joined(pp.raw_samples(dump, event), report, event)
            self.assertEqual(row[4], ip)
        out = io.StringIO()
        pp.report({("lib", "func", "", "worker", 6, 300): 1}, 3, "function", out, "instructions")
        result, = csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t")
        self.assertEqual(result["instructions_per_frame"], "100.000")
        self.assertNotIn("sampled_cycles", result)

    def test_short_lived_thread_not_in_report(self):
        raw = pp.raw_samples(DUMP + DUMP.replace("tid 27", "tid 30"))
        with redirect_stderr(io.StringIO()) as warnings:
            known, other = pp.joined(raw, REPORT)
        self.assertIn("1 raw samples", warnings.getvalue())
        self.assertEqual(known[1], "frey-cpu-1")
        self.assertEqual(other[:5], (200, "tid 30", 6, 300, 0x550000))
        self.assertEqual(other[-1]["file"], "[unknown]")
        with self.assertRaises(ValueError):
            pp.raw_samples("  event_attr: for event type instructions\n" + DUMP)

    def test_device_association_reverses_for_a_quieter_function(self):
        sec = pp.NS_PER_SECOND
        bounds = SimpleNamespace(start_ns=0, end_ns=4 * sec, max_gap_ms=500)
        # Trapezoids give means 5, 7, 7, 5 W.
        points = [(n * sec // 2, w) for n, w in enumerate([5, 5, 5, 9, 5, 9, 5, 5, 5])]
        screen = pp.Screen(bounds, points, 2)
        for i in range(4):
            screen.add(i * sec, ("jit", "fixed"), 100)
            screen.add(i * sec, ("jit", "up" if i in (1, 2) else "down"), 1_000_000)
        out = io.StringIO()
        screen.write(out)
        up, fixed, down = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
        self.assertEqual(up["function"], "up")
        self.assertEqual(float(up["extra_Mcycles_s_when_higher_W"]), 1)
        self.assertEqual(float(up["device_delta_W_when_busier"]), 2)
        self.assertEqual(up["same_direction"], "2")
        self.assertEqual(fixed["device_delta_W_when_busier"], "")
        self.assertEqual(float(down["device_delta_W_when_busier"]), -2)
        with self.assertRaises(ValueError):
            pp.Screen(bounds, points, 4)

    def test_window_denominator_and_jit(self):
        self.guest.lookup.side_effect = lambda ip: ("approx .pdata sub_40", "00000044") if ip == 0x550000 else None
        kernel = dict(file="[kernel.kallsyms]", symbol="*[kernel.kallsyms][+fd]")
        samples = [self.sample, (240, "other", 2, 100, 0xfd, kernel),
                   (300, "other", 2, 300, 0xfd, kernel)]
        rows = pp.profile(samples, self.bounds, self.native, self.guest)
        out = io.StringIO()
        pp.report(rows, 2, "detail", out)
        guest, kernel = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
        self.assertEqual(guest["block"], "00000044")
        self.assertEqual(float(guest["share_pct"]), 75)
        self.assertEqual(float(guest["cycles_per_frame"]), 150)
        self.assertEqual(kernel["function"], "[unresolved]")
        with self.assertRaises(ValueError):
            pp.profile(samples[:-1], self.bounds, self.native, self.guest)


if __name__ == "__main__":
    unittest.main()
