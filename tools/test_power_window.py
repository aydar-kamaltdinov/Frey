# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic frame clocks and discharge traces for the offline energy tool."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

if __package__:
    from . import power_ab, power_window
else:
    import power_ab
    import power_window


HEADER = "monotonic_ns\tcurrent_ua\tvoltage_uv\t/sys/extra\n"
LOG = """mark at frame 10 (asked 9) after 0.500000 s (cpu 1.000000 s)
frame clock 10 monotonic_ns 500000000
other output
frame clock 55 monotonic_ns 2000000000
shot end at frame 56 (asked 56) after 2.03 s (cpu 4.07 s)
"""


class PowerWindowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "run.log"
        self.gauge = Path(directory.name) / "gauge.tsv"
        self.log.write_text(LOG, encoding="utf-8")
        self.write_samples((0, -500000, 4000000), (1000000000, -1000000, 4000000),
                           (3000000000, -1000000, 2000000))

    def write_samples(self, *samples):
        rows = (f"{stamp}\t{current}\t{voltage}\t45\n" for stamp, current, voltage in samples)
        self.gauge.write_text(HEADER + "".join(rows), encoding="utf-8")

    def measure(self, start=10, end=55):
        return power_window.window(self.log, self.gauge, start, end)

    def test_irregular_sampling_clips_both_edges(self):
        # 2, 4 and 2 W at 0, 1 and 3 s. Both clipped edges are 3 W.
        result = self.measure()
        self.assertEqual((result.start_ns, result.end_ns), (500000000, 2000000000))
        self.assertEqual((result.seconds, result.frames, result.fps), (1.5, 45, 30))
        self.assertEqual((result.energy_j, result.watts), (5.25, 3.5))
        self.assertEqual((result.samples, result.max_gap_ms), (3, 2000))

    def test_both_edges_in_one_gap_use_linear_power(self):
        # Both endpoints have different current and voltage, but equal power.
        self.write_samples((0, -1000000, 4000000), (3000000000, -2000000, 2000000))
        result = self.measure()
        self.assertEqual((result.energy_j, result.samples, result.max_gap_ms), (6, 2, 3000))

    def test_exact_edges_exclude_neighbouring_intervals(self):
        self.write_samples((0, -100000, 4000000), (500000000, -1000000, 4000000),
                           (2000000000, -1500000, 4000000), (6000000000, -100000, 4000000))
        result = self.measure()
        self.assertEqual((result.watts, result.samples, result.max_gap_ms), (5, 2, 1500))

    def test_large_integer_clock_does_not_lose_small_differences(self):
        base = 1 << 60
        self.log.write_text(f"frame clock 10 monotonic_ns {base + 1}\n"
                            f"frame clock 55 monotonic_ns {base + 3}\n", encoding="utf-8")
        self.gauge.write_text("monotonic_ns\tcurrent_ua\tvoltage_uv\n"
                              f"{base}\t-250000\t4000000\n"
                              f"{base + 4}\t-750000\t4000000\n", encoding="utf-8")
        result = self.measure()
        self.assertEqual((result.seconds, result.energy_j), (2e-9, 4e-9))

    def test_actual_frame_required_and_named_shot_has_no_clock(self):
        for start, end in ((9, 55), (10, 56), (10, 10), (55, 10), (-1, 55)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                self.measure(start, end)

    def test_ambiguous_or_damaged_markers_fail(self):
        for text in ("55 monotonic_ns 3000000000", "50 monotonic_ns 3000000000",
                     "60 monotonic_ns 2000000000", "60 monotonic_ns 100", "60 bad"):
            self.log.write_text(LOG + f"frame clock {text}\n", encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.measure()

    def test_no_extrapolation_or_reordered_gauge_clocks(self):
        for clocks in ((), (500000000,), (500000001, 2000000000), (0, 1999999999),
                       (0, 0, 2000000000), (0, 2000000000, 10), (-1, 2000000000)):
            self.write_samples(*[(stamp, -1000000, 4000000) for stamp in clocks])
            with self.subTest(clocks=clocks), self.assertRaises(ValueError):
                self.measure()

    def test_non_discharge_or_invalid_voltage_including_bracketing_samples(self):
        for current, voltage in ((1, 4000000), (0, 4000000), (-1, 0), (-1, -4000000)):
            self.write_samples((0, current, voltage), (3000000000, -1000000, 4000000))
            with self.subTest(current=current, voltage=voltage), self.assertRaises(ValueError):
                self.measure()

    def test_rejects_wrong_units_and_partial_rows(self):
        valid = self.gauge.read_text(encoding="utf-8")
        for text in (valid.replace("current_ua", "current_ma"), valid + "4000000000\t-1\t1\n",
                     valid + "4000000000\t-1\tNaN\t42\n"):
            self.gauge.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.measure()

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            power_window.main([str(self.log), str(self.gauge), "10", "55", *args])
        return out.getvalue()

    def test_cli_json_and_power_ab_csv(self):
        self.assertEqual(json.loads(self.cli())["energy_j"], 5.25)
        args = ("--csv", "--function", "render, draw", "--slow-frames", "2")
        first = self.cli(*args, "--run", "a", "--variant", "A", "--order", "1")
        second = self.cli(*args, "--run", "b", "--variant", "B", "--order", "2", "--no-header")
        a, b = power_ab.read_runs(io.StringIO(first + second))["render, draw"]
        self.assertEqual((a.joules, a.slow, b.frames, b.work), (5.25, 2, 45, None))
        line = self.cli(*args, "--run", "a", "--variant", "A", "--order", "1", "--work", "42")
        self.assertEqual(power_ab.read_runs(io.StringIO(line))["render, draw"][0].work, 42)

    def test_require_open_reads_the_guest_log_at_shutdown(self):
        for path in (r"game:\\data\\WORLD.fat (root FFFFFFFD)", "world.fat"):
            self.log.write_text(LOG + f'  open "{path}" -> 00000000 at 0.25 s\n', encoding="utf-8")
            self.assertEqual(json.loads(self.cli("--require-open", "world.fat"))["frames"], 45)

    def test_require_open_rejects_missing_failed_or_different_files(self):
        self.log.write_text(LOG + r'''
  open "game:\\world.fat (root FFFFFFFD)" -> C0000034 at 0.23 s
  attrs "game:\\world.fat" -> 00000000 at 0.24 s
  open "game:\\other_world.fat" -> 00000000 at 0.25 s
  open "game:\\world.fat.bak" -> 00000000 at 0.25 s
''', encoding="utf-8")
        for name in ("world.fat", "missing", "", "data/other_world.fat"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.cli("--require-open", name)
        self.assertEqual(self.measure().frames, 45)

    def test_cli_distinguishes_unknown_slow_frames_from_measured_zero(self):
        args = ("--csv", "--run", "a", "--variant", "A", "--function", "draw", "--order", "1")
        for extra, expected in (((), None), (("--slow-frames", "0"), 0)):
            data = self.cli(*args, *extra)
            self.assertEqual(power_ab.read_runs(io.StringIO(data))["draw"][0].slow, expected)
        for extra in (("--slow-frames", "-1"), ("--slow-frames", "46")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.cli(*args, *extra)


if __name__ == "__main__":
    unittest.main()
