# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic measurements for the offline paired energy report."""
import csv
import io
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import power_ab as ab
else:
    import power_ab as ab


HEADER = "run,variant,function,order,seconds,frames,energy_j,slow_frames"
PAIR = HEADER + ",work\na,A,render,1,2,60,10,3,600\nb,B,render,2,2,48,9,4,528\n"


def report(text, reference=None):
    groups = ab.read_runs(io.StringIO(text))
    return ab.compare("render", groups["render"], reference)


def cli(text, *args):
    out, err = io.StringIO(), io.StringIO()
    with patch.object(sys, "stdin", io.StringIO(text)), patch.object(sys, "stdout", out), \
            patch.object(sys, "stderr", err):
        ab.main(["-", *args])
    return out.getvalue(), err.getvalue()


class PowerABTests(unittest.TestCase):
    def test_lower_power_can_hide_more_energy_per_frame(self):
        _, fps, details, summary = report(PAIR)
        self.assertEqual(fps, 30)
        self.assertEqual(summary["W"][:3], (5, 4.5, -0.5))
        self.assertAlmostEqual(summary["J/frame"][2], 9 / 48 - 10 / 60)
        self.assertAlmostEqual(summary["W_at_ref_fps"][2], 0.625)
        self.assertEqual(summary["FPS"][:3], (30, 24, -6))
        self.assertEqual(summary["work/frame"][:3], (10, 11, 1))
        self.assertEqual(summary["slow_frames"][:3], (3, 4, 1))
        self.assertAlmostEqual(summary["slow_%"][2], 100 * 4 / 48 - 5)
        self.assertEqual(summary["W"][3:], (None, None, None, None))
        self.assertEqual(details[0][2], ["different frame counts", "different work/frame",
                                        "lower FPS", "higher slow share"])
        self.assertAlmostEqual(report(PAIR, 24)[3]["W_at_ref_fps"][2], 0.5)

    def test_pairing_uses_order_and_balances_linear_drift(self):
        # A run at time i costs 10+i W. The replacement saves 2 W at every time.
        rows = [f"r{i},{v},render,{i},1,30,{10+i-2*(v=='B')},0"
                for i, v in enumerate("ABBA", 1)]
        _, _, details, summary = report("\n".join([HEADER, *reversed(rows)]))
        self.assertEqual([(a.name, b.name) for a, b, *_ in details], [("r1", "r2"), ("r4", "r3")])
        self.assertEqual(summary["W"][2:], (-2, None, -2, None, None))
        self.assertNotIn("work/frame", summary)
        self.assertIn("work unknown", details[0][2])

    def test_independent_repeats_are_complete_blocks(self):
        # The two blocks have mean deltas -1 and -3. Each contributes only once.
        rows = [f"r{i},{v},render,{i},1,30,{j},0"
                for i, (v, j) in enumerate(zip("ABBA" "BAAB", [5, 5, 3, 5, 1, 5, 5, 3]), 1)]
        _, _, _, summary = report("\n".join([HEADER, *rows]))
        self.assertEqual(summary["W"][2:], (-2, 1, -2, None, None))

    def test_exact_median_interval_uses_binomial_tails(self):
        self.assertEqual(ab.median_interval(range(5)), (None, None))
        self.assertEqual(ab.median_interval(range(6)), (0, 5))
        self.assertEqual(ab.median_interval(reversed(range(9))), (1, 7))
        # 2*(1+12+66)/4096 < 5%, adding C(12,3)=220 exceeds it.
        self.assertEqual(ab.median_interval(range(12)), (2, 9))

    def test_tsv_separates_interventions_and_keeps_warnings_off_stdout(self):
        other = "c,B,submit,1,1,40,4,0,0\nd,A,submit,2,1,40,4,0,0\n"
        out, err = cli(PAIR + other, "--format", "tsv")
        rows = list(csv.DictReader(io.StringIO(out), delimiter="\t"))
        summaries = [r for r in rows if r["scope"] == "summary" and r["metric"] == "W"]
        self.assertEqual([r["function"] for r in summaries], ["render", "submit"])
        self.assertEqual([r["ref_fps"] for r in summaries], ["30", "40"])
        self.assertEqual([r["delta_B_A"] for r in summaries], ["-0.5", "0"])
        self.assertTrue(all(r["median_lo95"] == r["median_hi95"] == "" for r in summaries))
        self.assertIn("whole device", err)

    def test_markdown_exposes_raw_windows_and_assumptions(self):
        out, err = cli(PAIR, "--reference-fps", "24")
        self.assertFalse(err)
        self.assertIn("reference 24 FPS", out)
        self.assertIn("| a | 1 | 2.0 | 60 | 10.0 | 3 | 600 |", out)
        self.assertIn("different work/frame", out)
        self.assertIn("independent ABBA or BAAB", out)

    def test_unknown_slow_counts_keep_energy_and_omit_slow_metrics(self):
        unknown = PAIR.replace(",3,600", ",,600").replace(",4,528", ",,528")
        out, _ = cli(unknown, "--format", "tsv")
        rows = list(csv.DictReader(io.StringIO(out), delimiter="\t"))
        self.assertIn("J/frame", {r["metric"] for r in rows})
        self.assertTrue(all(r["metric"] not in ("slow_frames", "slow_%") for r in rows))
        self.assertTrue(all("slow frames unknown" in r["flags"] for r in rows))
        out, _ = cli(unknown)
        self.assertIn("| a | 1 | 2.0 | 60 | 10.0 |  | 600 |", out)
        self.assertIn("slow frames unknown", out)
        self.assertNotIn("Δ slow", out)

    def test_slow_column_required_and_counts_consistent_within_intervention(self):
        with self.assertRaisesRegex(ValueError, "slow_frames"):
            report(PAIR.replace(",slow_frames", ""))
        with self.assertRaisesRegex(ValueError, "slow_frames"):
            report(PAIR.replace(",3,600", ",,600").replace(",4,528", ",0,528"))
        zero = PAIR.replace(",3,600", ",0,600").replace(",4,528", ",0,528")
        self.assertEqual(report(zero)[3]["slow_frames"][:3], (0, 0, 0))

    def test_malformed_designs(self):
        for sequence in ["A", "AA", "BB", "ABAB", "AABB", "ABA", "ABBABA"]:
            rows = [f"r{i},{v},render,{i},1,30,4,0" for i, v in enumerate(sequence, 1)]
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                report("\n".join([HEADER, *rows]))

    def test_bad_rows_do_not_produce_partial_reports(self):
        for old, new in [
                ("b,B", "a,B"), ("b,B", "b,C"), ("render,2,2", "render,1,2"),
                ("render,2,2", "render,3,2"), ("render,2,2", "render,2,nan"),
                ("2,48,9", "2,48,inf"), ("2,48,9", "2,48,0"),
                ("2,48,9", "2,0,9"), ("9,4,528", "9,49,528"),
                ("9,4,528", "9,4,"), ("9,4,528", "9,4,-1"), ("9,4,528", "9,4"),
                ("frames,energy_j", "seconds,energy_j")]:
            with self.subTest(old=old, new=new), self.assertRaisesRegex(SystemExit, "2"):
                cli(PAIR.replace(old, new))
        with self.assertRaisesRegex(SystemExit, "2"):
            cli(PAIR, "--reference-fps", "nan")


if __name__ == "__main__":
    unittest.main()
