# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

import csv
import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import power_cycles
    from .test_power_diff import profile
else:
    import power_cycles
    from test_power_diff import profile


def compare(*tables):
    def source(path, **kwargs):
        return io.StringIO(tables[int(path.name)])

    args = []
    for i, _ in enumerate(tables):
        if i % 4 == 0:
            args.append("--pair")
        args.append(str(i))
    out = io.StringIO()
    with patch.object(Path, "open", source), redirect_stdout(out), redirect_stderr(io.StringIO()):
        power_cycles.main(args)
    return list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))


def event(count, frames=100, name="x"):
    return profile({("m", name): count}, frames)


def ins(*args):
    return event(*args).replace("cycles", "instructions")


class CycleTests(unittest.TestCase):
    def test_strict_minimum_across_matched_runs_and_pooled_rates(self):
        row, = compare(ins(10), event(10), ins(11), event(9),
                       ins(50), event(20), ins(81), event(41))
        self.assertEqual(row["complete_pairs"], "2")
        self.assertEqual(float(row["min_delta_instructions"]), 10000)
        self.assertEqual(float(row["min_delta_cycles"]), -10000)
        self.assertEqual(float(row["delta_instructions"]), 160000)
        self.assertEqual(float(row["delta_cycles"]), 100000)
        self.assertAlmostEqual(float(row["cycles_volume"]), 160000 * 80 / 152, places=6)
        self.assertAlmostEqual(float(row["cycles_cpi"]) + float(row["cycles_volume"]), 100000)

    def test_volume_and_cpi_changes_separately_and_in_reverse(self):
        self.assertEqual(power_cycles.split(3, 6, 4, 8), (2, 0, 0))
        self.assertEqual(power_cycles.split(3, 6, 3, 9), (0, 3, 0))
        a = power_cycles.split(3, 6, 5, 5)
        b = power_cycles.split(5, 5, 3, 6)
        self.assertEqual(a, tuple(-v for v in b))

    def test_missing_event_keeps_unclassified_cycles_and_marks_pairs(self):
        rows = compare(ins(10), event(9), ins(11, 100, "y"), event(14))
        self.assertEqual([r["function"] for r in rows], ["y", "x"])
        x = rows[1]
        self.assertEqual(x["cycles_volume"], "")
        self.assertEqual(x["cycles_cpi"], "")
        self.assertEqual(float(x["cycles_unclassified"]), 50000)
        self.assertEqual(x["complete_pairs"], "0")
        rows = compare(ins(10), event(9), ins(11), event(14),
                       ins(10), event(9), ins(11, 100, "y"), event(14))
        self.assertEqual(next(r for r in rows if r["function"] == "x")["complete_pairs"], "1")

    def test_wrong_event_and_mismatched_windows(self):
        for other in (event(2), ins(2, 200)):
            with self.assertRaises(SystemExit):
                compare(ins(2), event(2), other, event(2))


if __name__ == "__main__":
    unittest.main()
