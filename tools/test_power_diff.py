# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic, independent simpleperf function profiles."""
import csv
import io
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import power_diff as diff
    from . import power_profile
else:
    import power_diff as diff
    import power_profile


def profile(counts, frames=10):
    rows = {(module, name, "", "worker", 0, 1_000_000): hits
            for (module, name), hits in counts.items()}
    out = io.StringIO()
    power_profile.report(rows, frames, "function", out)
    return out.getvalue()


def cli(files, *args):
    def open_tsv(path, **kwargs):
        return io.StringIO(files[path.name])

    out = io.StringIO()
    with patch.object(Path, "open", open_tsv), redirect_stderr(io.StringIO()), redirect_stdout(out):
        diff.main(args)
    return list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))


class PowerDiffTests(unittest.TestCase):
    def test_signed_delta_sorted_by_magnitude_and_module_identity(self):
        files = {
            "a": profile({("guest", "draw"): 90, ("native", "draw"): 10}),
            "b": profile({("guest", "draw"): 20, ("native", "draw"): 50}),
        }
        guest, native = cli(files, "--a", "a", "--b", "b")
        self.assertEqual(guest["module"], "guest")
        self.assertEqual(float(guest["delta_Mcycles_per_frame"]), -7)
        self.assertAlmostEqual(float(guest["delta_share_pp"]), 100 * 2 / 7 - 90, places=6)
        self.assertEqual(native["module"], "native")
        self.assertEqual(float(native["delta_Mcycles_per_frame"]), 4)
        self.assertEqual(native["A_sd_Mcycles_per_frame"], "")
        self.assertEqual(native["flags"], "")

    def test_equal_weight_repeats_keep_absent_samples_and_zero_in_spread(self):
        files = {"a1": profile({("m", "x"): 20}), "a2": profile({("m", "y"): 90}),
                 "b": profile({("m", "x"): 10, ("m", "z"): 10})}
        rows = cli(files, "--a", "a1", "a2", "--b", "b")
        y, z, x = rows
        self.assertEqual(y["flags"], "A_partial,B_absent")
        self.assertEqual(z["flags"], "A_absent")
        self.assertEqual(x["function"], "x")
        self.assertEqual((x["A_runs"], x["A_seen"], x["A_samples"]), ("2", "1", "20"))
        self.assertEqual(float(x["A_share_pct"]), 50)
        self.assertEqual(float(x["delta_Mcycles_per_frame"]), 0)
        self.assertAlmostEqual(float(x["A_sd_Mcycles_per_frame"]), math.sqrt(2))
        self.assertEqual(x["B_sd_Mcycles_per_frame"], "")

    def test_instruction_profiles_cannot_be_mixed_with_cycles(self):
        a = profile({("m", "x"): 10}, frames=3)
        b = a.replace("cycles", "instructions")
        args = ("--event", "instructions", "--a", "one", "--b", "two")
        row, = cli({"one": b, "two": b}, *args)
        self.assertAlmostEqual(float(row["A_Minstructions_per_frame"]), 10 / 3)
        with self.assertRaises(SystemExit):
            cli({"one": b, "two": a}, *args)

    def test_reject_reuse_wrong_windows_and_incomplete_tables(self):
        a = profile({("m", "x"): 10, ("m", "y"): 20})
        with self.assertRaises(SystemExit):
            cli({"a": a}, "--a", "a", "--b", "./a")
        for b in [profile({("m", "x"): 10}, frames=11), a.splitlines()[0],
                  "\n".join(a.splitlines()[:-1]), a + a.splitlines()[1],
                  a.replace("1000000.000", "nan"), a.replace("function", "thread")]:
            with self.subTest(b=b), self.assertRaises(SystemExit):
                cli({"a": a, "b": b}, "--a", "a", "--b", "b")


if __name__ == "__main__":
    unittest.main()
