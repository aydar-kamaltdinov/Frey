# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic cumulative frame markers. No device or guest files required."""
import io
import unittest

import power_repeats as repeat


def marker(frame, **counts):
    snapshot = dict.fromkeys(repeat.REQUIRED, 0)
    snapshot.update(counts)
    return [f"repeat\t{frame}\t{key}\t{n}\n" for key, n in snapshot.items()]


class RepeatTest(unittest.TestCase):
    def test_sites_first_seen_inside_the_window_and_overflow(self):
        rows = marker(5, **{"wait.zero_miss": 3, "miss.other": 3})
        rows += marker(15, **{"wait.zero_miss": 11, "miss.other": 6, "miss.t1.caller": 5})
        result = repeat.delta(rows, 5, 15)
        self.assertEqual(result["miss.t1.caller"], 5)
        self.assertEqual(result["miss.other"], 3)
        output = io.StringIO()
        repeat.compare(result, {}, 10, output)
        self.assertIn("miss.t1.caller\t5\t0\t0.500000\t0.000000\t-0.500000", output.getvalue())

    def test_ambiguous_or_incomplete_marker(self):
        first, last = marker(1), marker(2)
        for log in (first, last, first + first + last, first + last[:-1], first + ["repeat\t2\tx\t-1"] + last):
            with self.assertRaises(ValueError):
                repeat.delta(log, 1, 2)

    def test_reject_reset_or_missing_sites(self):
        for log in (marker(1, **{"call.2.name": 5}) + marker(2),
                    marker(1, **{"gpu.draws": 2}) + marker(2, **{"gpu.draws": 1}),
                    marker(1) + marker(2, **{"wait.zero_miss": 5})):
            with self.assertRaises(ValueError):
                repeat.delta(log, 1, 2)

    def test_subsets_are_bounded_in_the_interval_as_well_as_each_snapshot(self):
        a = marker(0, **{"gpu.wait": 10, "gpu.retry": 2})
        b = marker(1, **{"gpu.wait": 11, "gpu.retry": 4})
        with self.assertRaises(ValueError):
            repeat.delta(a + b, 0, 1)

    @staticmethod
    def stores(pc):
        return {f"sc.pc.{pc:08X}": 1, **{
            f"sc.{group}.{field}": 0
            for group in ("selected", "other")
            for field in ("success", "attempts", "busy", "same_busy", "changed")
        }}

    def test_store_measurement_is_not_an_implicit_zero(self):
        stores = self.stores(12)
        for other in ({}, self.stores(16)):
            with self.assertRaises(ValueError):
                repeat.compare(stores, other, 1, io.StringIO())
        with self.assertRaises(ValueError):
            repeat.delta(marker(0) + marker(1, **stores), 0, 1)
        del stores["sc.other.attempts"]
        with self.assertRaises(ValueError):
            repeat.delta(marker(0, **stores) + marker(1, **stores), 0, 1)

    def test_store_selector_is_metadata(self):
        stores = self.stores(12)
        diff = repeat.delta(marker(0, **stores) + marker(1, **stores), 0, 1)
        output = io.StringIO()
        repeat.compare(diff, diff, 1, output)
        self.assertIn("sc.other.success", output.getvalue())
        self.assertNotIn("sc.pc.", output.getvalue())

    def test_lost_claim_and_version_busy_are_disjoint(self):
        broken = {**self.stores(12), "sc.selected.attempts": 3, "sc.selected.changed": 1,
                  "sc.selected.busy": 2, "sc.selected.same_busy": 1, "sc.selected.success": 1}
        with self.assertRaises(ValueError):
            repeat.delta(marker(0, **self.stores(12)) + marker(1, **broken), 0, 1)
