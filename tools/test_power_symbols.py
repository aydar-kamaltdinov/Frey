# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Synthetic guest symbol and JIT block maps."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .power_symbols import GuestMap
else:
    from power_symbols import GuestMap


HEADER = "kind\tpc\tname\n"
SYMBOLS = (HEADER + "function\t81000000\tsub_81000000\n"
           "function\t810000AC\tsub_810000AC\n"
           "import\t81000000\tExample\n")


class GuestMapTests(unittest.TestCase):
    def load(self, *maps, symbols=SYMBOLS):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "symbols"
            path.write_text(symbols, encoding="utf-8")
            paths = []
            for index, text in enumerate(maps):
                paths.append(Path(directory) / f"map.{index}")
                paths[-1].write_text(text, encoding="ascii")
            return GuestMap(paths, path)

    def test_hot_and_cold_intervals_in_multiple_maps(self):
        guest = self.load("2000 10 8100000c 0\n3000 8 8100000c 10\n"
                          "starts 2000 0,1,3\ninfo 8100000c 3 16 8 0\n",
                          "2010 4 81000000 0\n3000 0 81000000 4\n", "")
        for ip in (0x1FFC, 0x2014, 0x2FFC, 0x3008):
            self.assertIsNone(guest.lookup(ip))
        for ip in (0x2000, 0x200C, 0x3000, 0x3004):
            self.assertEqual(guest.lookup(ip), ("approx .pdata sub_81000000", "8100000C"))
        self.assertEqual(guest.lookup(0x2010), ("import Example", "81000000"))

    def test_no_extrapolation_past_known_entries(self):
        guest = self.load("10 4 00000008 0\n14 4 810000ac 4\n18 4 810000b0 8\n")
        self.assertEqual(guest.lookup(0x10), ("outside .pdata", "00000008"))
        self.assertEqual(guest.lookup(0x14), ("approx .pdata sub_810000AC", "810000AC"))
        self.assertEqual(guest.lookup(0x18), ("outside .pdata", "810000B0"))
        empty = self.load("10 4 81000000 0\n", symbols=HEADER)
        self.assertEqual(empty.lookup(0x10), ("outside .pdata", "81000000"))
        self.assertIsNone(self.load("").lookup(0))

    def test_reject_ambiguous_or_malformed_maps(self):
        block = "2000 10 81000000 0\n"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load(block, "1ffc 8 81000004 0\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load(block + "flush\n" + block)
        for line in ("broken", "10 -4 0 0", "11 4 0 0", "10 4 100000000 0",
                     "fffffffffffffffc 8 0 0", "10 4 0 bad-offset"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                self.load(line)

    def test_reject_invalid_guest_symbols(self):
        for symbols in ("", HEADER + "unknown\t81000000\tx\n", HEADER + "import\tz\tx\n",
                        SYMBOLS + "import\t81000000\tOther\n"):
            with self.subTest(symbols=symbols), self.assertRaises(ValueError):
                self.load("", symbols=symbols)


if __name__ == "__main__":
    unittest.main()
