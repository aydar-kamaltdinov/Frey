# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Resolve host samples with FREY_JIT_MAP and FREY_GUEST_SYMBOLS from one run."""
import re
from bisect import bisect_right
from itertools import pairwise
from operator import itemgetter
from pathlib import Path


HEX = re.compile(r"[0-9a-fA-F]{1,16}")
BLOCK_START = itemgetter(0)


def _regions(path: Path):
    # BlockMap writes separate main and cold intervals with the same guest PC.
    # Keep both. A cold stub has no per-instruction mapping.
    with path.open(encoding="ascii") as lines:
        for number, line in enumerate(lines, 1):
            fields = line.split()
            if not fields or fields[0] in ("starts", "info") or fields == ["flush"]:
                continue
            if len(fields) != 4 or not all(map(HEX.fullmatch, fields)):
                raise ValueError(f"{path}:{number}: malformed JIT region")
            host, size, pc, offset = (int(field, 16) for field in fields)
            if host + size > 1 << 64 or pc >= 1 << 32 or (host | size | pc | offset) & 3:
                raise ValueError(f"{path}:{number}: invalid JIT address or size")
            if size:  # A block may have an empty cold path.
                yield host, host + size, pc


class GuestMap:
    """Map a host IP to a region label and the translated block's guest entry PC.

    Only import thunks have exact names. Group other blocks by .pdata start,
    stopping at the last known start since the table supplies no end addresses.
    """

    def __init__(self, map_paths: list[Path], symbols_path: Path):
        self._regions = sorted(region for path in map_paths for region in _regions(path))
        # A flush or ring reuse can give the same IP different meanings. There
        # are no generation timestamps to disambiguate these samples.
        for previous, current in pairwise(self._regions):
            if previous[1] > current[0]:
                raise ValueError(f"overlapping JIT regions at {current[0]:#x}")

        self._functions = {}
        self._imports = {}
        tables = {"function": self._functions, "import": self._imports}
        with symbols_path.open(encoding="utf-8") as lines:
            if lines.readline().rstrip("\n") != "kind\tpc\tname":
                raise ValueError(f"{symbols_path}: invalid guest symbol header")
            for number, line in enumerate(lines, 2):
                fields = line.rstrip("\n").split("\t")
                if (len(fields) != 3 or fields[0] not in tables or not fields[2]
                        or not re.fullmatch(r"[0-9a-fA-F]{8}", fields[1])):
                    raise ValueError(f"{symbols_path}:{number}: malformed guest symbol")
                kind, address, name = fields
                pc = int(address, 16)
                if pc & 3 or pc in tables[kind]:
                    raise ValueError(f"{symbols_path}:{number}: invalid or duplicate {kind} PC")
                tables[kind][pc] = name
        self._starts = sorted(self._functions)

    def lookup(self, host_ip: int) -> tuple[str, str] | None:
        index = bisect_right(self._regions, host_ip, key=BLOCK_START) - 1
        if index < 0 or host_ip >= self._regions[index][1]:
            return None
        pc = self._regions[index][2]
        if pc in self._imports:
            label = f"import {self._imports[pc]}"
        elif self._starts and self._starts[0] <= pc <= self._starts[-1]:
            entry = self._starts[bisect_right(self._starts, pc) - 1]
            label = f"approx .pdata {self._functions[entry]}"
        else:
            label = "outside .pdata"
        return label, f"{pc:08X}"
