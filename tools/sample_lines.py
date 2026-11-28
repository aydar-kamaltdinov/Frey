#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Self time by source line from a macOS `sample` report: python3 sample_lines.py report.txt [n]

Each call-tree line is `<indent markers> <count> <function> (in <image>) + <offsets> [...] file:line`;
a node's self time is its count minus its children's counts.
"""
import re
import sys
from collections import Counter

LINE = re.compile(r'^(?P<prefix>[\s+!:|]*)(?P<count>\d+) (?P<rest>.*)$')

def main():
    path = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    text = open(path, errors='replace').read()
    tree = text.split('Call graph:')[1].split('Total number in stack')[0]
    nodes = []  # (depth, count, label)
    for raw in tree.splitlines():
        match = LINE.match(raw)
        if not match:
            continue
        depth = len(match['prefix'])
        rest = match['rest']
        location = re.search(r'\]\s+(\S+:\d+)\s*$', rest)
        function = rest.split('  (in ')[0]
        function = re.sub(r'_R[A-Za-z0-9_]*?(\d+)([a-z_][a-z0-9_]*)(E[A-Za-z0-9_]*)?$', r'\2', function)
        label = f"{location[1] if location else '?'}  {function[:60]}"
        nodes.append((depth, int(match['count']), label))
    selfs = Counter()
    for index, (depth, count, label) in enumerate(nodes):
        children = 0
        child_depth = None
        for depth2, count2, _ in nodes[index + 1:]:
            if depth2 <= depth:
                break
            if child_depth is None:
                child_depth = depth2
            if depth2 == child_depth:
                children += count2
        selfs[label] += count - children
    total = sum(selfs.values())
    for label, count in selfs.most_common(limit):
        print(f"{count:6} {100 * count / total:5.1f}%  {label}")

main()
