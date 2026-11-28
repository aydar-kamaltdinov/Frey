#!/bin/bash
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# ps_probe.sh <recording> <ps hash prefix> <x> <y> <instruction address, hex> <reg.comp>...
# Exact float of each register component of that pixel shader at target pixel (x, y) right
# after that instruction, per draw that reached the pixel (frey-replay with FREY_PS_SHOW,
# FREY_PS_SHOW_AT, FREY_PS_SHOW_BITS; the shown draws are not blended)
rec=$1; hash=$2; x=$3; y=$4; at=$5; shift 5
for w in "$@"; do
  printf "%-6s @%s: " $w $at
  FREY_PS_SHOW=$w FREY_PS_SHOW_AT=$at FREY_PS_SHOW_BITS=1 FREY_PS_SHOW_HASH=$hash FREY_PIXEL_HISTORY=$x,$y ~/Documents/claude/frey-target/cargo/release/frey-replay $rec /dev/null 2>&1 | grep -a "ps $hash" | sed -E 's/^pixel draw ([0-9]+).*]: /\1 /' | python3 -c "
import sys,struct
for l in sys.stdin:
    t=l.split(); print('d'+t[0]+'=', end='')
    v=[float(x) for x in t[1:5]]
    b=[round(c*255) for c in v]
    bits=b[0]<<24|b[1]<<16|b[2]<<8|b[3]
    print('%.6g' % struct.unpack('>f',bits.to_bytes(4,'big'))[0], end='  ')
print()"
done
