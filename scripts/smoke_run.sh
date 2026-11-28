#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Launch test: runs a game on the Mac CLI along a button script; it must reach presented frame
# <frame> within <seconds> (a picture is taken there and the run stops) and that picture must not
# be black. Fails when frames stop coming (GoW 0.0.111: its menu stayed black). Run before
# every APK.
#
#   scripts/smoke_run.sh <game dir> <title path> <press script file> <seconds> <frame> <out dir>
#
# The game files and press scripts stay in frey-private (not in Git).
set -e
game_dir=$1; title=$2; press=$3; seconds=$4; min_frames=$5; out=$6
run="$(cd "$(dirname "$0")/../.." && pwd)/frey-target/cargo/release/frey-run"
mkdir -p "$out"
cd "$game_dir"
FREY_PRESS="$(cat "$press")" FREY_SHOTS="last@f$min_frames" FREY_SHOTS_DIR="$out" \
FREY_RENDER=1 FREY_GPU_THREAD=1 FREY_PARALLEL=1 FREY_SECONDS="$seconds" \
    "$run" "$title" 10000000000000 > "$out/run.log" 2> "$out/run.err" || true
frames=$(grep -oE "frames the GPU presented \(swap markers executed\): [0-9]+" "$out/run.log" | grep -oE "[0-9]+$" || echo 0)
echo "frames presented: $frames (need $min_frames)"
python3 - "$out/last.png" <<'PY'
import sys
from PIL import Image, ImageStat
try:
    image = Image.open(sys.argv[1]).convert("L")
except Exception as error:
    print(f"last picture missing: {error}"); sys.exit(2)
mean = ImageStat.Stat(image).mean[0]
print(f"last picture mean brightness: {mean:.1f}")
sys.exit(0 if mean > 3 else 3)
PY
[ "$frames" -ge "$min_frames" ] || { echo "FAIL: frames stopped"; exit 1; }
echo PASS
