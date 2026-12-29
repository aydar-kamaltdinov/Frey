#!/usr/bin/env python3
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

"""Reference shots: one input scenario played in a reference emulator on the device and in
Frey, with screenshots of the same key frames, then compared side by side.

The reference emulator is used as a black box: only its screen is read (screencap), never
its code or logs (Frey stays a clean room).

Scenario file (frey-private/scenarios/*.txt), one step per line, '#' starts a comment:

    <frame> [t=<seconds>] press <BUTTON> [<hold frames>]
    <frame> [t=<seconds>] shot <name>
    <frame> [t=<seconds>] record <name> <seconds>

record: the reference run records the screen (screenrecord) for <seconds> from that step on,
in the background, and saves <name>.mp4 at the end; Frey runs ignore it.

<frame> counts frames the game presented: Frey times presses and shots by it, independent
of the host's speed. The reference emulator's frame count cannot be read from outside, so
it uses t= (seconds since the game's screen appeared; frame / 60 when missing), scaled by
--time-scale. Buttons: A B X Y START BACK UP DOWN LEFT RIGHT LB RB.

Commands:
    refshots.py frey <scenario> <out dir> [--game DIR] [--seconds N]
        frey-run (frey-target/cargo/release) with frame-timed presses (FREY_PRESS) and shots
        (FREY_SHOTS); frey-run exits after the last shot.
    refshots.py reference <scenario> <out dir> [--device SERIAL] [--time-scale K]
                          [--game-title TEXT] [--tile X,Y]
        Opens the reference emulator, taps the game whose title contains TEXT in its game
        list (found in the screen's accessibility tree, uiautomator dump), waits until the
        game screen is up (EmulatorHostActivity on top), then plays the scenario with
        `input gamepad` key events and saves `screencap` shots. Done once per scenario:
        the shots are the reference for later Frey runs. The emulator is closed (force-stop)
        after the last shot, also when the run fails.
    refshots.py record <app: reference|frey> <out.mp4> [--seconds N] [--device SERIAL]
                       [--game-title TEXT] [--tile X,Y]
        Starts the game in the app on the device, records its screen (screenrecord) for N
        seconds without input (the intro and attract movies), pulls the video and closes the
        app: reference footage to compare movie playback with.
    refshots.py compare <reference dir> <frey dir> <out dir>
        For every shot both have: <name>.png with the reference left and Frey right, and
        the mean absolute difference per shot (index.txt).
"""

import argparse
import os
import re
import subprocess
import sys
import time

FRAMES_PER_SECOND = 60
DEFAULT_HOLD_FRAMES = 15
DEFAULT_DEVICE = "192.168.1.149:39569"
REFERENCE_PACKAGE = "xendroid.compose"
REFERENCE_GAME_ACTIVITY = "EmulatorHostActivity"
REFERENCE_LAUNCHER = "xendroid.compose/.MainActivity"
FREY_PACKAGE = "dev.frey.emu"
FREY_LAUNCHER = "dev.frey.emu/.MainActivity"
FREY_GAME_ACTIVITY = "MainActivity"
# screenrecord's own limit
RECORD_LIMIT_SECONDS = 180
RECORD_DEVICE_PATH = "/sdcard/Movies/refshots-record.mp4"
DEFAULT_GAME_TITLE = "Most Wanted"
# Seconds to wait for the game list, and for the game screen after the tap
LIST_TIMEOUT = 60
# The screen's accessibility tree (uiautomator dump), in the shell's scratch directory
UI_DUMP = "/data/local/tmp/refshots-ui.xml"
# Buttons of dialogs the reference emulator may show over its game list (an update notice)
DIALOG_BUTTONS = ("OK",)
# A launch button some apps show after the game's tile (Frey's game details), and how long
# to look for it
LAUNCH_BUTTONS = ("Запустить",)
LAUNCH_BUTTON_TIMEOUT = 4
# A swipe up over the middle of a landscape screen: the game list scrolls down
SCROLL_SWIPE = ("960", "800", "960", "350", "300")
# Frey's game details dialog is a window of its own, missing from uiautomator's tree: its
# launch button is tapped where it shows on a 1920x1080 screen (until Frey takes the game
# from an intent)
FREY_LAUNCH_BUTTON = ("1166", "758")
GAME_TIMEOUT = 60
# Poll at most twice a second between Android UI probes.
POLL_SECONDS = 0.5
COMPARE_HEIGHT = 540

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREY_RUN = os.path.join(REPO, "core", "target", "release", "frey-run")
DEFAULT_GAME = os.path.join(os.path.dirname(REPO), "frey-private", "games", "nfs-mw")

# Android key codes of the pad buttons (KeyEvent.KEYCODE_*)
KEYCODES = {
    "A": "KEYCODE_BUTTON_A",
    "B": "KEYCODE_BUTTON_B",
    "X": "KEYCODE_BUTTON_X",
    "Y": "KEYCODE_BUTTON_Y",
    "START": "KEYCODE_BUTTON_START",
    "BACK": "KEYCODE_BUTTON_SELECT",
    "UP": "KEYCODE_DPAD_UP",
    "DOWN": "KEYCODE_DPAD_DOWN",
    "LEFT": "KEYCODE_DPAD_LEFT",
    "RIGHT": "KEYCODE_DPAD_RIGHT",
    "LB": "KEYCODE_BUTTON_L1",
    "RB": "KEYCODE_BUTTON_R1",
}


class Step:
    def __init__(self, frame, seconds, action, args):
        self.frame = frame
        self.seconds = seconds if seconds is not None else frame / FRAMES_PER_SECOND
        self.action = action
        self.args = args


def read_scenario(path):
    steps = []
    for number, line in enumerate(open(path), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        words = line.split()
        frame = int(words.pop(0))
        seconds = None
        if words and words[0].startswith("t="):
            seconds = float(words.pop(0)[2:])
        if not words or words[0] not in ("press", "shot", "record"):
            sys.exit(f"{path}:{number}: expected press, shot or record: {line}")
        action, args = words[0], words[1:]
        if action == "press" and (not args or args[0].upper() not in KEYCODES):
            sys.exit(f"{path}:{number}: unknown button: {line}")
        if action == "shot" and len(args) != 1:
            sys.exit(f"{path}:{number}: shot takes a name: {line}")
        if action == "record" and (len(args) != 2 or not args[1].isdigit()):
            sys.exit(f"{path}:{number}: record takes a name and seconds: {line}")
        steps.append(Step(frame, seconds, action, args))
    return sorted(steps, key=lambda step: step.frame)


def hold_frames(step):
    return int(step.args[1]) if len(step.args) > 1 else DEFAULT_HOLD_FRAMES


def run_frey(args):
    steps = read_scenario(args.scenario)
    presses = [f"{s.args[0].upper()}@f{s.frame}:{hold_frames(s)}" for s in steps if s.action == "press"]
    shots = [f"{s.args[0]}@f{s.frame}" for s in steps if s.action == "shot"]
    os.makedirs(args.out, exist_ok=True)
    env = dict(os.environ)
    env.update(
        FREY_RENDER="1",
        FREY_PRESS=",".join(presses),
        FREY_SHOTS=",".join(shots),
        FREY_SHOTS_DIR=os.path.abspath(args.out),
        FREY_SECONDS=str(args.seconds),
    )
    log = os.path.join(args.out, "frey-run.log")
    print(f"frey-run: {len(presses)} presses, {len(shots)} shots, log {log}")
    with open(log, "w") as out:
        subprocess.run([FREY_RUN, args.game, "900000000000"], env=env, stdout=out, stderr=subprocess.STDOUT)
    for line in open(log):
        if line.startswith("shot ") or line.startswith("stop:"):
            print(line.rstrip())


def adb(device, *command):
    subprocess.run(["adb", "-s", device, *command], check=False)


def adb_output(device, *command):
    return subprocess.run(["adb", "-s", device, *command], capture_output=True).stdout


def reference_on_top(device):
    text = adb_output(device, "shell", "dumpsys", "activity", "activities").decode(errors="replace")
    resumed = [line for line in text.splitlines() if "ResumedActivity" in line]
    return any(REFERENCE_PACKAGE in line and REFERENCE_GAME_ACTIVITY in line for line in resumed)


def dump_ui(device):
    # A failed dump leaves no file (not an older screen's)
    adb_output(device, "shell", "rm", "-f", UI_DUMP)
    adb_output(device, "shell", "uiautomator", "dump", UI_DUMP)
    return adb_output(device, "shell", "cat", UI_DUMP).decode(errors="replace")


def find_text(xml, text):
    """Center of the first on-screen element whose text contains the title."""
    for match in re.finditer(r'text="([^"]*)"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', xml):
        if text.lower() in match.group(1).lower():
            x0, y0, x1, y1 = map(int, match.groups()[1:])
            return (x0 + x1) // 2, (y0 + y1) // 2
    return None


def find_exact(xml, text):
    """Center of an element whose text is exactly `text`, if any."""
    for match in re.finditer(r'text="([^"]*)"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', xml):
        if match.group(1) == text:
            x0, y0, x1, y1 = map(int, match.groups()[1:])
            return (x0 + x1) // 2, (y0 + y1) // 2
    return None


def wait_until(condition, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(POLL_SECONDS, remaining))
    return None


def launcher_focused(device, launcher):
    """Match both the short and fully qualified Android component names."""
    package, activity = launcher.split("/")
    if activity.startswith("."):
        activity = package + activity
    windows = adb_output(device, "shell", "dumpsys", "window").decode(errors="replace")
    focused = re.search(r"mCurrentFocus=Window\{[^\n}]*\s([^\s}]+/[^\s}]+)", windows)
    return focused is not None and focused.group(1) in (launcher, f"{package}/{activity}")


def wait_for_tile(device, launcher, place):
    """Use a clickable target at the supplied position, or a stable screen if no tree exists."""
    x, y = place
    package = launcher.split("/")[0]
    previous = None

    def ready():
        nonlocal previous
        if not launcher_focused(device, launcher):
            previous = None
            return False
        xml = dump_ui(device)
        if "<node " in xml:
            previous = None
            for node in re.findall(r"<node [^>]+>", xml):
                if f'package="{package}"' not in node:
                    continue
                if 'clickable="true"' not in node or 'enabled="true"' not in node:
                    continue
                bounds = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
                if bounds:
                    left, top, right, bottom = map(int, bounds.groups())
                    if left <= x < right and top <= y < bottom:
                        return True
            return False
        # Some Android sessions never return an accessibility root. Require
        # two identical captures while the launcher retains focus.
        screen = adb_output(device, "exec-out", "screencap", "-p")
        # Reject empty or truncated ADB output using the PNG signature and IEND chunk.
        complete = screen.startswith(b"\x89PNG\r\n\x1a\n") and screen.endswith(b"IEND\xaeB\x60\x82")
        stable = complete and screen == previous
        previous = screen
        return stable

    return wait_until(ready, LIST_TIMEOUT) and launcher_focused(device, launcher)


def start_reference_game(args, launcher=REFERENCE_LAUNCHER, launch_fallback=None):
    adb(args.device, "shell", "am", "start", "-W", "-n", launcher)

    def game_tile():
        xml = dump_ui(args.device)
        place = find_text(xml, args.game_title)
        # A failed dump (uiautomator's "null root node" while the app starts) says nothing
        # about the screen: try again rather than scroll
        if place is None and "<node " in xml:
            # A dialog over the list hides it from the tree: close it
            dialog = False
            for button in DIALOG_BUTTONS:
                spot = find_exact(xml, button)
                if spot:
                    adb(args.device, "shell", "input", "tap", str(spot[0]), str(spot[1]))
                    print(f"closed a dialog ({button})")
                    dialog = True
            # Not on screen: the list scrolls down
            if not dialog:
                adb(args.device, "shell", "input", "swipe", *SCROLL_SWIPE)
        return place

    # uiautomator may fail to read the screen for a whole session: --tile gives the spot
    place = getattr(args, "tile", None)
    if place:
        if not wait_for_tile(args.device, launcher, place):
            sys.exit(f"could not confirm a ready game tile at {place} in {launcher}")
    else:
        place = wait_until(game_tile, LIST_TIMEOUT)
    if place is None:
        sys.exit(f"no '{args.game_title}' in the reference emulator's game list")
    adb(args.device, "shell", "input", "tap", str(place[0]), str(place[1]))
    print(f"tapped '{args.game_title}' at {place}")

    def launch_button():
        xml = dump_ui(args.device)
        return next((spot for b in LAUNCH_BUTTONS if (spot := find_exact(xml, b))), None)

    spot = wait_until(launch_button, LAUNCH_BUTTON_TIMEOUT)
    if not spot and launch_fallback and launcher_focused(args.device, launcher):
        spot = launch_fallback
    if spot:
        adb(args.device, "shell", "input", "tap", str(spot[0]), str(spot[1]))
        print(f"tapped the launch button at {spot}")


def close_app(device, package):
    adb(device, "shell", "am", "force-stop", package)
    print(f"closed {package}")


def run_reference(args):
    try:
        play_reference(args)
    finally:
        close_app(args.device, REFERENCE_PACKAGE)


def play_reference(args):
    steps = read_scenario(args.scenario)
    os.makedirs(args.out, exist_ok=True)
    start_reference_game(args)
    if not wait_until(lambda: reference_on_top(args.device), GAME_TIMEOUT):
        sys.exit("the game screen did not come up")
    started = time.monotonic()
    print("game screen is up: playing the scenario")
    recordings = []
    for step in steps:
        due = started + step.seconds * args.time_scale
        remaining = due - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        late = time.monotonic() - due
        if step.action == "press":
            button = step.args[0].upper()
            millis = int(hold_frames(step) * 1000 / FRAMES_PER_SECOND)
            adb(args.device, "shell", "input", "gamepad", "keyevent", "--duration", str(millis), KEYCODES[button])
            print(f"{step.seconds:7.1f} s  press {button} ({late:+.2f} s)")
        elif step.action == "record":
            name, seconds = step.args[0], min(int(step.args[1]), RECORD_LIMIT_SECONDS)
            device_path = f"/sdcard/Movies/refshots-{name}.mp4"
            recorder = subprocess.Popen(
                ["adb", "-s", args.device, "shell", "screenrecord", "--time-limit", str(seconds), device_path]
            )
            recordings.append((recorder, device_path, os.path.join(args.out, f"{name}.mp4")))
            print(f"{step.seconds:7.1f} s  record {name} for {seconds} s ({late:+.2f} s)")
        else:
            png = adb_output(args.device, "exec-out", "screencap", "-p")
            path = os.path.join(args.out, f"{step.args[0]}.png")
            open(path, "wb").write(png)
            print(f"{step.seconds:7.1f} s  shot {path} ({late:+.2f} s)")
    for recorder, device_path, path in recordings:
        recorder.wait()
        adb(args.device, "pull", device_path, path)
        adb(args.device, "shell", "rm", device_path)
        print(f"saved {path}")


def record(args):
    """Screen footage of the game's first seconds in the reference emulator or Frey."""
    package, launcher = {
        "reference": (REFERENCE_PACKAGE, REFERENCE_LAUNCHER),
        "frey": (FREY_PACKAGE, FREY_LAUNCHER),
    }[args.app]
    seconds = min(args.seconds, RECORD_LIMIT_SECONDS)
    try:
        start_reference_game(args, launcher, FREY_LAUNCH_BUTTON if args.app == "frey" else None)
        recorder = subprocess.Popen(
            ["adb", "-s", args.device, "shell", "screenrecord", "--time-limit", str(seconds), RECORD_DEVICE_PATH]
        )
        print(f"recording {seconds} s")
        recorder.wait()
        adb(args.device, "pull", RECORD_DEVICE_PATH, args.out)
        adb(args.device, "shell", "rm", RECORD_DEVICE_PATH)
        print(f"saved {args.out}")
    finally:
        close_app(args.device, package)


def compare(args):
    from PIL import Image, ImageChops, ImageStat

    os.makedirs(args.out, exist_ok=True)
    names = sorted(
        name for name in os.listdir(args.reference)
        if name.endswith(".png") and os.path.exists(os.path.join(args.frey, name))
    )
    lines = []
    for name in names:
        images = []
        for directory in (args.reference, args.frey):
            image = Image.open(os.path.join(directory, name)).convert("RGB")
            width = round(image.width * COMPARE_HEIGHT / image.height)
            images.append(image.resize((width, COMPARE_HEIGHT)))
        reference, frey = images
        sheet = Image.new("RGB", (reference.width + frey.width, COMPARE_HEIGHT))
        sheet.paste(reference, (0, 0))
        sheet.paste(frey, (reference.width, 0))
        sheet.save(os.path.join(args.out, name))
        # The difference over the common size (screens of other aspect ratios are stretched)
        difference = ImageChops.difference(reference.resize(frey.size), frey)
        mean = sum(ImageStat.Stat(difference).mean) / 3
        lines.append(f"{name}: mean difference {mean:.1f}")
    open(os.path.join(args.out, "index.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines) or "no shots in common")


def tile_coordinates(text):
    if not re.fullmatch(r"\d+,\d+", text):
        raise argparse.ArgumentTypeError("expected nonnegative tile coordinates X,Y")
    return tuple(map(int, text.split(",")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    frey = commands.add_parser("frey")
    frey.add_argument("scenario")
    frey.add_argument("out")
    frey.add_argument("--game", default=DEFAULT_GAME)
    frey.add_argument("--seconds", type=int, default=400, help="real-time limit of the run")
    reference = commands.add_parser("reference")
    reference.add_argument("scenario")
    reference.add_argument("out")
    reference.add_argument("--device", default=DEFAULT_DEVICE)
    reference.add_argument("--time-scale", type=float, default=1.0)
    reference.add_argument("--game-title", default=DEFAULT_GAME_TITLE)
    reference.add_argument("--tile", type=tile_coordinates,
                           help="X,Y of a game tile, tapped once the launcher is ready")
    footage = commands.add_parser("record")
    footage.add_argument("app", choices=["reference", "frey"])
    footage.add_argument("out")
    footage.add_argument("--seconds", type=int, default=90)
    footage.add_argument("--device", default=DEFAULT_DEVICE)
    footage.add_argument("--game-title", default=DEFAULT_GAME_TITLE)
    footage.add_argument("--tile", type=tile_coordinates,
                         help="X,Y of a game tile, tapped once the launcher is ready")
    both = commands.add_parser("compare")
    both.add_argument("reference")
    both.add_argument("frey")
    both.add_argument("out")
    args = parser.parse_args()
    {"frey": run_frey, "reference": run_reference, "record": record, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
