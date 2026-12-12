#!/usr/bin/env python3
"""Booth screen: shows when and how a chat model was trained, then opens the chat on it.

Usage: ./booth.sh [--model DIR] [--plain]
       ./booth.sh --print-card [--model DIR] [--width N] [--height N]

Every number on the card is read from the model folder's own files:
  metrics.jsonl          steps, losses, seconds of training (one row per 50 steps); its file time is the time of training
  training_state.json    the number of steps (total_steps)
  model.safetensors      the number of parameters, from the shapes in its header
  init/ and training_state.json ("task": "pretrain")   whether the weights were random before training
A number that cannot be read is left out together with its line. Python 3 standard library only, no network.
"""

import argparse
import json
import math
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import time

KIT = os.path.dirname(os.path.abspath(__file__))
BLOCKS = " ▁▂▃▄▅▆▇█"
ACCENT = "\x1b[36m"
DIM = "\x1b[2m"
RESET = "\x1b[0m"


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_metrics(path):
    """Rows of metrics.jsonl as (step, loss, elapsed or None); a row that is not whole is skipped."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    step, loss = r["step"], float(r["loss"])
                except (ValueError, KeyError, TypeError):
                    continue
                if isinstance(step, bool) or not isinstance(step, int) or not math.isfinite(loss):
                    continue
                el = r.get("elapsed")
                el = float(el) if isinstance(el, (int, float)) and not isinstance(el, bool) and math.isfinite(el) else None
                rows.append((step, loss, el))
    except OSError:
        return []
    return rows


def training_seconds(rows):
    """Seconds of training. The clock restarts when a later step trains on the same folder, so each stretch counts once."""
    total, last, seen = 0.0, None, False
    for _, _, el in rows:
        if el is None:
            return None
        if last is not None and el < last:
            total += last
        last, seen = el, True
    return total + last if seen else None


def count_parameters(path):
    """Numbers stored in a .safetensors file, from the shapes in its header (the weights are not read)."""
    try:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > 100_000_000:
                return None
            header = json.loads(f.read(n))
        total = 0
        for name, info in header.items():
            if name == "__metadata__":
                continue
            size = 1
            for d in info["shape"]:
                size *= int(d)
            total += size
        return total or None
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return None


def file_time(folder):
    for name in ("metrics.jsonl", "model.safetensors"):
        try:
            return os.path.getmtime(os.path.join(folder, name))
        except OSError:
            continue
    return None


def read_record(folder):
    """What the files of a model folder say about its training; None for what cannot be read."""
    rows = read_metrics(os.path.join(folder, "metrics.jsonl"))
    state = read_json(os.path.join(folder, "training_state.json"))
    state = state if isinstance(state, dict) else {}
    steps = state.get("total_steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        steps = max((r[0] for r in rows), default=None)
    random_start = os.path.isfile(os.path.join(folder, "init", "model.safetensors")) and state.get("task") == "pretrain"
    return {
        "trained_at": file_time(folder),
        "steps": steps,
        "seconds": training_seconds(rows),
        "first_loss": rows[0][1] if rows else None,
        "last_loss": rows[-1][1] if rows else None,
        "parameters": count_parameters(os.path.join(folder, "model.safetensors")),
        "random_start": random_start,
        "points": [(r[0], r[1]) for r in rows],
    }


def duration_text(seconds):
    whole = int(round(seconds))
    if whole < 60:
        return "%d s" % whole
    return "%d min %d s" % (whole // 60, whole % 60)


def curve_lines(points, total, width, rows):
    """The loss curve as `rows` lines of `width` block characters. Step 0 is the left edge, `total` the right edge;
    a column before the first logged step stays empty. Heights are linear between the lowest and highest loss."""
    pts = sorted(points)
    if not pts or width < 2 or rows < 1:
        return []
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    top = rows * 8
    levels = []
    for i in range(width):
        s = total * i / (width - 1)
        if s < pts[0][0] - 1e-9:
            levels.append(0)
            continue
        value = pts[-1][1]
        for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
            if s0 <= s <= s1:
                value = v0 if s1 == s0 else v0 + (v1 - v0) * (s - s0) / (s1 - s0)
                break
        else:
            if s <= pts[0][0]:
                value = pts[0][1]
        level = top // 2 if hi == lo else int(round((value - lo) / (hi - lo) * top))
        levels.append(max(1, min(top, level)))
    out = []
    for r in range(rows - 1, -1, -1):
        out.append("".join(BLOCKS[max(0, min(8, lv - r * 8))] for lv in levels))
    return out


def card_lines(rec, width, height, color=False):
    """The record card as a list of lines, centred in `width` columns and in `height` rows."""
    body = ["This chat model was trained on this laptop.", ""]
    if rec["trained_at"] is not None:
        t = time.localtime(rec["trained_at"])
        body.append("Trained: %s %d %s, %s" % (time.strftime("%a", t), t.tm_mday, time.strftime("%b", t), time.strftime("%H:%M", t)))
    if rec["steps"] is not None:
        line = "{:,} steps".format(rec["steps"])
        if rec["seconds"] is not None:
            line += " in " + duration_text(rec["seconds"])
        body.append(line)
    if rec["first_loss"] is not None and rec["last_loss"] is not None:
        body.append("Loss: %.2f at the start, %.2f at the end" % (rec["first_loss"], rec["last_loss"]))
    if rec["parameters"] is not None:
        body.append("{:,} numbers{}".format(rec["parameters"], ", all random before training" if rec["random_start"] else ""))
    curve = []
    if rec["points"] and rec["steps"]:
        fixed = len(body) + 7  # blank, axis line, blank, prompt, blank, hint, and one spare row
        rows = max(3, min(10, height - fixed))
        cw = max(20, int(width * 0.6))
        cw = min(cw, width)
        shape = curve_lines(rec["points"], rec["steps"], cw, rows)
        left, right = "step 0", "step {:,}".format(rec["steps"])
        axis = left + " " * max(1, cw - len(left) - len(right)) + right
        curve = [""] + [(ACCENT + c + RESET) if color else c for c in shape] + [axis]
        pad = (width - cw) // 2
        curve = [(" " * pad + c) if c else "" for c in curve]
    lines = []
    for s in body:
        lines.append(s.center(width).rstrip() if s else "")
    shown = lines + curve
    tail = ["", "Press Enter and talk to it.".center(width).rstrip(), "", ("q quits".center(width).rstrip())]
    if color:
        tail[3] = DIM + tail[3] + RESET
    full = shown + tail
    top = max(0, (height - len(full)) // 2)
    return [""] * top + full


def clear_and_draw(lines):
    sys.stdout.write("\x1b[2J\x1b[H" + "\r\n".join(lines))
    sys.stdout.flush()


def wait_key(folder_rec):
    """Show the card until Enter (True) or q (False). The card is drawn again when the window changes size."""
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    size = None
    sys.stdout.write("\x1b[?25l")
    try:
        tty.setcbreak(fd)
        while True:
            now = shutil.get_terminal_size((80, 24))
            if now != size:
                size = now
                clear_and_draw(card_lines(folder_rec, now.columns, now.lines, color=True))
            ready, _, _ = select.select([fd], [], [], 0.3)
            if not ready:
                continue
            ch = os.read(fd, 1)
            if ch in (b"\r", b"\n"):
                return True
            if ch in (b"q", b"Q", b"", b"\x04"):
                return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()


def run_chat(model, plain):
    """The chat of ./1-chat-talk.sh, unchanged. Ctrl-C belongs to the chat while it runs."""
    cmd = ["bash", os.path.join(KIT, "1-chat-talk.sh"), "--out", model] + (["--plain"] if plain else [])
    previous = signal.signal(signal.SIGINT, lambda *_: None)  # a handler is reset to the default by exec, so the chat keeps Ctrl-C
    try:
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()
        return subprocess.call(cmd)
    finally:
        signal.signal(signal.SIGINT, previous)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="booth.sh", description="Record card and chat for a trained model.")
    ap.add_argument("--model", default="out/chat", help="the model folder (default: out/chat)")
    ap.add_argument("--plain", action="store_true", help="open the line-by-line chat instead of the full-screen one")
    ap.add_argument("--print-card", action="store_true", help="print the card once as plain text and exit")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    args = ap.parse_args(argv)
    model = args.model if os.path.isabs(args.model) else os.path.join(KIT, args.model)
    model = os.path.normpath(model)
    if not (os.path.isfile(os.path.join(model, "model.safetensors")) and os.path.isfile(os.path.join(model, "tokenizer.json"))):
        print("FAIL: there is no trained model in %s. Train first with ./1-chat-train.sh." % model, file=sys.stderr)
        return 2
    rec = read_record(model)
    if args.print_card:
        size = shutil.get_terminal_size((100, 30))
        width = args.width or size.columns
        height = args.height or size.lines
        print("\n".join(card_lines(rec, width, height)))
        return 0
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("\n".join(card_lines(rec, *(lambda s: (s.columns, s.lines))(shutil.get_terminal_size((100, 30))))))
        print("The booth needs a terminal. Run ./booth.sh in one.", file=sys.stderr)
        return 2
    try:
        while wait_key(rec):
            code = run_chat(model, args.plain)
            if code != 0:
                sys.stdout.write("\r\nThe chat stopped (code %d). Press Enter to go on.\r\n" % code)
                sys.stdout.flush()
                try:
                    sys.stdin.readline()
                except KeyboardInterrupt:
                    break
    except KeyboardInterrupt:
        pass
    sys.stdout.write("\x1b[2J\x1b[H\x1b[?25h")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
