"""booth.py: the record card of a trained model, read only from the model folder's own files. No GPU, no network.
Run only this file: python3 -I -m unittest discover -s tests -p test_booth.py
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT))
import booth  # noqa: E402

LOSSES = [(50, 5.0), (100, 2.0), (150, 1.0), (200, 0.5), (250, 0.25)]


def safetensors(path, shapes):
    header = {"w%d" % i: {"dtype": "F32", "shape": s, "data_offsets": [0, 0]} for i, s in enumerate(shapes)}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw)


def make_model(root, rows=LOSSES, elapsed=None, state=True, init=True, task="pretrain"):
    root = Path(root)
    (root / "init").mkdir(parents=True)
    safetensors(root / "model.safetensors", [[4, 8], [16]])  # 32 + 16 = 48 numbers
    (root / "tokenizer.json").write_text("{}")
    if init:
        safetensors(root / "init" / "model.safetensors", [[4, 8], [16]])
    if rows:
        with open(root / "metrics.jsonl", "w") as f:
            for i, (step, loss) in enumerate(rows):
                row = {"step": step, "loss": loss}
                if elapsed is not None:
                    row["elapsed"] = elapsed[i]
                f.write(json.dumps(row) + "\n")
    if state:
        (root / "training_state.json").write_text(json.dumps({"step": rows[-1][0], "total_steps": rows[-1][0], "task": task}))
    stamp = time.mktime((2026, 12, 12, 7, 42, 0, 0, 0, -1))
    for p in root.iterdir():
        if p.is_file():
            os.utime(p, (stamp, stamp))
    return root


class RecordReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_every_number_comes_from_the_folder(self):
        model = make_model(Path(self.tmp.name) / "m", elapsed=[10, 20, 30, 40, 50])
        rec = booth.read_record(str(model))
        self.assertEqual(rec["steps"], 250)
        self.assertEqual(rec["seconds"], 50)
        self.assertEqual((rec["first_loss"], rec["last_loss"]), (5.0, 0.25))
        self.assertEqual(rec["parameters"], 48)
        self.assertTrue(rec["random_start"])
        t = time.localtime(rec["trained_at"])
        self.assertEqual((t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min), (12, 12, 7, 42))

    def test_a_second_training_on_the_same_folder_adds_its_seconds(self):
        rows = [(50, 5.0), (100, 1.0), (150, 3.0), (200, 0.5)]
        model = make_model(Path(self.tmp.name) / "m", rows=rows, elapsed=[10, 20, 5, 15])
        self.assertEqual(booth.read_record(str(model))["seconds"], 35)

    def test_a_missing_file_leaves_out_its_number(self):
        model = make_model(Path(self.tmp.name) / "m", rows=[], state=False, init=False)
        rec = booth.read_record(str(model))
        self.assertIsNone(rec["steps"])
        self.assertIsNone(rec["seconds"])
        self.assertIsNone(rec["first_loss"])
        self.assertFalse(rec["random_start"])
        text = "\n".join(booth.card_lines(rec, 100, 30))
        self.assertNotIn("steps", text)
        self.assertNotIn("Loss:", text)
        self.assertIn("48 numbers", text)
        self.assertNotIn("random", text)
        self.assertNotIn("step 0", text)

    def test_a_torn_last_row_is_skipped(self):
        model = make_model(Path(self.tmp.name) / "m")
        with open(model / "metrics.jsonl", "a") as f:
            f.write('{"step": 300, "lo')
        self.assertEqual(booth.read_record(str(model))["last_loss"], 0.25)


class Curve(unittest.TestCase):
    def test_a_falling_series_falls_from_left_to_right(self):
        lines = booth.curve_lines(LOSSES, 250, 40, 8)
        self.assertEqual(len(lines), 8)
        self.assertTrue(all(len(l) == 40 for l in lines))
        heights = [sum(booth.BLOCKS.index(l[c]) for l in lines) for c in range(40)]
        self.assertEqual(heights[0], 0)  # nothing is known before the first logged step
        known = heights[8:]
        self.assertEqual(known, sorted(known, reverse=True))
        self.assertGreaterEqual(max(heights), 56)  # the highest loss reaches nearly the full height of 8 rows
        self.assertGreaterEqual(min(known), 1)  # the lowest loss still shows a sliver

    def test_a_flat_series_draws_a_line_at_mid_height(self):
        lines = booth.curve_lines([(50, 1.0), (100, 1.0)], 100, 20, 4)
        self.assertEqual(sum(1 for l in lines if l[10] != " "), 2)  # half of 4 rows is filled


class Card(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = make_model(Path(self.tmp.name) / "m", elapsed=[10, 20, 30, 40, 211.08])

    def run_booth(self, *args):
        return subprocess.run([sys.executable, "-I", str(KIT / "booth.py"), *args], capture_output=True, text=True, timeout=60)

    def test_print_card_lines(self):
        done = self.run_booth("--model", str(self.model), "--print-card", "--width", "100", "--height", "30")
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        text = [l.strip() for l in lines]
        for want in ("This chat model was trained on this laptop.", "Trained: Sat 12 Dec, 07:42", "250 steps in 3 min 31 s",
                     "Loss: 5.00 at the start, 0.25 at the end", "48 numbers, all random before training",
                     "Press Enter and talk to it.", "q quits"):
            self.assertIn(want, text)
        self.assertLessEqual(len(lines), 30)
        axis = next(l for l in lines if "step 0" in l)
        self.assertTrue(axis.rstrip().endswith("step 250"))
        self.assertLessEqual(max(len(l) for l in lines), 100)
        title = next(l for l in lines if "trained on this laptop" in l)
        self.assertLess(abs((len(title) - len(title.lstrip())) - (100 - len(title.strip())) // 2), 2)  # centred
        self.assertNotIn("\x1b", done.stdout)
        self.assertNotRegex(done.stdout, "[–—→]")

    def test_the_curve_is_between_8_and_10_rows_high_and_60_percent_wide(self):
        done = self.run_booth("--model", str(self.model), "--print-card", "--width", "100", "--height", "30")
        curve = [l for l in done.stdout.splitlines() if l.strip() and set(l.strip()) <= set(booth.BLOCKS)]
        self.assertTrue(curve)
        self.assertEqual(len(curve), 10)
        self.assertEqual(max(len(l.rstrip()) for l in curve), 60 + (100 - 60) // 2)

    def test_no_model_folder_says_to_train_first(self):
        done = self.run_booth("--model", str(Path(self.tmp.name) / "none"), "--print-card")
        self.assertEqual(done.returncode, 2)
        self.assertIn("./1-chat-train.sh", done.stderr)
        self.assertEqual(done.stdout, "")


if __name__ == "__main__":
    unittest.main()
