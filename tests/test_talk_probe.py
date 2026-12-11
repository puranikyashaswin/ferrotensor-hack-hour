"""Tests for chat/talk_probe.py (list S) with a fake model. Standard library only; no GPU, no model.

Run: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHAT = Path(__file__).resolve().parent.parent / "chat"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = load("gen_chat_for_probe_tests", CHAT / "gen_chat.py")
tp = load("talk_probe_under_test", CHAT / "talk_probe.py")
PROBE = tp.load_probe()
NAME, PLACE, SIZE = "Asha", "Hack Summit in Bengaluru", "about 5 million"

# A fake `ferrotensor`: `chat --json` answers each probe message with the reply that FAKE_MODE asks for.
FAKE = r'''#!/usr/bin/env python3
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("tp", os.environ["FAKE_TP"])
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
text = sys.stdin.read().strip()
gen = tp.exam.load_gen(None)
probe = tp.load_probe()
msg = [m for m in probe["messages"] if m["text"] == text][0]
right = sorted(tp.right_set(gen, msg))
mode = os.environ.get("FAKE_MODE", "right")
if mode == "right":
    reply = right[0]
elif mode == "other":
    reply = "Bye bye! Come back soon."
elif mode == "near":
    reply = right[0].rstrip(".!?") + " ok"
else:
    reply = "the the the the"
print(json.dumps({"reply": reply}))
'''


def fake_bin(d):
    p = Path(d) / "ferrotensor"
    p.write_text(FAKE)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


class ProbeData(unittest.TestCase):
    def test_shape(self):
        msgs = PROBE["messages"]
        self.assertEqual(len(msgs), 80)
        self.assertEqual(len({m["id"] for m in msgs}), 80)
        for k in PROBE["kinds"]:
            self.assertEqual(sum(m["kind"] == k for m in msgs), 8, k)
        self.assertEqual(len(PROBE["kinds"]), 10)

    def test_not_a_training_wording_nor_an_exam_message(self):
        words = {g.norm(w) for t in g.TOPICS.values() for w in t["train"] + t["val"]}
        for m in PROBE["messages"]:
            n = g.norm(m["text"])
            self.assertNotIn(n, words, m["text"])
            self.assertNotIn(n, g.EXAM_NORMS, m["text"])

    def test_not_in_the_data_files(self):
        for seed in (1, 2, 3):
            train, val, _ = g.build(seed=seed, rows=20000, val_rows=500)
            g.USER_NAMES = "none"
            seen = {g.norm(u) for u, _, _, _ in train} | {g.norm(u) for u, _, _, _ in val}
            for m in PROBE["messages"]:
                self.assertNotIn(g.norm(m["text"]), seen, (seed, m["text"]))

    def test_every_message_has_a_right_reply(self):
        for m in PROBE["messages"]:
            self.assertTrue(tp.right_set(g, m, NAME, PLACE, SIZE), m["text"])


class Scoring(unittest.TestCase):
    def replies(self, f):
        return {m["id"]: f(m) for m in PROBE["messages"]}

    def test_all_right(self):
        res = tp.score(PROBE, self.replies(lambda m: sorted(tp.right_set(g, m, NAME, PLACE, SIZE))[0]), g)
        self.assertEqual((res["total"], res["of"], res["wrong"]), (80, 80, []))
        self.assertTrue(all(v["right"] == 8 for v in res["kinds"].values()))

    def test_another_kinds_reply_is_other_kind(self):
        res = tp.score(PROBE, self.replies(lambda m: "Bye bye! Come back soon."), g)
        self.assertEqual(res["kinds"]["goodbye"]["right"], 8)
        self.assertEqual(res["total"], 8)
        self.assertEqual(res["classes"], {"other_kind": 72, "near_miss": 0, "broken": 0})
        self.assertTrue(all(w["of"] == "bye" for w in res["wrong"] if w["kind"] != "goodbye"))

    def test_near_miss_and_broken(self):
        def f(m):
            r = sorted(tp.right_set(g, m, NAME, PLACE, SIZE))[0]
            return r.rstrip(".!?") + " ok" if m["id"] == "p01" else "the the the the" if m["id"] == "p02" else r
        res = tp.score(PROBE, self.replies(f), g)
        self.assertEqual(res["total"], 78)
        cls = {w["id"]: w["class"] for w in res["wrong"]}
        self.assertEqual(cls, {"p01": "near_miss", "p02": "broken"})

    def test_an_error_is_broken(self):
        res = tp.score(PROBE, self.replies(lambda m: "ERROR rc=1 boom"), g)
        self.assertEqual(res["classes"]["broken"], 80)

    def test_a_fact_reply_is_right_for_nonsense(self):
        # nonsense and an unknown fact may both get the one honest reply of the generator
        msg = [m for m in PROBE["messages"] if m["kind"] == "nonsense"][0]
        self.assertTrue(set(g.UNKNOWN_REPLIES) <= tp.right_set(g, msg))


class Cli(unittest.TestCase):
    def run_cli(self, mode, *extra):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, FAKE_TP=str(CHAT / "talk_probe.py"), FAKE_MODE=mode)
            save = os.path.join(d, "out.json")
            r = subprocess.run([sys.executable, "-I", str(CHAT / "talk_probe.py"), "--bin", fake_bin(d), "--model", d, "--save", save, *extra],
                               capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.strip().splitlines()
            self.assertEqual(len(lines), 1)
            with open(save, encoding="utf-8") as fh:
                return json.loads(lines[0]), json.load(fh)

    def test_perfect_model(self):
        out, saved = self.run_cli("right")
        self.assertEqual((out["total"], out["of"]), (80, 80))
        self.assertEqual(len(saved["replies"]), 80)
        # saved replies score again without a model
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(saved, fh)
            r = subprocess.run([sys.executable, "-I", str(CHAT / "talk_probe.py"), "--replies", p], capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout)["total"], 80)

    def test_wrong_model(self):
        out, _ = self.run_cli("other")
        self.assertEqual(out["total"], 8)
        self.assertEqual(out["classes"]["other_kind"], 72)

    def test_broken_model(self):
        out, _ = self.run_cli("broken")
        self.assertEqual((out["total"], out["classes"]["broken"]), (0, 80))


if __name__ == "__main__":
    unittest.main()
