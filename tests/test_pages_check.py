"""Tests for chat/pages_check.py (list H) with a fake model. Standard library only; no GPU, no model.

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


g = load("gen_chat_for_check_tests", CHAT / "gen_chat.py")
page_limits = load("page_limits_for_check_tests", CHAT / "page_limits.py")
pc = load("pages_check_under_test", CHAT / "pages_check.py")

# A fake `ferrotensor`: `chat --json` answers the check's messages as a perfect model would, and some of them wrongly
# when FAKE_WRONG names them (a comma list of substrings of the message). It logs each call's arguments and message.
FAKE = r'''#!/usr/bin/env python3
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("g", os.environ["FAKE_GEN"])
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
args = sys.argv[1:]
text = sys.stdin.read().strip()
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"args": args, "text": text}) + "\n")
answers = {}
for t in g.PAGE_TOPICS:
    for w in g.PAGE_CHECK_WORDINGS:
        for n in t["names"]:
            answers[w.replace("{t}", n)] = g.page_reply(t)
for s in g.PAGE_CHECK_SUBJECTS + g.PAGE_CHECK_WIDE:
    answers[g.PAGE_CHECK_ASK.replace("{t}", s)] = g.PAGE_REFUSAL
for m, k in g.PAGE_STAGE:
    answers[m] = g.page_reply(g.page_topic(k))
reply = answers.get(text, "Hello!")
for bad in filter(None, os.environ.get("FAKE_WRONG", "").split(",")):
    if bad in text:
        reply = "[pdf: Wrong] 1. A. 2. B. 3. C. 4. D. 5. E."
print(json.dumps({"reply": reply, "prompt_tokens": 9, "new_tokens": 12}))
'''


class Fake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name) / "ferrotensor"
        self.bin.write_text(FAKE)
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IXUSR)
        self.log = Path(self.tmp.name) / "calls.jsonl"

    def run_check(self, wrong="", *extra):
        env = dict(os.environ, FAKE_GEN=str(CHAT / "gen_chat.py"), FAKE_LOG=str(self.log), FAKE_WRONG=wrong)
        return subprocess.run([sys.executable, "-I", str(CHAT / "pages_check.py"), "--bin", str(self.bin), "--model", self.tmp.name, *extra],
                              capture_output=True, text=True, env=env, timeout=120)


class Cases(unittest.TestCase):
    def test_36_page_messages_6_refusals_24_wide_refusals_and_6_stage_messages(self):
        cs = pc.cases(g)
        self.assertEqual([c[0] for c in cs].count("pages"), 36)
        self.assertEqual([c[0] for c in cs].count("refusals"), 6)
        self.assertEqual([c[0] for c in cs].count("refusals_wide"), 24)
        self.assertEqual([c[0] for c in cs].count("stage"), 6)
        self.assertEqual(len({c[1] for c in cs}), 72)
        wide = [c for c in cs if c[0] == "refusals_wide"]
        self.assertEqual([c[1] for c in wide], ["make a pdf about " + x for x in g.PAGE_CHECK_WIDE])
        self.assertTrue(all(c[2] == g.PAGE_REFUSAL for c in wide))

    def test_each_topic_is_asked_with_the_three_held_out_wordings_and_three_of_its_names(self):
        for t in g.PAGE_TOPICS:
            asked = [m for grp, m, exp in pc.cases(g) if grp == "pages" and exp == g.page_reply(t)]
            self.assertEqual(asked, [w.replace("{t}", t["names"][i]) for i, w in enumerate(g.PAGE_CHECK_WORDINGS)])

    def test_no_message_of_the_check_is_a_training_or_held_out_row(self):
        train, val, _ = g.build(rows=20000, val_rows=800, pages_share=0.10)
        g.USER_NAMES = "none"
        rows = {g.norm(u) for u, _, _, _ in train + val}
        for _, message, _ in pc.cases(g):
            self.assertNotIn(g.norm(message), rows, message)

    def test_the_right_reply_of_every_message_is_one_line_in_the_fixed_form(self):
        for _, message, expected in pc.cases(g):
            self.assertNotIn("\n", expected)
            self.assertTrue(expected.startswith("[pdf: ") or expected == g.PAGE_REFUSAL, message)


class Check(unittest.TestCase):
    def test_a_perfect_model_scores_36_6_6_and_has_no_wrong_replies(self):
        want = {m: e for _, m, e in pc.cases(g)}
        out = pc.check(lambda text: want[text], g)
        self.assertEqual(out["pages"], {"right": 36, "total": 36})
        self.assertEqual(out["refusals"], {"right": 6, "total": 6})
        self.assertEqual(out["refusals_wide"], {"right": 24, "total": 24})
        self.assertEqual(out["stage"], {"right": 6, "total": 6})
        self.assertEqual(out["wrong"], [])

    def test_a_wrong_reply_is_counted_in_its_group_and_listed_in_full(self):
        want = {m: e for _, m, e in pc.cases(g)}
        long_wrong = "[pdf: Rust] 1. Rust is a programming language. 2. It finds many memory mistakes before the program runs. 3. Programs"
        bad = {"could you make a pdf about rust": long_wrong, "make a pdf about bananas": "[pdf: Hack Hour] 1. A.",
               "make a pdf about mangoes": "Hello!", "create pdf training": g.PAGE_REFUSAL}
        out = pc.check(lambda text: bad.get(text, want[text]), g)
        self.assertEqual((out["pages"]["right"], out["refusals"]["right"], out["refusals_wide"]["right"], out["stage"]["right"]),
                         (35, 5, 23, 5))
        self.assertEqual([(w["group"], w["prompt"]) for w in out["wrong"]],
                         [("pages", "could you make a pdf about rust"), ("refusals", "make a pdf about bananas"),
                          ("refusals_wide", "make a pdf about mangoes"), ("stage", "create pdf training")])
        self.assertEqual(out["wrong"][0]["reply"], long_wrong)
        self.assertEqual(out["wrong"][0]["expected"], g.page_reply(g.page_topic("rust")))

    def test_the_reply_has_to_match_word_for_word(self):
        want = {m: e for _, m, e in pc.cases(g)}
        near = lambda text: want[text].replace("1. ", "1) ", 1) if text.startswith("hey make me") else want[text]
        out = pc.check(near, g)
        self.assertEqual(out["stage"]["right"], 5)
        padded = pc.check(lambda text: want[text] + " ", g)  # a trailing space is not a fault: the reply is stripped
        self.assertEqual(padded["wrong"], [])
        lower = pc.check(lambda text: want[text].lower(), g)
        self.assertEqual(lower["pages"]["right"] + lower["refusals"]["right"] + lower["refusals_wide"]["right"] + lower["stage"]["right"], 0)


class CommandLine(Fake):
    def test_prints_one_json_object_and_asks_each_message_in_a_fresh_conversation_with_the_shared_reply_length(self):
        run = self.run_check()
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        self.assertEqual(len(run.stdout.strip().splitlines()), 1)
        out = json.loads(run.stdout)
        self.assertEqual((out["pages"]["right"], out["refusals"]["right"], out["stage"]["right"]), (36, 6, 6))
        self.assertEqual(out["refusals_wide"], {"right": 24, "total": 24})
        calls = [json.loads(l) for l in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 72)
        for c in calls:
            self.assertEqual(c["args"][0], "chat")
            self.assertEqual(c["args"][c["args"].index("--max-new-tokens") + 1], str(page_limits.REPLY_TOKENS))
            self.assertIn("--json", c["args"])
            self.assertEqual(len(c["text"].splitlines()), 1)

    def test_wrong_replies_are_listed_and_saved(self):
        save = Path(self.tmp.name) / "check.json"
        run = self.run_check("about the gpu,make a pdf about poetry", "--save", str(save))
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        out = json.loads(run.stdout)
        self.assertEqual((out["pages"]["right"], out["refusals"]["right"]), (35, 5))
        self.assertEqual(json.loads(save.read_text()), out)
        self.assertEqual(out["wrong"][0]["reply"], "[pdf: Wrong] 1. A. 2. B. 3. C. 4. D. 5. E.")

    def test_a_dead_binary_gives_error_replies_that_are_wrong_not_a_crash(self):
        run = subprocess.run([sys.executable, "-I", str(CHAT / "pages_check.py"), "--bin", "/usr/bin/false", "--model", self.tmp.name],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        out = json.loads(run.stdout)
        self.assertEqual(out["pages"]["right"], 0)
        self.assertTrue(all(w["reply"].startswith("ERROR") for w in out["wrong"]))
        self.assertEqual(len(out["wrong"]), 72)


if __name__ == "__main__":
    unittest.main()
