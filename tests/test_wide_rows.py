"""Tests for the wide talk rows of chat/gen_chat.py (round 5). Standard library only; no GPU, no model.

Run: python3 -I -m unittest discover -s tests -p test_wide_rows.py (from the kit folder).
"""

import difflib
import importlib.util
import json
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


g = load("gen_chat_for_wide_rows", CHAT / "gen_chat.py")
HELD = json.loads((CHAT / "talk_wide_heldout.json").read_text(encoding="utf-8"))
_C = {}


def small(share, seed=1, rows=12000, val_rows=400, **kw):
    key = (share, seed, rows, val_rows, repr(sorted(kw.items())))
    if key not in _C:
        _C[key] = g.build(seed=seed, rows=rows, val_rows=val_rows, talk_share=0.09, how_share=0.03, wide_share=share, **kw)
        g.USER_NAMES = "none"
    return _C[key]


class WideRows(unittest.TestCase):
    def test_kinds_come_last_and_default_is_off(self):
        self.assertEqual(g.ADDED_KINDS[-len(g.WIDE_KINDS):], g.WIDE_KINDS)
        self.assertEqual(g.DEFAULT_WIDE_SHARE, 0.0)
        train, val, _ = small(0.0)
        self.assertFalse([r for r in train + val if r[2] in g.WIDE_KINDS])

    def test_other_rows_stay_those_of_share_zero(self):
        base, _, _ = small(0.0, 2)
        more, _, _ = small(0.10, 2)
        self.assertEqual(len(base), len(more))
        pos = {i for i, r in enumerate(more) if r[2] in g.WIDE_KINDS}
        self.assertTrue(pos)
        self.assertEqual([r for i, r in enumerate(more) if i not in pos], [r for i, r in enumerate(base) if i not in pos])

    def test_shares_of_the_four_kinds(self):
        train, _, _ = small(0.10, 1, rows=30000)
        for k, part in g.WIDE_PARTS.items():
            self.assertAlmostEqual(sum(r[2] == k for r in train) / len(train), 0.10 * part, delta=0.002, msg=k)
        self.assertAlmostEqual(sum(g.WIDE_PARTS.values()), 1.0)

    def test_replies_are_short_and_rude_replies_never_thank(self):
        for k, replies in g.WIDE_REPLIES.items():
            for r in replies:
                self.assertLessEqual(len(r.split()), g.MAX_WORDS, r)
                self.assertNotIn("\u2014", r)
                self.assertNotIn("\u2013", r)
        for r in g.WIDE_REPLIES["wide_rude"]:
            self.assertNotRegex(r.lower(), r"thank|kind of you|that is kind|sorry|hurt")
        train, val, _ = small(0.10, 1)
        for u, reply, kind, _ in train + val:
            if kind == "wide_rude":
                self.assertNotRegex(reply.lower(), r"thank|that is kind")

    def test_no_held_out_message_or_close_neighbour_is_in_the_data(self):
        held = {g.norm(m["text"]) for m in HELD["messages"]}
        self.assertEqual(held, g.WIDE_HELDOUT_NORMS)
        # three messages of the speaker are wordings of the base topics (the show quotes the reply to "who trained you"): the data
        # of the old model holds them too, so they decide nothing between old and new. Every other message is new to both.
        base = {g.norm(m["text"]) for m in HELD["messages"] if m["id"] in ("w03", "w06", "w08")}
        for seed in (1, 2, 3):
            train, val, _ = small(0.10, seed, rows=20000)
            for u, r, kind, _ in train + val:
                if kind in g.WIDE_KINDS:
                    self.assertNotIn(g.norm(u), held)
            users = {g.norm(r[0]) for r in train + val}
            self.assertFalse((held - base) & users, (held - base) & users)
        words = {g.norm(w) for classes in g.WIDE_CLASSES.values() for c in classes for w in c[3]}
        for w in words:
            for h in held:
                self.assertLess(difflib.SequenceMatcher(None, w, h).ratio(), 0.85, (w, h))
        self.assertNotIn("fuck you", words)

    def test_the_speakers_who_trained_you_stays_in_the_base_topic(self):
        words = {g.norm(w) for classes in g.WIDE_CLASSES.values() for c in classes for w in c[3]}
        self.assertFalse([w for w in words if "who trained" in w or "who made" in w or "who built" in w or "who created" in w])
        self.assertTrue(any("{name}" in r for r in g.TOPICS["trained"]["replies"]))

    def test_wide_rows_fill_the_trainers_name_and_no_slot_is_left(self):
        train, val, _ = small(0.10, 1)
        for _, reply, kind, _ in train + val:
            if kind in g.WIDE_KINDS:
                self.assertNotIn("{", reply)

    def test_the_heldout_list_is_complete(self):
        msgs = HELD["messages"]
        ids = [m["id"] for m in msgs]
        self.assertEqual(len(ids), len(set(ids)))
        for m in msgs:
            self.assertTrue(m["text"] and m["right"] and m["rule"], m)

    def test_training_questions_have_the_true_replies(self):
        replies = g.WIDE_REPLIES
        self.assertIn("You can train one like me on your own laptop. It takes one command and a few minutes.", replies["wide_make"])
        self.assertIn("The folder is on GitHub: ferrotensor-hack-hour.", replies["wide_code"])
        self.assertIn("I learned from chat lines that a small program wrote.", replies["wide_data"])
        train, val, _ = small(0.10, 1)
        data = [r for r in train if r[2] == "wide_self" and "chat lines" in r[1] and "learned" in r[1] or "lessons" in r[1]]
        self.assertTrue(data)
        self.assertFalse([r for r in data if "Hugging Face" in r[1]])

    def test_the_list_has_64_messages_and_6_fact_checks(self):
        self.assertEqual(len(HELD["messages"]), 64)
        self.assertEqual(len(HELD["fact_checks"]), 6)

    def test_cli_flag_and_no_long_dashes_in_the_files(self):
        with tempfile.TemporaryDirectory() as d:
            a = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", d, "--rows", "3000", "--val-rows", "100",
                                "--pages-share", "0", "--wide-share", "0.1"], capture_output=True, text=True)
            self.assertEqual(a.returncode, 0, a.stderr)
            labels = (Path(d) / "chat_labels.tsv").read_text(encoding="utf-8")
            self.assertIn("wide_rude", labels)
        for p in (CHAT / "gen_chat.py", CHAT / "talk_wide_heldout.json"):
            t = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", t)
            self.assertNotIn("\u2013", t)


if __name__ == "__main__":
    unittest.main()


