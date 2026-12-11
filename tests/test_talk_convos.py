"""Tests for chat/talk_convos.py (list S2) with a fake model. Standard library only; no GPU, no model.

Run: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

CHAT = Path(__file__).resolve().parent.parent / "chat"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = load("gen_chat_for_convo_tests", CHAT / "gen_chat.py")
tc = load("talk_convos_under_test", CHAT / "talk_convos.py")
CONVOS = tc.load_convos()
NAME, PLACE, SIZE = "Asha", "Hack Summit in Bengaluru", "about 5 million"

# A fake `ferrotensor chat --json`: one JSON line per input line. A line with the word "again" gets the same reply as the line before.
FAKE = r'''#!/usr/bin/env python3
import json, sys
last = None
for i, line in enumerate(sys.stdin.read().splitlines()):
    reply = last if "again" in line and last else "reply %d to: %s" % (i, line)
    last = reply
    print(json.dumps({"reply": reply}))
'''


class Convos(unittest.TestCase):
    def test_fifteen_conversations_of_three_messages_three_for_each_of_five_kinds(self):
        self.assertEqual(len(CONVOS), 15)
        self.assertEqual(len({c["id"] for c in CONVOS}), 15)
        kinds = {}
        for c in CONVOS:
            self.assertEqual(len(c["messages"]), 3, c["id"])
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        self.assertEqual(kinds, {"hello": 3, "how_are_you": 3, "what_can_you_do": 3, "ferrotensor_event": 3, "joke": 3})

    def test_openers_of_four_kinds_are_probe_messages_and_joke_openers_are_in_no_training_wording(self):
        probe = {m["text"]: m["kind"] for m in json.loads((CHAT / "talk_probe.json").read_text(encoding="utf-8"))["messages"]}
        for c in CONVOS:
            op = c["messages"][0]
            if c["kind"] == "joke":
                self.assertNotIn(g.norm(op), g.EXAM_NORMS, op)
                self.assertNotIn(g.norm(op), g._TOPIC_WORDS, op)
                self.assertNotIn(op, probe)
            else:
                self.assertEqual(probe[op], c["kind"], op)

    def test_openers_are_not_in_the_training_rows(self):
        train, val, _ = g.build(seed=1, rows=8000, val_rows=300, talk_share=0.09)
        users = {g.norm(r[0]) for r in train + val}
        for c in CONVOS:
            self.assertNotIn(g.norm(c["messages"][0]), users, c["messages"][0])

    def test_hold_sends_one_process_all_the_messages_and_returns_one_reply_per_message(self):
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "ferrotensor")
            with open(fake, "w", encoding="utf-8") as fh:
                fh.write(FAKE)
            os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
            out = tc.hold(fake, "model", ["hello", "and you?", "say it again"])
        self.assertEqual(out, ["reply 0 to: hello", "reply 1 to: and you?", "reply 1 to: and you?"])

    def test_label_names_the_topic_of_a_reply_and_flags_a_repeat(self):
        known = {"Hi!": "greeting", "Bye!": "bye"}
        rows = tc.label(["Hi!", "Hi!", "Bye!", "something else"], known)
        self.assertEqual([r["of"] for r in rows], ["greeting", "greeting", "bye", "unknown"])
        self.assertEqual([r["repeat"] for r in rows], [False, True, False, False])

    def test_render_prints_every_message_and_reply(self):
        gen = tc.exam.load_gen(None)
        known = tc.probe_mod.known_replies(gen, NAME, PLACE, SIZE)
        replies = {c["id"]: ["r%d" % i for i in range(3)] for c in CONVOS}
        text = tc.render(CONVOS, replies, known)
        for c in CONVOS:
            for m in c["messages"]:
                self.assertIn("Guest: " + m, text)
        self.assertEqual(text.count("Ferro: r1"), 15)


HELD = tc.load_convos(str(CHAT / "talk_convos_heldout.json"))


class HeldoutConvos(unittest.TestCase):
    """The second set of conversations (list S3): fixed before the fix, never used for wordings."""

    def test_fifteen_conversations_of_three_messages_with_new_follow_ups(self):
        self.assertEqual(len(HELD), 15)
        self.assertEqual(len({c["id"] for c in HELD}), 15)
        seen = {m for c in CONVOS for m in c["messages"][1:]}
        for c in HELD:
            self.assertEqual(len(c["messages"]), 3, c["id"])
            for m in c["messages"][1:]:
                self.assertNotIn(m, seen, m)

    def test_openers_are_probe_messages_4_to_6_or_new_joke_requests(self):
        probe = json.loads((CHAT / "talk_probe.json").read_text(encoding="utf-8"))["messages"]
        by_text = {m["text"]: m for m in probe}
        first = {c["messages"][0] for c in CONVOS}
        for c in HELD:
            op = c["messages"][0]
            self.assertNotIn(op, first)
            if c["kind"] == "joke":
                self.assertNotIn(g.norm(op), g._TOPIC_WORDS, op)
                self.assertNotIn(g.norm(op), g.EXAM_NORMS, op)
                self.assertNotIn(op, by_text)
            else:
                self.assertEqual(by_text[op]["kind"], c["kind"], op)
                self.assertIn(int(by_text[op]["id"][1:]) % 8 or 8, (4, 5, 6), op)
        self.assertEqual(sorted(c["kind"] for c in HELD).count("joke"), 3)


if __name__ == "__main__":
    unittest.main()
