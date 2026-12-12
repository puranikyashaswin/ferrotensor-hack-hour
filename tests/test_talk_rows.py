"""Tests for the talk rows of chat/gen_chat.py (list S). Standard library only; no GPU, no model.

Run: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import importlib.util
import json
import re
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


g = load("gen_chat_for_talk_rows", CHAT / "gen_chat.py")
_C = {}


def small(share, seed=1, rows=8000, val_rows=300):
    key = (share, seed, rows, val_rows)
    if key not in _C:
        _C[key] = g.build(seed=seed, rows=rows, val_rows=val_rows, talk_share=share)
        g.USER_NAMES = "none"
    return _C[key]


class TalkRows(unittest.TestCase):
    def test_share_zero_has_no_talk_rows_and_adds_nothing(self):
        train, val, _ = small(0.0)
        self.assertFalse([r for r in train + val if r[2] in g.TALK_KINDS])

    def test_other_rows_stay_those_of_share_zero(self):
        for seed in (1, 2):
            base, bval, _ = small(0.0, seed)
            for share in (0.05, 0.09):
                more, mval, _ = small(share, seed)
                self.assertEqual(len(base), len(more))
                pos = [i for i, r in enumerate(more) if r[2] in g.TALK_KINDS]
                self.assertTrue(pos)
                self.assertEqual([r for i, r in enumerate(more) if i not in set(pos)],
                                 [r for i, r in enumerate(base) if i not in set(pos)])

    def test_shares_of_the_four_kinds(self):
        train, _, _ = small(0.09, 1, rows=20000)
        n = len(train)
        for k, part in g.TALK_PARTS.items():
            got = sum(r[2] == k for r in train)
            self.assertAlmostEqual(got / n, 0.09 * part, delta=0.002, msg=k)
        self.assertAlmostEqual(sum(g.TALK_PARTS.values()), 1.0)

    def test_no_exam_or_probe_message_in_the_files(self):
        probe = {g.norm(m["text"]) for m in json.loads((CHAT / "talk_probe.json").read_text(encoding="utf-8"))["messages"]}
        self.assertEqual(probe, g.PROBE_NORMS)
        for seed in (1, 2, 3):
            train, val, _ = small(0.09, seed, rows=20000, val_rows=500)
            for u, _, _, _ in train + val:
                self.assertNotIn(g.norm(u), probe, u)
                self.assertNotIn(g.norm(u), g.EXAM_NORMS, u)

    def test_talk_wordings_are_new_and_not_probe_messages(self):
        words = [w for w in g.TALK_HELLO] + [w for w, _, _ in g.TALK_REACT]
        for w in words:
            self.assertNotIn(g.norm(w), g._TOPIC_WORDS, w)
            self.assertNotIn(g.norm(w), g.PROBE_NORMS, w)
            self.assertNotIn(g.norm(w), g.EXAM_NORMS, w)
        self.assertEqual(len(words), len({g.norm(w) for w in words}))

    def test_replies_are_the_replies_of_the_base_topics(self):
        train, val, _ = small(0.09, 1)
        allowed = {"talk_hello": set(g.TOPICS["hi"]["replies"]),
                   "talk_react": set(sum((g.TOPICS[k]["replies"] for k in ("really", "ok", "cool", "hmm")), [])),
                   "talk_nonsense": set(g.NONSENSE_REPLIES), "talk_unknown": set(g.UNKNOWN_REPLIES)}
        seen = set()
        for u, r, k, _ in train + val:
            if k in allowed:
                self.assertIn(r, allowed[k], (u, r))
                seen.add(k)
        self.assertEqual(seen, set(g.TALK_KINDS))

    def test_nonsense_replies_are_honest(self):
        for r in g.NONSENSE_REPLIES:
            self.assertLessEqual(len(r.split()), g.MAX_WORDS)
            self.assertFalse(re.match(r"(I can\b|I will|Yes|Sure|Of course)", r), r)
            self.assertNotIn("CUDA", r)
        self.assertEqual(len(g.NONSENSE_REPLIES), len(set(g.NONSENSE_REPLIES)))

    def test_unknown_subjects_are_wide_and_leave_the_weather_alone(self):
        s = g.TALK_UNKNOWN_SUBJECTS
        self.assertGreaterEqual(len(s), 300)
        self.assertEqual(len(s), len(set(s)))
        self.assertNotIn("rain", s)
        for q in g.TALK_UNKNOWN_Q:
            self.assertNotIn(g.norm(q.replace("{s}", "x")), g._TOPIC_WORDS)

    def test_held_out_wordings_differ_from_training_ones(self):
        train, val, _ = small(0.09, 1, rows=20000, val_rows=800)
        for k in ("talk_hello", "talk_react"):
            tw = {u for u, _, kk, _ in train if kk == k}
            vw = {u for u, _, kk, _ in val if kk == k}
            self.assertTrue(vw)
            self.assertFalse(tw & vw)

    def test_a_card_build_with_talk_rows_works_and_keeps_the_other_rows(self):
        card = g.load_card_module().load(str(CHAT / "cards" / "example-hinglish.json"))
        a, _, _ = g.build(rows=4000, val_rows=100, card=card)
        b, _, _ = g.build(rows=4000, val_rows=100, card=card, talk_share=0.09)
        g.USER_NAMES = "none"
        pos = {i for i, r in enumerate(b) if r[2] in g.TALK_KINDS}
        self.assertTrue(pos)
        self.assertEqual([r for i, r in enumerate(b) if i not in pos], [r for i, r in enumerate(a) if i not in pos])

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", d, "--rows", "3000", "--val-rows", "100",
                                "--talk-share", "0.1"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            labels = (Path(d) / "chat_labels.tsv").read_text(encoding="utf-8").split("\n")
            self.assertTrue(any(x.startswith("talk_nonsense") for x in labels))


def small_how(talk, how, seed=1, rows=8000, val_rows=300):
    key = ("how", talk, how, seed, rows, val_rows)
    if key not in _C:
        _C[key] = g.build(seed=seed, rows=rows, val_rows=val_rows, talk_share=talk, how_share=how)
        g.USER_NAMES = "none"
    return _C[key]


class TalkHowRows(unittest.TestCase):
    """List S2: the kind talk_how, more wordings of 'how are you'."""

    def test_default_has_no_how_rows(self):
        train, val, _ = small_how(0.09, 0.0)
        self.assertFalse([r for r in train + val if r[2] == g.TALK_HOW_KIND])

    def test_how_rows_replace_rows_and_leave_the_talk_rows_and_the_rest_alone(self):
        for seed in (1, 2):
            base, _, _ = small_how(0.09, 0.0, seed)
            more, _, _ = small_how(0.09, 0.03, seed)
            self.assertEqual(len(base), len(more))
            pos = {i for i, r in enumerate(more) if r[2] == g.TALK_HOW_KIND}
            self.assertEqual(len(pos), round(len(more) * 0.03))
            self.assertEqual([r for i, r in enumerate(more) if i not in pos], [r for i, r in enumerate(base) if i not in pos])

    def test_replies_are_those_of_how_are_you(self):
        train, _, _ = small_how(0.09, 0.03)
        right = set(g.fill(r, "Asha", g.DEFAULT_PLACE, g.DEFAULT_SIZE) for r in g.TOPICS["how_are_you"]["replies"])
        rows = [r for r in train if r[2] == g.TALK_HOW_KIND]
        self.assertTrue(rows)
        self.assertTrue(all(r[1] in right for r in rows))

    def test_no_wording_is_a_probe_message_or_85_percent_like_one(self):
        import difflib
        probe = {g.norm(m["text"]) for m in json.loads((CHAT / "talk_probe.json").read_text(encoding="utf-8"))["messages"]}
        self.assertGreater(len(g.TALK_HOW), 100)
        for w in g.TALK_HOW:
            for p in probe:
                self.assertLess(difflib.SequenceMatcher(None, g.norm(w), p).ratio(), 0.85, (w, p))

    def test_no_row_is_a_probe_or_exam_message_and_the_held_out_wordings_differ(self):
        train, val, _ = small_how(0.09, 0.03, 1, rows=20000, val_rows=800)
        for u, _, k, _ in train + val:
            if k == g.TALK_HOW_KIND:
                self.assertNotIn(g.norm(u), g.PROBE_NORMS, u)
                self.assertNotIn(g.norm(u), g.EXAM_NORMS, u)
                self.assertNotIn(g.norm(u), g._TOPIC_WORDS, u)
        tw = {u for u, _, k, _ in train if k == g.TALK_HOW_KIND}
        vw = {u for u, _, k, _ in val if k == g.TALK_HOW_KIND}
        self.assertTrue(vw)
        self.assertFalse(tw & vw)

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", d, "--rows", "3000", "--val-rows", "100",
                                "--how-share", "0.1"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            labels = (Path(d) / "chat_labels.tsv").read_text(encoding="utf-8").split("\n")
            self.assertTrue(any(x.startswith("talk_how") for x in labels))


def small_follow(follow, seed=1, rows=8000, val_rows=300, how=0.03):
    key = ("follow", follow, seed, rows, val_rows, how)
    if key not in _C:
        _C[key] = g.build(seed=seed, rows=rows, val_rows=val_rows, talk_share=0.09, how_share=how, follow_share=follow)
        g.USER_NAMES = "none"
    return _C[key]


def follow_replies():
    fill = lambda r: g.fill(r, "Asha", g.DEFAULT_PLACE, g.DEFAULT_SIZE)
    out = {k: {fill(r) for r in v} for k, v in g.FOLLOW_REPLIES.items()}
    for k, t in g.FOLLOW_TOPICS.items():
        out[k] = {fill(r) for r in g.TOPICS[t]["replies"]}
    return out


class TalkFollowRows(unittest.TestCase):
    """List S3: the kind talk_follow, short follow-ups in a conversation."""

    def test_default_has_no_follow_rows_and_the_kind_is_last(self):
        self.assertEqual(g.DEFAULT_FOLLOW_SHARE, 0.0)
        self.assertEqual(g.ADDED_KINDS[-len(g.WIDE_KINDS) - 1], g.TALK_FOLLOW_KIND)  # the wide kinds come after it
        train, val, _ = small_follow(0.0)
        self.assertFalse([r for r in train + val if r[2] == g.TALK_FOLLOW_KIND])

    def test_follow_rows_replace_rows_and_leave_every_other_row_alone(self):
        for seed in (1, 2):
            base, _, _ = small_follow(0.0, seed)
            more, _, _ = small_follow(0.03, seed)
            self.assertEqual(len(base), len(more))
            pos = {i for i, r in enumerate(more) if r[2] == g.TALK_FOLLOW_KIND}
            self.assertEqual(len(pos), round(len(more) * 0.03))
            self.assertEqual([r for i, r in enumerate(more) if i not in pos], [r for i, r in enumerate(base) if i not in pos])

    def test_every_class_has_wordings_and_rows_and_every_reply_is_short_and_not_a_hello(self):
        train, _, _ = small_follow(0.03, 1, rows=20000)
        rows = [r for r in train if r[2] == g.TALK_FOLLOW_KIND]
        self.assertEqual({c for c, _ in g.FOLLOW_PART}, set(g.FOLLOW_WORDS))
        for c, ws in g.FOLLOW_WORDS.items():
            self.assertGreaterEqual(len(ws), 20, c)
        allowed = set().union(*follow_replies().values())
        self.assertTrue(all(r[1] in allowed for r in rows))
        for rs in g.FOLLOW_REPLIES.values():
            for r in rs:
                self.assertLessEqual(len(r.split()), g.MAX_WORDS, r)
        for r in g.FOLLOW_REPLIES["b"] + g.FOLLOW_REPLIES["d"] + g.FOLLOW_REPLIES["a"] + g.FOLLOW_REPLIES["e"]:
            self.assertFalse(re.match(r"(hello|hi|hey)\b", r.lower()), r)
            self.assertNotRegex(r.lower(), r"\b(i will|i can play|i can sing|i can show|i can write|i can search|later|remember)\b", r)

    def test_each_class_gets_the_reply_of_its_own_kind(self):
        train, val, _ = small_follow(0.1, 1, rows=20000, val_rows=800)
        reps = follow_replies()
        checks = (("music", "c_music"), ("food", "c_food"), ("joke", "c_joke"), ("go on", "b"), ("what else", "b"), ("feelings", "c_line"),
                  ("small talk", "c_line"), ("lonely", "sad"), ("exhausted", "tired"),
                  ("and you", "e"), ("how about you", "e"))
        seen = set()
        for u, r, k, _ in train + val:
            if k != g.TALK_FOLLOW_KIND:
                continue
            for word, cls in checks:
                if word in u.lower():
                    self.assertIn(r, reps[cls], (u, r))
                    seen.add(word)
        self.assertEqual(seen, {w for w, _ in checks})

    def test_no_class_a_wording_says_thanks_or_asks_back(self):
        for w in g.FOLLOW_WORDS["a"]:
            self.assertNotRegex(w, r"thank", w)
            self.assertNotRegex(w, r"\b(you|yourself|your)\b", w)
        for rs in (g.FOLLOW_REPLIES["a"], g.FOLLOW_REPLIES["e"]):
            for r in rs:
                self.assertNotRegex(r.lower(), r"thank", r)

    def test_no_class_a_row_in_the_data_says_thanks_or_asks_back(self):
        train, val, _ = small_follow(0.1, 1, rows=20000, val_rows=800)
        a_replies = {g.fill(r, "Asha", g.DEFAULT_PLACE, g.DEFAULT_SIZE) for r in g.FOLLOW_REPLIES["a"]}
        for u, r, k, _ in train + val:
            if k == g.TALK_FOLLOW_KIND and r in a_replies:
                self.assertNotRegex(u.lower(), r"thank|\byou\b|yourself", u)

    def test_class_e_says_how_they_are_and_asks_back_and_gets_a_glad_answering_reply(self):
        self.assertIn(("e", 2), g.FOLLOW_PART)
        self.assertGreaterEqual(len(g.FOLLOW_WORDS["e"]), 25)
        for w in g.FOLLOW_WORDS["e"]:
            self.assertRegex(w, r"\b(and you|and yourself|how about you|how about yourself|what about you|how are you)\b", w)
            self.assertRegex(w, r"\b(good|fine|great|well|okay|alright|bad|all good)\b", w)
        self.assertTrue(6 <= len(g.FOLLOW_REPLIES["e"]) <= 10)
        for r in g.FOLLOW_REPLIES["e"]:
            self.assertLessEqual(len(r.split()), g.MAX_WORDS, r)
            self.assertRegex(r, r"\btoo\b", r)
            self.assertNotRegex(r.lower(), r"^(hello|hi|hey)\b|thank|\b(i will|later|remember)\b", r)
        train, val, _ = small_follow(0.1, 1, rows=20000, val_rows=800)
        e_replies = follow_replies()["e"]
        rows = [r for r in train + val if r[2] == g.TALK_FOLLOW_KIND and r[1] in e_replies]
        self.assertGreater(len(rows), 100)
        asks = [u for u, _, _, _ in rows if re.search(r"yo|\bu\b|\bya\b", u.lower())]
        self.assertGreaterEqual(len(asks), 0.9 * len(rows))

    def test_the_one_word_subjects_are_wordings_except_the_held_out_ones_and_nonsense_rows_do_not_hold_them(self):
        every = [x for ws in g.FOLLOW_WORDS.values() for x in ws]
        for w in ("music", "food"):
            self.assertIn(w, every)
        for w in ("jokes", "feelings"):  # held-out messages: the rows carry other wordings of the subject
            self.assertNotIn(w, every)
            self.assertTrue(any(w in x for x in every))
        for w in ("music", "food", "jokes", "feelings"):
            self.assertNotIn(w, g.NONSENSE_NOUNS)
            self.assertNotIn(w, g.NONSENSE_ADJ)
            self.assertNotIn(w, g.NONSENSE_REPEAT)

    def test_no_wording_is_a_held_out_message_or_85_percent_like_one(self):
        import difflib
        held = {g.norm(m) for c in json.loads((CHAT / "talk_convos_heldout.json").read_text(encoding="utf-8"))["conversations"] for m in c["messages"]}
        self.assertEqual(g.HELDOUT_NORMS, held)
        self.assertGreater(len(held), 25)
        for ws in g.FOLLOW_WORDS.values():
            for w in ws:
                self.assertNotIn(g.norm(w), g._TOPIC_WORDS, w)
                for h in held:
                    self.assertLess(difflib.SequenceMatcher(None, g.norm(w), h).ratio(), 0.85, (w, h))

    def test_the_filter_drops_an_equal_and_a_close_wording_and_keeps_a_far_one(self):
        out = g._far_from_heldout(["go on", "go ons", "pretty good thanks!", "keep going", "carry on", "doing okay"])
        self.assertNotIn("go on", out)
        self.assertNotIn("go ons", out)
        self.assertNotIn("doing okay", out)
        self.assertIn("keep going", out)
        self.assertIn("carry on", out)

    def test_no_row_is_a_held_out_probe_or_exam_message_and_the_held_out_wordings_differ(self):
        train, val, _ = small_follow(0.03, 1, rows=20000, val_rows=800)
        for u, _, k, _ in train + val:
            if k == g.TALK_FOLLOW_KIND:
                for bad in (g.HELDOUT_NORMS, g.PROBE_NORMS, g.EXAM_NORMS, g._TOPIC_WORDS):
                    self.assertNotIn(g.norm(u), bad, u)
        tw = {u for u, _, k, _ in train if k == g.TALK_FOLLOW_KIND}
        vw = {u for u, _, k, _ in val if k == g.TALK_FOLLOW_KIND}
        self.assertTrue(vw)
        self.assertFalse(tw & vw)
        for ws in g.FOLLOW_WORDS.values():
            self.assertTrue(g._split(ws, True), ws[:2])

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", d, "--rows", "3000", "--val-rows", "100",
                                "--follow-share", "0.1"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            labels = (Path(d) / "chat_labels.tsv").read_text(encoding="utf-8").split("\n")
            self.assertTrue(any(x.startswith("talk_follow") for x in labels))


if __name__ == "__main__":
    unittest.main()
