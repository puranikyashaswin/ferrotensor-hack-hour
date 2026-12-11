"""Tests for the style card: chat/card.py, gen_chat.py --card and card_eval.py.

Run: python3 -I -m unittest discover -s tests -v (from the kit folder). Standard library only; no GPU, no model.
"""

import copy
import hashlib
import importlib.util
import json
import random
import re
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
CHAT = TESTS.parent / "chat"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = load("gen_chat_for_card_tests", CHAT / "gen_chat.py")
cm = load("card_under_test", CHAT / "card.py")
ev = load("card_eval_under_test", CHAT / "card_eval.py")
HIN = cm.load(str(CHAT / "cards" / "example-hinglish.json"))
ENG = cm.load(str(CHAT / "cards" / "example-english.json"))
EXAM = json.loads((CHAT / "exam.json").read_text(encoding="utf-8"))
_C = {}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def card_build(card, key):
    if key not in _C:
        _C[key] = g.build(card=card)
        g.USER_NAMES = "none"
    return _C[key]


def raw(path):
    return json.loads((CHAT / "cards" / path).read_text(encoding="utf-8"))


class CardCheck(unittest.TestCase):
    def test_both_example_cards_are_valid_and_complete(self):
        for fn, name in (("example-hinglish.json", "Rudra"), ("example-english.json", "Jules")):
            errors, warnings, clean = cm.validate(raw(fn))
            self.assertEqual((errors, warnings), ([], []), fn)
            self.assertEqual(clean["name"], name)
            self.assertEqual(len(clean["facts"]), 10)
            self.assertEqual(len(clean["samples"]), 40)
            self.assertEqual(clean["case"], "lower")

    def test_only_the_name_is_required(self):
        errors, _, clean = cm.validate({"name": "Mira", "samples": raw("example-english.json")["samples"]})
        self.assertEqual(errors, [])
        self.assertEqual(clean["rates"], {"filler_start": 0.0, "filler_end": 0.0, "emoji": 0.0, "double_question": 0.0})
        self.assertEqual(clean["case"], "normal")

    def test_every_fault_is_named(self):
        base = raw("example-english.json")

        def bad(**kw):
            c = copy.deepcopy(base)
            c.update(kw)
            return cm.validate(c)[0]
        self.assertIn("name is required: 1 to 20 letters, no spaces", bad(name="Two Words")[0])
        self.assertTrue(any("unknown field 'colour'" in e for e in bad(colour="red")))
        self.assertTrue(any("case must be" in e for e in bad(case="UPPER")))
        self.assertTrue(any("unknown kind 'pet'" in e for e in bad(facts=[{"kind": "pet", "value": "dog"}])))
        self.assertTrue(any("given twice" in e for e in bad(facts=[{"kind": "city", "value": "a"}, {"kind": "city", "value": "b"}])))
        self.assertTrue(any("rates.emoji" in e for e in bad(rates={"emoji": 1.5})))
        self.assertTrue(any("unknown class 'maybe'" in e for e in bad(words={"maybe": ["x"]})))
        self.assertTrue(any("at least 30 valid sample rows, found 3" in e for e in bad(samples=base["samples"][:3])))
        self.assertTrue(any("value must be 1 to 8 words" in e for e in bad(facts=[{"kind": "city", "value": "{x}"}])))
        self.assertEqual(cm.validate([1])[0], ["the card must be one JSON object"])

    def test_bad_sample_rows_are_skipped_with_a_warning(self):
        c = raw("example-english.json")
        c["samples"] = c["samples"] + [{"prompt": "x", "response": "word " * 31}, {"prompt": "hi", "response": "again"}, "no"]
        errors, warnings, clean = cm.validate(c)
        self.assertEqual(errors, [])
        self.assertEqual(len(clean["samples"]), 40)
        self.assertEqual(warnings, ["3 sample rows skipped (not valid, repeated or too long)"])

    def test_words_are_lower_cased_when_the_case_is_lower(self):
        c = raw("example-english.json")
        c["words"] = {"hello": ["YO"]}
        self.assertEqual(cm.validate(c)[2]["words"]["hello"], ["yo"])

    def test_check_command_message(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit) as cx:
                cm.load(str(p))
            self.assertIn("name is required", str(cx.exception))


class Restyle(unittest.TestCase):
    def test_concrete_replies(self):
        # Hinglish card: class word, swap, end rule, case, fillers, emoji
        c = HIN
        self.assertEqual(cm.core("Hello! I am Ferro. How are you?", c, {"hello": 1}), "oye! main ferro. how are you?")
        self.assertEqual(cm.core("Goodbye! It was nice talking to you.", c, {"bye": 2}), "milte hai! it was mast talking to you")
        self.assertEqual(cm.core("No, I am Ferro.", c, {"no": 1}), "nahi yaar, main ferro")
        self.assertEqual(cm.core("Thank you! That is kind of you.", c, {"thanks": 0}), "thanks yaar! that is kind of you")
        self.assertEqual(cm.decorate("main ferro", c, "arre", "yaar", "😂"), "arre main ferro yaar 😂")
        self.assertEqual(cm.decorate("how are you?", c, None, "na", None), "how are you na?")
        # English card: swaps, double question mark, case
        e = ENG
        self.assertEqual(cm.core("How are you?", e, {"dq": 1}), "how r u??")
        self.assertEqual(cm.core("How are you?", e, {"dq": 0}), "how r u?")
        self.assertEqual(cm.core("No, I do not know.", e, {"no": 2}), "nah tbh, i dont know")

    def test_swaps_and_class_words(self):
        self.assertEqual(cm.core("Okay, I cannot do that, please.", ENG, {}), "ok, i cant do that, pls")
        self.assertEqual(cm.core("I am Ferro.", ENG, {}), "im ferro")
        self.assertEqual(cm.core("Thanks! Bye!", ENG, {"thanks": 1, "bye": 0}), "ty! cya!")

    def test_normal_case_card_keeps_capitals(self):
        c = cm.validate({"name": "Mira", "words": {"hello": ["Namaste there"]}, "samples": raw("example-english.json")["samples"]})[2]
        self.assertEqual(cm.core("Hello! I am Ferro.", c, {}), "Namaste there! I am Ferro.")
        c["words"]["hello"] = ["hiya"]
        self.assertEqual(cm.core("Hello! I am Ferro.", c, {}), "Hiya! I am Ferro.")

    def test_restyle_is_checked_by_the_matcher(self):
        rng = random.Random(5)
        generics = ["Hello! I am Ferro. How are you?", "Hi! I am Ferro, a tiny chat model. How are you?"]
        for card in (HIN, ENG):
            for _ in range(300):
                out = cm.restyle(rng.choice(generics), card, rng)
                self.assertTrue(cm.styled_match(out, generics, card), out)
            self.assertFalse(cm.styled_match("Hello! I am Ferro. How are you?", generics, card))
            self.assertFalse(cm.styled_match("hii i am ferro", generics, card))

    def test_rates_are_kept(self):
        rng = random.Random(9)
        n = 4000
        outs = [cm.restyle("I am Ferro.", HIN, rng) for _ in range(n)]
        emo = sum(any(e in o for e in HIN["emoji"]) for o in outs) / n
        start = sum(o.split()[0] in HIN["fillers"]["start"] for o in outs) / n
        self.assertAlmostEqual(emo, 0.12, delta=0.02)
        self.assertAlmostEqual(start, 0.20, delta=0.025)
        dq = [cm.restyle("How are you?", ENG, rng) for _ in range(n)]
        self.assertAlmostEqual(sum("??" in o for o in dq) / n, 0.4, delta=0.03)

    def test_voice_check(self):
        self.assertEqual(cm.voice_problems("hii, main ferro", HIN, required=["hello"]), [])
        self.assertEqual(cm.voice_problems("Hii, main ferro", HIN), ["case"])
        self.assertEqual(cm.voice_problems("hello! main ferro", HIN, required=["hello"]), ["missing_hello"])
        self.assertEqual(cm.voice_problems("namaste! main ferro", HIN, required=["hello"]), ["missing_hello"])
        self.assertEqual(cm.voice_problems("hello! im ferro", ENG), ["generic_hello"])
        self.assertEqual(cm.voice_problems("nahi yaar, main ferro", HIN, required=["no"]), [])
        self.assertEqual(cm.voice_problems("no, i am ferro", HIN), ["generic_no"])
        self.assertEqual(cm.voice_problems("hey hey, im ferro", ENG, required=["hello"]), [])


class StyledData(unittest.TestCase):
    def test_without_a_card_the_files_are_byte_for_byte_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            train, val, _ = g.build(rows=3000, val_rows=200, name="Rudra")
            g.write(train, d, "chat")
            g.write(val, d, "chat_val")
            # md5 values made by the v3-chat tip (commit 5d64ef4) with: gen_chat.py --rows 3000 --val-rows 200 --seed 1 --name Rudra
            self.assertEqual(md5(Path(d) / "chat.txt"), "7b0aa17ffea9727d5bbd2732674553f1")
            self.assertEqual(md5(Path(d) / "chat.jsonl"), "2c05e5c43def230eeeda067e1dbfa035")
            self.assertEqual(md5(Path(d) / "chat_val.txt"), "073c6b2cb142177c48e4ed9f0c8d05c0")
            self.assertEqual(md5(Path(d) / "chat_labels.tsv"), "673d926065ca551b8c4ceaf446957ce3")
            self.assertEqual(md5(Path(d) / "chat_val_labels.tsv"), "0d2f0adcaa0bb4fa81af19a2d09e04e0")

    def test_the_default_file_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            train, _, _ = g.build()
            g.write(train, d, "chat")
            self.assertEqual(md5(Path(d) / "chat.txt"), "943f24973272d435600d8e5724817f3d")

    def test_same_seed_same_card_same_files(self):
        a = g.build(rows=2000, val_rows=100, card=HIN)
        b = g.build(rows=2000, val_rows=100, card=HIN)
        g.USER_NAMES = "none"
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    def test_every_reply_follows_the_case_rule_and_stays_short(self):
        for card, key in ((HIN, "h"), (ENG, "e")):
            train, val, st = card_build(card, key)
            self.assertEqual(st["rows"], 120005)
            for u, r, kind, _ in train[::7] + val:
                self.assertEqual(r, r.lower(), r)
                self.assertLessEqual(len(r.split()), 24, r)

    def test_sample_rows_are_about_five_percent_and_word_for_word(self):
        for card, key in ((HIN, "h"), (ENG, "e")):
            train, _, st = card_build(card, key)
            samples = [x for x in train if x[2] == "sample"]
            self.assertEqual(len(samples), 6000)
            self.assertAlmostEqual(len(samples) / len(train), 0.05, delta=0.001)
            responses = {s["response"] for s in card["samples"]}
            self.assertEqual({r for _, r, _, _ in samples}, responses)
            self.assertEqual(sum(1 for u, _, _, v in samples if v == "sample") > 0.5 * 6000, True)

    def test_the_card_words_replace_the_generic_words_in_the_hi_topic(self):
        train, _, _ = card_build(HIN, "h")
        hi = [r for _, r, k, _ in train if k == "hi"]
        self.assertGreater(len(hi), 2000)
        for r in hi:
            self.assertTrue(re.search(r"\b(hii|oye|arre hello)\b", r), r)
            self.assertFalse(re.search(r"\b(hi|hey)\b", r), r)
            self.assertFalse(re.search(r"\bhello\b", r.replace("arre hello", "")), r)

    def test_identity_replies_say_it_is_a_small_model_trained_to_talk_like_the_guest(self):
        for card, key in ((HIN, "h"), (ENG, "e")):
            train, _, _ = card_build(card, key)
            name = card["name"].lower()
            for kind in ("who_are_you", "are_you_x", "other_ai"):
                reps = [r for _, r, k, _ in train if k == kind]
                self.assertGreater(len(reps), 500)
                self.assertTrue(all(name in r and re.search(r"model|smaller|\bai\b", r) for r in reps), [r for r in reps if name not in r][:3])
                self.assertTrue(all(re.search(r"(talk|talks|sound|chat) (like|the way) " + name, r) for r in reps), kind)
            tr = [r for _, r, k, _ in train if k == "trained"]
            self.assertTrue(all(name in r for r in tr))

    def test_each_fact_has_many_wordings_and_two_are_held_out(self):
        for card, key in ((HIN, "h"), (ENG, "e")):
            train, val, st = card_build(card, key)
            T = g.load_card_module().card_topics(card, g.TOPICS, g.EXAM_NORMS, g.norm, g.decorated_norms)
            for f in card["facts"]:
                t = T["fact_" + f["kind"]]
                self.assertEqual(len(t["val"]), 2, f["kind"])
                self.assertGreaterEqual(len(t["train"]), 12, f["kind"])
                rows = [(u, r) for u, r, k, _ in train if k == "fact_" + f["kind"]]
                self.assertEqual(len(rows), 912, f["kind"])
                self.assertEqual(len({u for u, _ in rows}) > 300, True)
                self.assertTrue(all(f["value"] in r for _, r in rows), f["kind"])
            test = st["facts_test"]
            self.assertEqual(len(test), 60)
            train_norms = {g.norm(u) for u, _, _, _ in train}
            for x in test:
                self.assertNotIn(g.norm(x["prompt"]), train_norms, x)
            self.assertEqual(len({x["kind"] for x in test}), 10)

    def test_fact_replies_replace_the_generic_topic_so_the_data_does_not_contradict_itself(self):
        train, _, _ = card_build(HIN, "h")
        food = {r for _, r, k, _ in train if k == "food"}
        self.assertTrue(all("poha" in r for r in food))
        live = {r for _, r, k, _ in train if k == "live"}
        self.assertTrue(all("indore" in r for r in live))

    def test_no_exam_message_and_no_unseen_name_in_the_data(self):
        for card, key in ((HIN, "h"), (ENG, "e")):
            train, val, _ = card_build(card, key)
            norms = {g.norm(m["text"]) for m in EXAM["messages"]}
            self.assertFalse(norms & {g.norm(u) for u, _, _, _ in train + val})
            words = set(re.findall(r"[a-z]+", " ".join(u + " " + r for u, r, _, _ in train).lower()))
            self.assertFalse(words & {n.lower() for n in EXAM["unseen_names"]})

    def test_a_sample_that_is_an_exam_message_is_left_out(self):
        c = copy.deepcopy(HIN)
        c["samples"][0] = {"prompt": "hiya there!", "response": "yo"}
        rows, left = g.sample_rows(c, 500, random.Random(1))
        self.assertEqual(left, 1)
        self.assertNotIn("hiya there!", [u for u, _, _, _ in rows])


class Eval(unittest.TestCase):
    def test_a_model_that_says_the_restyled_right_replies_scores_full_sense_and_voice(self):
        gen, topics = g, g.load_card_module().card_topics(ENG, g.TOPICS, g.EXAM_NORMS, g.norm, g.decorated_norms)
        exm = load("exam_for_card_tests", CHAT / "exam.py")
        rng = random.Random(3)
        replies = {}
        for m in EXAM["messages"]:
            gens = sorted(ev.generics_for(m, topics, gen, exm, ENG))
            replies[m["id"]] = cm.restyle(gens[0], ENG, rng)
        res = ev.score(ENG, replies)
        self.assertEqual(res["sense"], 72)
        self.assertEqual(res["sense_auto"], 72)
        self.assertEqual(res["voice"], 72)

    def test_wrong_and_generic_replies_are_caught(self):
        replies = {m["id"]: "Hello! I am Ferro." for m in EXAM["messages"]}
        res = ev.score(ENG, replies)
        self.assertLess(res["sense"], 5)
        self.assertEqual(res["voice"], 0)
        hand = ev.score(ENG, replies, {"g02": True, "g01": True})
        self.assertEqual(hand["read_by_hand"], 2)
        self.assertEqual(hand["sense"], res["sense"] + sum(1 for r in hand["rows"] if r["read_by_hand"]))

    def test_facts_are_scored_by_the_value(self):
        facts = [{"id": "a", "kind": "city", "value": "leeds", "prompt": "which town do you live in"},
                 {"id": "b", "kind": "food", "value": "chips", "prompt": "name your favourite dish"}]
        res = ev.score(ENG, {m["id"]: "yo" for m in EXAM["messages"]}, None, facts, {"a": "i live in leeds lol", "b": "pizza"})
        self.assertEqual((res["facts"], res["facts_total"]), (1, 2))

    def test_natural_questions_are_taken_for_the_kinds_of_the_card(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "q.json"
            q.write_text(json.dumps({"_note": "x", "city": ["where do you live?", "which city are you from?"],
                                     "bike": ["what do you ride?"], "food": ["what do you eat?"]}), encoding="utf-8")
            rows = ev.natural_rows(HIN, str(q))
        self.assertEqual([(r["id"], r["value"], r["prompt"]) for r in rows],
                         [("city_0", "indore", "where do you live?"), ("city_1", "indore", "which city are you from?"),
                          ("food_0", "poha", "what do you eat?")])

    def test_held_out_wordings_are_clear_questions_and_not_in_training(self):
        c = copy.deepcopy(ENG)
        c["facts"] = [{"kind": k, "value": "x"} for k in cm.FACT_KINDS]
        T = g.load_card_module().card_topics(c, g.TOPICS, g.EXAM_NORMS, g.norm, g.decorated_norms)
        self.assertEqual(T["fact_film"]["val"], ["what sort of movies do you prefer", "which kind of film do you enjoy"])
        self.assertEqual(T["fact_sport"]["val"], ["what is the sport you like to play", "which sport is yours"])
        self.assertEqual(T["fact_bike"]["val"], ["what do you commute on", "which ride do you own"])
        for kind in cm.FACT_KINDS:
            t = T["fact_" + kind]
            self.assertEqual(len(t["val"]), 2, kind)
            self.assertFalse(set(t["val"]) & set(t["train"]), kind)
            self.assertGreaterEqual(len(t["train"]), 13, kind)
        for bad in ("what do you stream these days", "what is your favourite genre", "what do you play to relax", "how do you get around"):
            self.assertFalse(any(bad in T["fact_" + k]["train"] + T["fact_" + k]["val"] for k in cm.FACT_KINDS), bad)

    def test_the_two_cards_have_the_stated_voice_marks(self):
        self.assertEqual(HIN["words"]["yes"][0], "haan")
        self.assertIn("tbh", ENG["fillers"]["start"])
        self.assertGreater(ENG["rates"]["double_question"], 0)


if __name__ == "__main__":
    unittest.main()
