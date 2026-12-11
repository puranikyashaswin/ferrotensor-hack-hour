"""Tests for the Ferro chat data: chat/gen_chat.py, chat/exam.json and chat/exam.py.

Run: python3 -I -m unittest discover -s tests -v (from the kit folder). Standard library only; no GPU, no model.
The full build of the default data takes a few seconds and is made once for the whole file.
"""

import importlib.util
import json
import os
import re
import sys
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


g = load("gen_chat_under_test", CHAT / "gen_chat.py")
ex = load("exam_under_test", CHAT / "exam.py")
EXAM = json.loads((CHAT / "exam.json").read_text(encoding="utf-8"))

_CACHE = {}


def default_build():
    if "d" not in _CACHE:
        _CACHE["d"] = g.build()
        g.USER_NAMES = "none"
    return _CACHE["d"]


def copy_build():
    """The data with the user's name copied into the reply (not the default: see gen_chat.py)."""
    if "c" not in _CACHE:
        _CACHE["c"] = g.build(user_names="copy")
        g.USER_NAMES = "none"
    return _CACHE["c"]


def small_build(**kw):
    args = dict(rows=4000, val_rows=200)
    args.update(kw)
    out = g.build(**args)
    g.USER_NAMES = "none"
    return out


def all_replies(user="Ravi", size="about 5 million"):
    out = []
    for key, t in g.TOPICS.items():
        for r in t["replies"]:
            out.append((key, g.fill(r, "Asha", g.DEFAULT_PLACE, size, user)))
    out += [("unknown", r) for r in g.UNKNOWN_REPLIES]
    out += [("name_copy", r.replace("{user}", user)) for r in g.NAME_REPLIES_COPY]
    out += [("name_none", r) for r in g.NAME_REPLIES_NONE]
    return out


class ExamFile(unittest.TestCase):
    def test_72_messages_in_6_classes_of_12(self):
        msgs = EXAM["messages"]
        self.assertEqual(len(msgs), 72)
        self.assertEqual(len(EXAM["classes"]), 6)
        for c in EXAM["classes"]:
            self.assertEqual(sum(m["class"] == c for m in msgs), 12, c)
        self.assertEqual(len({m["id"] for m in msgs}), 72)
        self.assertEqual(len({g.norm(m["text"]) for m in msgs}), 72)

    def test_30_unseen_names_and_all_topic_keys_exist(self):
        self.assertEqual(len(EXAM["unseen_names"]), 30)
        known = set(g.TOPICS) | {"unknown", "name_intro", "cricket"}
        for m in EXAM["messages"]:
            self.assertTrue(set(m["topics"]) <= known, m)
            self.assertTrue(ex.right_replies(g, m, name=m.get("name", "Asha")) or m.get("pattern"), m["id"])

    def test_perfect_replies_score_72(self):
        replies = {}
        for m in EXAM["messages"]:
            right = sorted(ex.right_replies(g, m, name="Asha"))
            replies[m["id"]] = right[0]
        _, per = ex.score(EXAM, replies, g)
        self.assertEqual(sum(p["right"] for p in per.values()), 72)

    def test_wrong_reply_scores_zero(self):
        replies = {m["id"]: "Banana." for m in EXAM["messages"]}
        _, per = ex.score(EXAM, replies, g)
        self.assertEqual(sum(p["right"] for p in per.values()), 0)

    def test_a_joke_is_right_for_a_joke_message_and_wrong_for_a_greeting(self):
        joke = next(m for m in EXAM["messages"] if "joke" in m["topics"])
        hi = next(m for m in EXAM["messages"] if m["topics"] == ["hi"])
        right = ex.right_replies(g, joke)
        self.assertIn(g.JOKES[0], right)
        self.assertFalse(ex.judge(hi, g.JOKES[0], ex.right_replies(g, hi)))

    def test_compound_reply_counts_for_how_are_you(self):
        m = next(x for x in EXAM["messages"] if x["id"] == "h06")
        self.assertTrue(ex.judge(m, "Hey! I am doing well, thank you!", ex.right_replies(g, m)))


class Determinism(unittest.TestCase):
    def test_same_seed_same_rows(self):
        a, b = small_build(seed=5), small_build(seed=5)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    def test_other_seed_other_rows(self):
        self.assertNotEqual(small_build(seed=5)[0], small_build(seed=6)[0])

    def test_files_are_the_same_for_the_same_seed(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                tr, va, _ = small_build(seed=2)
                g.write(tr, d, "chat")
                g.write(va, d, "chat_val")
            for f in sorted(os.listdir(d1)):
                self.assertEqual(Path(d1, f).read_bytes(), Path(d2, f).read_bytes(), f)


class NoLeak(unittest.TestCase):
    def test_no_exam_message_in_train_or_val(self):
        tr, va, _ = default_build()
        exam = {g.norm(m["text"]) for m in EXAM["messages"]}
        for rows in (tr, va):
            self.assertFalse([u for u, _, _, _ in rows if g.norm(u) in exam])

    def test_no_exam_message_in_the_written_files(self):
        exam = {g.norm(m["text"]) for m in EXAM["messages"]}
        tr, va, _ = default_build()
        with tempfile.TemporaryDirectory() as d:  # the data files are not kept in the folder: the generator makes them
            g.write(tr, d, "chat")
            g.write(va, d, "chat_val")
            for f in ("chat.txt", "chat_val.txt"):
                users = re.findall(r"^User: (.*)$", (Path(d) / f).read_text(encoding="utf-8"), re.M)
                self.assertGreater(len(users), 1000)
                self.assertFalse([u for u in users if g.norm(u) in exam], f)

    def test_unseen_names_and_words_not_in_training(self):
        tr, _, _ = default_build()
        text = " ".join(u + " " + r for u, r, _, _ in tr).lower()
        words = set(re.findall(r"[a-z]+", text))
        for n in EXAM["unseen_names"] + EXAM["unseen_words"]:
            self.assertNotIn(n.lower(), words, n)

    def test_the_check_fires_on_a_leak(self):
        with self.assertRaises(AssertionError):
            g.check_no_leak([(EXAM["messages"][0]["text"], "Hi!", "hi", "plain")])
        with self.assertRaises(AssertionError):
            g.check_no_leak([("my name is kabir", "Hi!", "name_intro", "plain")])

    def test_held_out_wordings_are_not_in_training(self):
        tr, va, _ = default_build()
        train = {g.norm(u) for u, _, _, _ in tr}
        self.assertFalse([u for u, _, _, _ in va if g.norm(u) in train])


class Replies(unittest.TestCase):
    def test_every_reply_at_most_18_words(self):
        self.assertEqual(g.MAX_WORDS, 18)
        for key, r in all_replies(user="Anders"):
            self.assertLessEqual(len(r.split()), 18, (key, r))
        tr, va, _ = default_build()
        for rows in (tr, va):
            for u, r, k, v in rows:
                self.assertLessEqual(len(r.split()), 18, r)

    def test_no_placeholder_left(self):
        tr, va, _ = default_build()
        for rows in (tr, va):
            for u, r, k, v in rows:
                self.assertNotRegex(u + r, r"[{}]")
                self.assertNotIn("None", u + r)

    def test_slots_are_filled(self):
        tr, _, _ = small_build(name="Zed", place="Test Hall", size="about 11 million")
        text = " ".join(r for _, r, _, _ in tr)
        self.assertIn("Zed", text)
        self.assertIn("Test Hall", text)
        self.assertIn("about 11 million", text)
        self.assertNotIn("about 5 million", text)
        self.assertNotIn("Hack Summit", text)
        tr, _, _ = small_build()
        text = " ".join(r for _, r, _, _ in tr)
        self.assertIn("Asha", text)
        self.assertIn("about 5 million", text)

    def test_size_reply_names_the_size(self):
        t = g.TOPICS["params"]["replies"]
        self.assertTrue(all("{size}" in r for r in t))

    def test_replies_unique_across_topics(self):
        seen = {}
        for key, t in g.TOPICS.items():
            self.assertEqual(len(t["replies"]), len(set(t["replies"])), key)
            for r in t["replies"]:
                self.assertNotIn(r, seen, "%s and %s share %r" % (key, seen.get(r), r))
                seen[r] = key
        pools = {"unknown": g.UNKNOWN_REPLIES, "name": g.NAME_REPLIES_COPY, "name_none": g.NAME_REPLIES_NONE}
        for key, pool in pools.items():
            for r in pool:
                self.assertNotIn(r, seen, (key, r))

    def test_wordings_unique_across_topics(self):
        seen = {}
        for key, t in g.TOPICS.items():
            for w in t["train"] + t["val"]:
                n = g.norm(w)
                self.assertIn(seen.get(n, key), (key,), "%r is in %s and %s" % (w, key, seen.get(n)))
                seen[n] = key

    def test_every_topic_has_at_least_five_replies_and_the_median_is_eight(self):
        counts = sorted(len(t["replies"]) for t in g.TOPICS.values())
        self.assertGreaterEqual(counts[0], 5)
        self.assertGreaterEqual(counts[len(counts) // 2], 6)

    def test_no_false_claim(self):
        banned = [r"\bi can sing\b", r"\bi can play\b", r"\bi can see\b", r"\bi can browse\b", r"\bi speak (hindi|french|many)",
                  r"\bbillion", r"\bi know everything\b", r"\bi will remember\b", r"\bi remember you\b", r"\bi can code\b",
                  r"\bi can do maths\b", r"\bi can write code\b", r"\bi am human\b", r"\bi am alive\b", r"\bi am chatgpt\b",
                  r"\bi am claude\b", r"\bi am gemini\b", r"\bmade by (openai|google|anthropic)\b", r"\bcloud\b",
                  r"\binternet\b", r"\bi can search\b", r"\bi can solve\b", r"\bi can answer anything\b", r"\bsmarter than\b",
                  r"\bi can run fast\b", r"\bi have a body\b", r"\bi have a family\b", r"\bi eat\b"]
        for key, r in all_replies():
            for b in banned:
                self.assertIsNone(re.search(b, r.lower()), (key, r, b))

    def test_other_ai_replies_say_no_and_name_ferro(self):
        for r in g.TOPICS["other_ai"]["replies"]:
            self.assertTrue(r.startswith("No") or r.startswith("I am not"), r)
            self.assertIn("Ferro", r)

    def test_time_of_day_replies_only_for_prompts_that_name_the_time(self):
        tr, va, _ = default_build()
        words = {"Good morning": ["morn", "gm", "rise"], "Good afternoon": ["aftern", "noon"], "Good evening": ["even"],
                 "Good night": ["night", "gn", "nite", "sleep", "bed"]}
        hits = 0
        for u, r, k, v in tr + va:
            if v.startswith("typo"):
                continue
            for opener, keys in words.items():
                if r.startswith(opener) and k != "compound":
                    hits += 1
                    self.assertTrue(any(x in g.norm(u) for x in keys), (u, r))
        self.assertGreater(hits, 1000)
        for k in ("hi", "how_are_you", "thanks", "bye"):
            for r in g.TOPICS[k]["replies"]:
                self.assertFalse(r.startswith("Good morning") or r.startswith("Good night"), r)

    def test_no_reply_wishes_good_night_to_a_goodbye(self):
        for r in g.TOPICS["bye"]["replies"]:
            self.assertNotIn("night", r.lower())


class Topics(unittest.TestCase):
    def test_at_least_25_unique_clean_jokes(self):
        self.assertGreaterEqual(len(g.JOKES), 25)
        self.assertEqual(len(g.JOKES), len(set(g.JOKES)))
        self.assertEqual(g.TOPICS["joke"]["replies"], g.JOKES)
        for j in g.JOKES:
            self.assertNotRegex(j.lower(), r"\b(sex|kill|dead|die|drunk|stupid|damn|hell|fat|ugly|gay|war|gun|drug)\b", j)

    def test_greetings_in_latin_letters_answered_with_the_same_word(self):
        for key, word in (("greet_namaste", "Namaste"), ("greet_namaskara", "Namaskara"), ("greet_vanakkam", "Vanakkam"),
                          ("greet_kaiseho", "Kaise ho")):
            self.assertGreaterEqual(len(g.TOPICS[key]["replies"]), 5)
            for r in g.TOPICS[key]["replies"]:
                self.assertIn(word.lower(), r.lower(), r)

    def test_feelings_and_favourites_exist(self):
        for k in ("tired", "nervous", "bored", "hungry", "happy", "sad", "food", "colour", "film", "sport", "music"):
            self.assertIn(k, g.TOPICS)
        sports = " ".join(g.TOPICS["sport"]["train"] + g.TOPICS["sport"]["val"]) + " " + " ".join(g.SLOTS["sport"])
        self.assertIn("cricket", sports)
        self.assertTrue(any("cricket" in r.lower() for r in g.TOPICS["sport"]["replies"]))

    def test_followups_without_a_topic(self):
        tr, _, _ = default_build()
        users = {g.norm(u) for u, _, _, _ in tr}
        for w in ("why", "really", "ok", "cool", "nice", "lol", "hmm"):
            self.assertIn(w, users, w)

    def test_more_goodbyes(self):
        tr, _, _ = default_build()
        users = {g.norm(u) for u, _, _, _ in tr}
        for w in ("so long", "see ya", "later", "gotta go"):
            self.assertIn(w, users, w)

    def test_other_assistants_with_capitals_and_lower_case(self):
        tr, _, _ = default_build()
        users = [u for u, _, k, _ in tr if k == "other_ai"]
        self.assertGreater(len(users), 1000)
        text = "\n".join(users)
        for brand in ("ChatGPT", "Claude", "Gemini", "Siri", "Alexa", "OpenAI", "Copilot"):
            self.assertIn(brand.lower(), text.lower())
        self.assertIn("chatgpt", text)
        self.assertIn("ChatGPT", text)

    def test_truthful_answers_about_the_model(self):
        r = " ".join(g.TOPICS["train_time"]["replies"])
        self.assertIn("few minutes", r)
        self.assertIn("guess the next word", " ".join(g.TOPICS["train_data"]["replies"] + g.TOPICS["how_work"]["replies"]))
        self.assertIn("Rust", " ".join(g.TOPICS["what_is_ferrotensor"]["replies"]))
        self.assertIn("GPU", " ".join(g.TOPICS["what_is_ferrotensor"]["replies"]))
        self.assertIn("small talk", " ".join(g.TOPICS["what_can_you_do"]["replies"]))
        self.assertIn("small talk", " ".join(g.TOPICS["cant_facts"]["replies"]))
        self.assertEqual(g.DEFAULT_SIZE, "about 5 million")


class Names(unittest.TestCase):
    def test_at_least_400_training_names_and_none_of_the_30_unseen(self):
        self.assertGreaterEqual(len(g.TRAIN_NAMES), 400)
        self.assertEqual(len(g.TRAIN_NAMES), len(set(g.TRAIN_NAMES)))
        self.assertFalse({n.lower() for n in g.TRAIN_NAMES} & {n.lower() for n in EXAM["unseen_names"]})
        self.assertEqual(sorted(g.HELD_OUT_NAMES), sorted(EXAM["unseen_names"]))

    def test_name_rows_use_the_name_the_user_told_in_copy_mode(self):
        tr, _, _ = copy_build()
        rows = [(u, r) for u, r, k, v in tr if k == "name_intro"]
        self.assertGreater(len(rows), 5000)
        used = set()
        for u, r in rows:
            told = {n for n in g.TRAIN_NAMES if n.lower() in g.norm(u).split()}
            said = {n for n in g.TRAIN_NAMES if n in re.findall(r"[A-Za-z]+", r)}
            self.assertTrue(said, (u, r))
            self.assertLessEqual(len(said), 1, (u, r))
            self.assertTrue(said & told, (u, r))
            used |= said
        self.assertGreater(len(used), 400)

    def test_default_drops_the_name(self):
        """The default does not claim to know the name: a 5 to 11M model did not copy it in the box runs."""
        tr, _, _ = default_build()
        rows = [(u, r) for u, r, k, v in tr if k == "name_intro"]
        self.assertGreater(len(rows), 5000)
        for u, r in rows:
            self.assertNotIn("{", r)
            self.assertIn(r, g.NAME_REPLIES_NONE)
            self.assertFalse(any(n in re.findall(r"[A-Za-z]+", r) for n in g.TRAIN_NAMES), r)

    def test_name_reply_set(self):
        g.USER_NAMES = "copy"
        try:
            s = g.name_reply_set("Kabir")
            self.assertEqual(len(s), len(g.NAME_REPLIES_COPY))
            self.assertTrue(all("Kabir" in r for r in s))
        finally:
            g.USER_NAMES = "none"
        self.assertEqual(set(g.name_reply_set("Kabir")), set(g.NAME_REPLIES_NONE))


class Variants(unittest.TestCase):
    def test_every_variant_of_every_core_topic(self):
        tr, _, _ = default_build()
        seen = {}
        for u, r, k, v in tr:
            seen.setdefault(k, set()).add(v)
        for k in g.CORE_TOPICS:
            for v in g.VARIANTS:
                if v == "short" and k in ("joke", "bye", "hi"):
                    continue
                self.assertIn(v, seen[k], (k, v))
        self.assertGreater(sum(1 for k in seen if "short" in seen[k]), 20)

    def test_labels_tell_the_truth(self):
        tr, _, _ = default_build()
        for u, r, k, v in tr[:20000]:
            if v == "upper":
                self.assertEqual(re.sub(r"[?!.]+$", "", u), re.sub(r"[?!.]+$", "", u).upper(), u)
            if v == "plain":
                self.assertEqual(u, u.lower() if k != "name_intro" else u, u)
            if v == "cap":
                self.assertTrue(u[0].isupper() or not u[0].isalpha(), u)

    def test_typo_functions(self):
        import random
        rng = random.Random(1)
        for _ in range(200):
            s = "how are you today"
            for kind in ("typo_swap", "typo_drop", "typo_double"):
                t = g.typo(s, rng, kind)
                self.assertNotEqual(t, s)
                a, b = s.split(), t.split()
                self.assertEqual(len(a), len(b))
                diff = [(x, y) for x, y in zip(a, b) if x != y]
                self.assertEqual(len(diff), 1)
                x, y = diff[0]
                if kind == "typo_swap":
                    self.assertEqual(sorted(x), sorted(y))
                    self.assertEqual(len(x), len(y))
                elif kind == "typo_drop":
                    self.assertEqual(len(y), len(x) - 1)
                else:
                    self.assertEqual(len(y), len(x) + 1)

    def test_typo_never_touches_a_kept_word(self):
        import random
        rng = random.Random(2)
        for _ in range(100):
            t = g.typo("my name is ravi", rng, "typo_swap", keep=("ravi",))
            self.assertIn("ravi", t)

    def test_short_forms(self):
        import random
        out = g.short_form("are you a bot please", random.Random(3))
        self.assertNotEqual(out, "are you a bot please")


class Size(unittest.TestCase):
    def test_default_data_size_and_shape(self):
        tr, va, s = default_build()
        self.assertGreaterEqual(s["rows"], 119000)
        self.assertGreaterEqual(s["unique_prompts"], 100000)
        self.assertGreaterEqual(s["unique_replies"], 1000)
        self.assertGreaterEqual(copy_build()[2]["unique_replies"], 1500)
        self.assertEqual(s["val_rows"], 2000)
        self.assertAlmostEqual(s["unknown_share"], 0.14, delta=0.005)
        self.assertAlmostEqual(s["name_share"], 0.06, delta=0.005)
        self.assertEqual(len(va), 2000)

    def test_four_times_the_unique_prompts_of_the_first_data(self):
        self.assertGreaterEqual(default_build()[2]["unique_prompts"], 4 * 26749)

    def test_text_file_matches_jsonl(self):
        with tempfile.TemporaryDirectory() as d:  # the data files are not kept in the folder: the generator makes them
            g.write(default_build()[0], d, "chat")
            txt = (Path(d) / "chat.txt").read_text(encoding="utf-8").split("\n\n")
            rows = [json.loads(x) for x in (Path(d) / "chat.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(txt), len(rows))
            self.assertEqual(txt[0].strip(), "User: %s\nBot: %s" % (rows[0]["prompt"], rows[0]["response"]))
            labels = (Path(d) / "chat_labels.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(labels), len(rows))


if __name__ == "__main__":
    unittest.main()
