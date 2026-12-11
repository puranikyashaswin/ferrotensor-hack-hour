"""Tests for the page rows of chat/gen_chat.py (list H): the model writes a page (a PDF) on request.

Run: python3 -I -m unittest discover -s tests (from the kit folder). Standard library only; no GPU, no model.
"""

import hashlib
import importlib.util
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


g = load("gen_chat_for_page_tests", CHAT / "gen_chat.py")
cm = load("card_for_page_tests", CHAT / "card.py")
PAGE = re.compile(r"^\[pdf: (.+?)\] 1\. (.+?) 2\. (.+?) 3\. (.+?) 4\. (.+?) 5\. (.+)$")
_C = {}


def small(share, seed=1, rows=6000, val_rows=300, **kw):
    key = (share, seed, rows, val_rows, tuple(sorted(kw.items())))
    if key not in _C:
        _C[key] = g.build(seed=seed, rows=rows, val_rows=val_rows, pages_share=share, **kw)
        g.USER_NAMES = "none"
    return _C[key]


def sha(rows, stem):
    with tempfile.TemporaryDirectory() as d:
        g.write(rows, d, stem)
        return hashlib.sha256((Path(d) / (stem + ".jsonl")).read_bytes()).hexdigest()


class PageTexts(unittest.TestCase):
    def test_twelve_topics_with_five_points_each_and_their_names(self):
        self.assertEqual(len(g.PAGE_TOPICS), 12)
        self.assertEqual(len({t["key"] for t in g.PAGE_TOPICS}), 12)
        for t in g.PAGE_TOPICS:
            self.assertEqual(len(t["points"]), 5, t["key"])
            self.assertGreaterEqual(len(t["names"]), 3, t["key"])
            self.assertEqual(t["title"], t["title"].strip())
            for p in t["points"]:
                self.assertTrue(p.endswith("."), p)
        self.assertEqual(len({n for t in g.PAGE_TOPICS for n in t["names"]}), sum(len(t["names"]) for t in g.PAGE_TOPICS))

    def test_the_reply_is_one_line_in_the_fixed_form(self):
        for t in g.PAGE_TOPICS:
            reply = g.page_reply(t)
            self.assertNotIn("\n", reply)
            m = PAGE.match(reply)
            self.assertIsNotNone(m, reply)
            self.assertEqual(m.group(1), t["title"])
            self.assertEqual(list(m.groups()[1:]), t["points"])
        self.assertEqual(g.page_reply(g.page_topic("rust")),
                         "[pdf: Rust] 1. Rust is a programming language. 2. It finds many memory mistakes before the program runs. "
                         "3. Programs written in it are fast. 4. Its tool for building and sharing code is cargo. "
                         "5. Ferrotensor is written in it.")

    def test_28_wordings_with_a_slot_and_every_seventh_held_out(self):
        self.assertEqual(len(g.PAGE_WORDINGS), 28)
        for w in g.PAGE_WORDINGS:
            self.assertEqual(w.count("{t}"), 1, w)
        val = g.page_wordings(True)
        self.assertEqual(val, [g.PAGE_WORDINGS[6], g.PAGE_WORDINGS[13], g.PAGE_WORDINGS[20], g.PAGE_WORDINGS[27]])
        self.assertEqual(len(g.page_wordings(False)), 24)
        self.assertFalse(set(val) & set(g.page_wordings(False)))

    def test_about_300_other_subjects_and_the_fixed_refusal(self):
        self.assertGreaterEqual(len(g.PAGE_OTHER), 290)
        self.assertLessEqual(len(g.PAGE_OTHER), 350)
        self.assertEqual(len(set(g.PAGE_OTHER)), len(g.PAGE_OTHER))
        for x in g.PAGE_OTHER:
            self.assertTrue(1 <= len(x.split()) <= 3, x)
        self.assertEqual(g.PAGE_REFUSAL, "I can write a page only on what I learned. "
                                        "Try the hack hour, Ferrotensor, Rust, training, tokens or me.")
        self.assertFalse(set(g.PAGE_OTHER) & set(g.PAGE_CHECK_SUBJECTS))
        self.assertFalse(set(g.PAGE_OTHER) & set(g.PAGE_CHECK_WIDE))

    def test_no_training_subject_shares_a_word_with_a_check_subject_or_the_name_of_a_topic(self):
        words = lambda xs: {w for x in xs for w in x.split() if w not in ("the", "my")}  # noqa: E731
        self.assertFalse(words(g.PAGE_OTHER) & words(g.PAGE_CHECK_SUBJECTS + g.PAGE_CHECK_WIDE))
        names = [n for t in g.PAGE_TOPICS for n in t["names"]] + [t["title"] for t in g.PAGE_TOPICS]
        self.assertFalse(words(g.PAGE_OTHER + g.PAGE_CHECK_WIDE) & {w.lower() for w in words(names)})
        for stem in ("gpu", "token", "chat", "rust", "train", "tensor", "learn", "model", "loss", "hack", "summit", "style"):
            self.assertFalse([x for x in g.PAGE_OTHER + g.PAGE_CHECK_WIDE if stem in x], stem)

    def test_the_24_wide_subjects_are_held_out_and_of_different_kinds(self):
        self.assertEqual(len(g.PAGE_CHECK_WIDE), 24)
        self.assertEqual(len(set(g.PAGE_CHECK_WIDE)), 24)
        for x in g.PAGE_CHECK_WIDE:
            self.assertTrue(1 <= len(x.split()) <= 3, x)
            self.assertIn(g.norm(g.PAGE_CHECK_ASK.replace("{t}", x)), g.PAGE_CHECK_NORMS)
        train, val, _ = small(0.10, rows=8000, val_rows=400)
        for u, _, k, _ in train + val:
            if k.startswith("pages"):   # other rows (small talk about snow, say) are not page requests
                low = g.norm(u)
                self.assertFalse(any(re.search(r"\b%s\b" % re.escape(x), low) for x in g.PAGE_CHECK_WIDE), u)

    def test_the_refusal_part_knob_sets_the_mix_and_zero_leaves_no_refusals(self):
        for share, part in ((0.07, 0.30), (0.05, 0.30), (0.10, 0.0), (0.10, 1.0)):
            train, _, _ = small(share, rows=10000, val_rows=300, pages_refuse_part=part)
            pages = sum(1 for r in train if r[2] == "pages")
            refuse = sum(1 for r in train if r[2] == "pages_refuse")
            self.assertAlmostEqual((pages + refuse) / len(train), share, delta=0.002)
            self.assertAlmostEqual(refuse / (pages + refuse), part, delta=0.01)

    def test_both_kit_steps_default_to_no_page_rows_and_the_generator_default_stays_off(self):
        # H4: talking comes first. The page rows lowered the chat exam on every seed, so they are an option (CHAT_DATA_ARGS).
        for name in ("1-chat-train.sh", "2-style-train.sh"):
            text = (CHAT.parent / name).read_text()
            self.assertIn("--seed 1 --pages-share 0 ", text, name)
            self.assertNotIn("--pages-share 0.05 --pages-refuse-part 0.30 ${GEN", text, name)
            self.assertNotIn("--pages-share 0.10", text, name)
        self.assertIn(r'CHAT_DATA_ARGS=\"--pages-share 0.05 --pages-refuse-part 0.30\"', (CHAT.parent / "3-page-talk.sh").read_text())
        self.assertEqual(g.DEFAULT_PAGES_SHARE, 0.0)

    def test_the_default_refusal_part_is_a_fifth_and_a_bad_value_is_refused_on_the_command_line(self):
        self.assertEqual(g.PAGE_REFUSE_SHARE, 0.20)
        for bad in ("1.5", "-0.1"):
            run = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", tempfile.mkdtemp(), "--rows", "100",
                                  "--val-rows", "10", "--pages-share", "0.1", "--pages-refuse-part", bad],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 2, bad)
            self.assertIn("--pages-refuse-part", run.stderr)

    def test_the_check_has_36_page_prompts_6_refusals_and_6_stage_wordings(self):
        self.assertEqual(len(g.PAGE_CHECK_WORDINGS), 3)
        self.assertEqual(len(g.PAGE_CHECK_SUBJECTS), 6)
        self.assertEqual(len(g.PAGE_STAGE), 6)
        self.assertTrue(set(g.PAGE_CHECK_WORDINGS).isdisjoint(g.PAGE_WORDINGS))
        for _, key in g.PAGE_STAGE:
            g.page_topic(key)


class PageRows(unittest.TestCase):
    def test_the_same_seed_gives_the_same_rows_and_files(self):
        a = g.build(seed=3, rows=3000, val_rows=200, pages_share=0.10)
        b = g.build(seed=3, rows=3000, val_rows=200, pages_share=0.10)
        g.USER_NAMES = "none"
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(sha(a[0], "chat"), sha(b[0], "chat"))
        c = g.build(seed=4, rows=3000, val_rows=200, pages_share=0.10)
        g.USER_NAMES = "none"
        self.assertNotEqual(a[0], c[0])

    def test_every_page_reply_parses_and_belongs_to_a_topic(self):
        train, val, _ = small(0.10)
        pages = {g.page_reply(t): t for t in g.PAGE_TOPICS}
        n = 0
        for rows in (train, val):
            for user, reply, kind, _ in rows:
                if kind == "pages":
                    n += 1
                    self.assertIn(reply, pages)
                    self.assertIsNotNone(PAGE.match(reply), reply)
                    self.assertNotIn("\n", reply)
                elif kind == "pages_refuse":
                    self.assertEqual(reply, g.PAGE_REFUSAL)
                else:
                    self.assertFalse(reply.startswith("[pdf:"), (user, reply))
                    self.assertNotEqual(reply, g.PAGE_REFUSAL)
        self.assertGreater(n, 400)
        topics_seen = {PAGE.match(r).group(1) for _, r, k, _ in train if k == "pages"}
        self.assertEqual(topics_seen, {t["title"] for t in g.PAGE_TOPICS})

    def test_the_share_is_met_and_the_refusals_are_a_fifth_of_it(self):
        for share in (0.10, 0.05):
            train, val, _ = small(share, rows=10000, val_rows=500)
            # The training share is exact; the held-out file is cut from three times its size after a shuffle, so it is near.
            for rows, n, delta in ((train, len(train), 0.002), (val, len(val), 0.03)):
                pages = sum(1 for r in rows if r[2] == "pages")
                refuse = sum(1 for r in rows if r[2] == "pages_refuse")
                self.assertAlmostEqual((pages + refuse) / n, share, delta=delta, msg=share)
                if rows is train:
                    self.assertAlmostEqual(refuse / (pages + refuse), g.PAGE_REFUSE_SHARE, delta=0.01)

    def test_the_generator_default_leaves_pages_out_so_the_committed_files_stay_as_they_are(self):
        self.assertEqual(g.DEFAULT_PAGES_SHARE, 0.0)
        train, val, _ = g.build(rows=1500, val_rows=100)
        g.USER_NAMES = "none"
        self.assertFalse([r for r in train + val if r[2].startswith("pages")])

    def test_share_zero_gives_the_bytes_of_the_generator_before_pages(self):
        # Hashes made with chat/gen_chat.py of commit 08a7d5f: --seed 2 --rows 6000 --val-rows 300.
        train, val, _ = small(0, seed=2)
        self.assertEqual(sha(train, "chat"), "c36535148e534e7f7071bddaf2b681cc617b43e87304996d7209a59c673ab131")
        self.assertEqual(sha(val, "chat_val"), "c43dc36617128f4f28792bd97814f89c42da487053a5996d240bb285ba94a2b1")
        self.assertFalse([r for r in train + val if r[2].startswith("pages")])

    def test_the_other_rows_are_the_rows_of_the_same_seed_at_share_zero_in_the_same_order(self):
        # H4: an added kind has its own random stream and takes the place of base rows; it moves no other row.
        for seed in (1, 2):
            base = small(0, seed=seed, rows=4000, val_rows=200)
            for share in (0.05, 0.10):
                more = small(share, seed=seed, rows=4000, val_rows=200, pages_refuse_part=0.30)
                for k in (0, 1):
                    b, m = base[k], more[k]
                    self.assertEqual(len(b), len(m)) if k == 0 else None
                    added = [i for i, r in enumerate(m) if r[2] in g.ADDED_KINDS]
                    self.assertGreater(len(added), 0)
                    if k == 0:
                        # the file without its added rows equals the share 0 file without the replaced positions
                        keep = [i for i in range(len(m)) if i not in set(added)]
                        self.assertEqual([m[i] for i in keep], [b[i] for i in keep])
                    else:
                        # the held-out file is cut after a filter on the training prompts: the rows still agree in order
                        rest = [r for r in m if r[2] not in g.ADDED_KINDS]
                        it = iter(b)
                        self.assertTrue(all(any(r == x for x in it) for r in rest))

    def test_two_shares_of_one_seed_differ_only_at_added_positions(self):
        a = small(0.05, seed=3, rows=4000, val_rows=200, pages_refuse_part=0.30)[0]
        b = small(0.10, seed=3, rows=4000, val_rows=200, pages_refuse_part=0.30)[0]
        self.assertEqual(len(a), len(b))
        differ = [i for i in range(len(a)) if a[i] != b[i]]
        self.assertGreater(len(differ), 0)
        for i in differ:
            self.assertTrue(a[i][2] in g.ADDED_KINDS or b[i][2] in g.ADDED_KINDS, (i, a[i], b[i]))
        for i in range(len(a)):
            if a[i][2] not in g.ADDED_KINDS and b[i][2] not in g.ADDED_KINDS:
                self.assertEqual(a[i], b[i])

    def test_the_added_rows_do_not_depend_on_the_other_kinds_of_the_run(self):
        # Each added kind draws from its own stream: a card (which leaves 5 percent fewer base rows, so a slightly smaller
        # quota) gives the first rows of the same stream, so its page rows are among those of the run without a card.
        a = small(0.05, seed=1, rows=3000, val_rows=100, pages_refuse_part=0.30)[0]
        card = cm.load(str(CHAT / "cards" / "example-english.json"))
        b = g.build(seed=1, rows=3000, val_rows=100, pages_share=0.05, pages_refuse_part=0.30, card=card)[0]
        g.USER_NAMES = "none"
        pick = lambda rows: {r for r in rows if r[2] in g.ADDED_KINDS}
        self.assertTrue(pick(b) <= pick(a))
        self.assertGreater(len(pick(b)), 100)

    def test_training_rows_use_only_training_wordings_and_validation_rows_only_held_out_ones(self):
        def shape(wordings):
            out = []
            for w in wordings:
                pre, post = w.split("{t}")
                out.append((re.sub(r"[^a-z0-9 ]", "", pre.lower()).strip(), re.sub(r"[^a-z0-9 ]", "", post.lower()).strip()))
            return out

        train, val, _ = small(0.10, rows=8000, val_rows=400)
        # A row (lower-cased, no punctuation) contains the fixed words of exactly the wordings of its own file.
        def fits(user, wordings):
            low = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", user.lower()))
            return any(pre in low and post in low for pre, post in shape(wordings))

        wrong_t = [u for u, _, k, v in train if k.startswith("pages") and v in ("plain", "punct", "cap", "cap_nopunct")
                   and not fits(u, g.page_wordings(False))]
        wrong_v = [u for u, _, k, v in val if k.startswith("pages") and v in ("plain", "punct", "cap", "cap_nopunct")
                   and not fits(u, g.page_wordings(True))]
        self.assertEqual(wrong_t, [])
        self.assertEqual(wrong_v, [])
        val_only = [u for u, _, k, _ in train if k.startswith("pages") and re.search(r"\bwrite a pdf about\b|\bmake a page about\b|\bcreate this pdf\b", u.lower())]
        self.assertEqual(val_only, [])

    def test_no_check_prompt_is_in_either_file(self):
        train, val, _ = small(0.10, rows=20000, val_rows=800)
        for rows in (train, val):
            bad = [u for u, _, _, _ in rows if g.norm(u) in g.PAGE_CHECK_NORMS]
            self.assertEqual(bad, [])
        # The stage wording "so make a pdf about yourself" is one that a prefix of the generator could have made.
        self.assertIn(g.norm("so make a pdf about yourself"), g.PAGE_CHECK_NORMS)

    def test_check_prompts_are_never_asked_with_a_held_out_wording_in_a_row(self):
        train, val, _ = small(0.10, rows=8000, val_rows=400)
        for w in g.PAGE_CHECK_WORDINGS:
            pre = g.norm(w.split("{t}")[0])
            for u, _, k, _ in train + val:
                if k.startswith("pages"):
                    self.assertNotIn(pre + " ", g.norm(u) + " ", u)

    def test_refusal_rows_ask_for_one_of_the_other_subjects_and_never_a_check_subject(self):
        train, val, _ = small(0.10, rows=8000, val_rows=400)
        refuse = [u for u, _, k, _ in train + val if k == "pages_refuse"]
        self.assertGreater(len(refuse), 100)
        for u in refuse:
            low = g.norm(u)
            self.assertTrue(any(s in low for s in g.PAGE_OTHER), u)
            self.assertFalse(any(re.search(r"\b%s\b" % re.escape(s), low) for s in g.PAGE_CHECK_SUBJECTS), u)

    def test_a_page_row_keeps_the_topic_name_whole_so_the_topic_can_be_told(self):
        train, _, _ = small(0.10, rows=8000, val_rows=200)
        by_title = {t["title"]: t for t in g.PAGE_TOPICS}
        for user, reply, kind, _ in train:
            if kind == "pages":
                t = by_title[PAGE.match(reply).group(1)]
                low = g.norm(user)
                # "you" may be typed as "u": the generator's short form for it.
                self.assertTrue(any(g.norm(n) in low for n in t["names"]) or (t["key"] == "this_model" and re.search(r"\bu\b", low)),
                                (user, t["key"]))

    def test_no_unseen_exam_word_is_in_a_page_text(self):
        words = {w.lower() for w in g.HELD_OUT_WORDS}
        for t in g.PAGE_TOPICS:
            for w in set(re.findall(r"[a-z]+", g.page_reply(t).lower() + " " + " ".join(t["names"]))):
                self.assertNotIn(w, words, t["key"])

    def test_pages_stay_whole_when_a_card_restyles_the_rows(self):
        card = cm.load(str(CHAT / "cards" / "example-english.json"))
        train, val, _ = g.build(seed=1, rows=4000, val_rows=200, card=card, pages_share=0.10)
        g.USER_NAMES = "none"
        pages = {g.page_reply(t) for t in g.PAGE_TOPICS}
        got = [r for _, r, k, _ in train if k == "pages"]
        self.assertGreater(len(got), 250)
        self.assertTrue(set(got) <= pages)
        self.assertTrue(all(r == g.PAGE_REFUSAL for _, r, k, _ in train if k == "pages_refuse"))

    def test_the_command_line_takes_the_share(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            import subprocess
            import sys
            for out, share in ((a, "0"), (b, "0.1")):
                r = subprocess.run([sys.executable, "-I", str(CHAT / "gen_chat.py"), "--out", out, "--rows", "1500", "--val-rows", "100",
                                    "--pages-share", share], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-300:])
            self.assertNotIn("[pdf:", (Path(a) / "chat.jsonl").read_text(encoding="utf-8"))
            self.assertIn("[pdf:", (Path(b) / "chat.jsonl").read_text(encoding="utf-8"))
            self.assertIn("pages", (Path(b) / "chat_labels.tsv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
