"""Step 2 of the chat kit: the card that a guest's assistant writes, cleaned by chat/card.py (`prepare`), and the scripts
./2-style-train.sh and ./2-style-talk.sh with their options and refusals. The scripts run in a copy of the kit with the stub
`ferrotensor`: no GPU, no network beyond 127.0.0.1.
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder), or only this file with -p test_style_steps.py.
"""

import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_wall  # noqa: E402
from test_chat_steps import SMALL, StepCase, calls_of, run_on_terminal  # noqa: E402

spec = importlib.util.spec_from_file_location("card_for_style_steps", KIT / "chat" / "card.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

CARDS = KIT / "chat" / "cards"
LOW = json.loads((CARDS / "example-english-low.json").read_text(encoding="utf-8"))
HIN = json.loads((CARDS / "example-hinglish.json").read_text(encoding="utf-8"))
NO_FAULT_WORDS = ("Traceback", "FAIL: FAIL")


def base_card():
    """A card that is valid as it is: 10 facts, 40 sample rows, rates inside the caps."""
    card = copy.deepcopy(LOW)
    card["samples"] = card["samples"][:40]
    return card


def pretty(card):
    return json.dumps(card, indent=1, ensure_ascii=False)


def curly(card):
    """The JSON text of the card with curly quotes where the quotes of the JSON go, as a word processor makes them."""
    out, inside = [], False
    for ch in json.dumps(card, ensure_ascii=False):
        if ch == '"':
            out.append("”" if inside else "“")
            inside = not inside
        else:
            out.append(ch)
    return "".join(out)


def with_trailing_commas(text):
    """The JSON text with a comma after the last sample row and after the last field, as some assistants write it."""
    return re.sub(r"\}\s*\]\s*\}\s*$", "},\n ],\n}", text)


def many_samples(n):
    return [{"prompt": "message number %d" % i, "response": "reply number %d" % i} for i in range(n)]


def messy_answers():
    """(label, text of the answer, what must be true of the clean card) for answers that must give a valid card."""
    card = base_card()
    plain = pretty(card)
    apostrophe = copy.deepcopy(card)
    apostrophe["samples"][0] = {"prompt": "dont go", "response": "i don’t want to"}
    minimal = {"name": "Mo", "samples": card["samples"]}
    hobby = copy.deepcopy(card)
    hobby["facts"] += [{"kind": "hobby", "value": "chess"}, {"kind": "city", "value": "Paris"}]
    loud = copy.deepcopy(card)
    loud["rates"] = {"filler_start": 0.4, "filler_end": 0.3, "emoji": 0.2, "double_question": 0.3}
    only_emoji = copy.deepcopy(card)
    only_emoji["words"]["hello"] = ["\U0001F44B"]
    only_emoji["words"]["thanks"] = ["\U0001F64F"]
    only_emoji["fillers"]["start"] = ["\U0001F602"]
    padded = copy.deepcopy(card)
    padded["name"] = "  Jules Smith  "
    return [
        ("a plain file", plain, lambda c: c["name"] == card["name"] and len(c["samples"]) == 40),
        ("a code fence", "```json\n%s\n```" % plain, lambda c: c["name"] == card["name"]),
        ("a code fence with no language and text on both sides",
         "Here is your card. Save it as me.json.\n\n```\n%s\n```\n\nTell me if you want a change." % plain,
         lambda c: len(c["facts"]) == len(card["facts"])),
        ("a sentence around the card", "Sure! %s Hope that helps {smile}" % plain, lambda c: c["name"] == card["name"]),
        ("a brace in the sentence before the card", "Your {card} is below.\n%s" % plain, lambda c: c["name"] == card["name"]),
        ("curly quotes", curly(apostrophe), lambda c: c["samples"][0]["response"] == "i don't want to"),
        ("curly quotes in a code fence with text", "Here you go:\n```json\n%s\n```\nEnjoy" % curly(card),
         lambda c: c["name"] == card["name"]),
        ("a missing optional field", json.dumps(minimal), lambda c: c["case"] == "normal" and c["end"] == "keep" and c["facts"] == []
         and c["rates"]["emoji"] == 0.0),
        ("an unknown kind of fact and a repeated one", pretty(hobby), lambda c: [f["kind"] for f in c["facts"]] ==
         [f["kind"] for f in card["facts"]]),
        ("300 sample rows", json.dumps(dict(card, samples=many_samples(300))), lambda c: len(c["samples"]) == cm.MAX_SAMPLES),
        ("rates above the caps", pretty(loud), lambda c: (c["rates"]["filler_start"], c["rates"]["filler_end"], c["rates"]["emoji"],
                                                           c["rates"]["double_question"]) == (0.1, 0.1, 0.05, 0.3)),
        ("a word that is only emoji", pretty(only_emoji), lambda c: c["words"]["hello"] == ["\U0001F44B"]),
        ("a name with two words and spaces round it", pretty(padded), lambda c: c["name"] == "Jules"),
        ("an accent in the name", pretty(dict(card, name="Zoë")), lambda c: c["name"] == "Zoe"),
        ("a blank line and indentation before the card", "\n\n   \t" + plain + "\n\n", lambda c: c["name"] == card["name"]),
        ("a sentence before the card", "Here is the card I wrote for you:\n\n" + plain, lambda c: c["name"] == card["name"]),
        ("a sentence after the card", plain + "\n\nSave this as me.json and run step 2.", lambda c: c["name"] == card["name"]),
        ("a comma after the last sample row", with_trailing_commas(plain), lambda c: len(c["samples"]) == 40),
        ("a comma after the last field of the card", plain[:-2] + ",\n}", lambda c: c["name"] == card["name"]),
        ("a trailing comma in a code fence with a sentence on each side",
         "Here you go:\n```json\n%s\n```\nTell me what to change." % with_trailing_commas(plain), lambda c: c["name"] == card["name"]),
        ("curly quotes and a trailing comma", with_trailing_commas(curly(card)), lambda c: c["name"] == card["name"]),
    ]


def faulty_answers():
    """(label, text, words that the one line must hold) for answers that must be refused with one plain line."""
    card = base_card()
    return [
        ("broken JSON, a comma too many", pretty(card).replace('"case": "lower"', '"case": "lower",,'), ("not valid JSON", "line")),
        ("broken JSON, a missing quote", pretty(card).replace('"name": "Jules"', '"name": Jules"'), ("not valid JSON",)),
        ("an empty file", "", ("empty",)),
        ("only blanks", " \n\t\n", ("empty",)),
        ("no card at all", "Sorry, I cannot do that.", ("no card found",)),
        ("a card that is cut off", pretty(card)[:300], ("cut off",)),
        ("a name in Devanagari", pretty(dict(card, name="रुद्र")), ("name", "a to z")),
        ("a name with digits", pretty(dict(card, name="jules07")), ("name", "a to z")),
        ("no name", pretty({k: v for k, v in card.items() if k != "name"}), ("no name", "Rudra")),
        ("a name that is a number", pretty(dict(card, name=7)), ("name", "text")),
        ("too few sample rows", pretty(dict(card, samples=card["samples"][:5])), ("at least 30", "found 5")),
        ("sample rows that are not rows", pretty(dict(card, samples=["hello", "bye"] * 20)), ("at least 30", "found 0")),
        ("a rate that is not a number", pretty(dict(card, rates={"emoji": "high"})), ("rates.emoji",)),
        ("a field that does not exist", pretty(dict(card, phone="12345")), ("unknown field", "phone")),
        ("a case that is not allowed", pretty(dict(card, case="shout")), ("case",)),
        ("a fact value that is too long", pretty(dict(card, facts=[{"kind": "city", "value": "a place with a name that has far too many words in it"}])),
         ("value", "8 words")),
    ]


def run_prepare(text, tmp, name="answer.txt", raw=None):
    """Runs `card.py prepare` on the text (or on the bytes `raw`) the way the script does. Returns (CompletedProcess, clean path)."""
    source = Path(tmp) / name
    if raw is None:
        source.write_text(text, encoding="utf-8")
    else:
        source.write_bytes(raw)
    out = Path(tmp) / "clean.json"
    run = subprocess.run([sys.executable, "-I", str(KIT / "chat" / "card.py"), "prepare", str(source), str(out)], capture_output=True,
                         text=True, timeout=60)
    return run, out


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(kitcopy.tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class MessyAnswers(TempCase):
    def test_every_messy_answer_gives_a_valid_clean_card(self):
        for label, text, check in messy_answers():
            with self.subTest(label):
                run, out = run_prepare(text, self.tmp)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stderr, "")
                clean = json.loads(out.read_text(encoding="utf-8"))
                errors, _, _ = cm.validate(clean)
                self.assertEqual(errors, [], "the clean card must pass the card check as it is")
                self.assertTrue(check(clean), clean)
                self.assertTrue(run.stdout.startswith("CARD ok: name %s," % clean["name"]), run.stdout)

    def test_the_clean_card_is_stable_when_it_is_prepared_again(self):
        for label, text, _ in messy_answers():
            with self.subTest(label):
                run, out = run_prepare(text, self.tmp)
                first = out.read_text(encoding="utf-8")
                run, out = run_prepare(first, self.tmp)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(out.read_text(encoding="utf-8"), first)
                notes = [n for n in run.stdout.splitlines() if n.startswith("NOTE") and "has no facts" not in n]
                self.assertEqual(notes, [], "a clean card needs no change")

    def test_every_faulty_answer_gives_exactly_one_plain_line_and_no_card(self):
        for label, text, words in faulty_answers():
            with self.subTest(label):
                run, out = run_prepare(text, self.tmp)
                self.assertEqual(run.returncode, 1, run.stdout)
                self.assertEqual(run.stdout, "")
                lines = run.stderr.splitlines()
                self.assertEqual(len(lines), 1, run.stderr)
                for word in (*words, "answer.txt"):
                    self.assertIn(word, lines[0])
                self.assertFalse(out.exists(), "no card may be written for a faulty answer")
                self.assertFalse((self.tmp / "clean.json.part").exists())
                for bad in NO_FAULT_WORDS:
                    self.assertNotIn(bad, run.stderr)

    def test_a_missing_file_is_one_line(self):
        run = subprocess.run([sys.executable, "-I", str(KIT / "chat" / "card.py"), "prepare", str(self.tmp / "none.json"),
                              str(self.tmp / "o.json")], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 1)
        self.assertEqual(len(run.stderr.splitlines()), 1, run.stderr)
        self.assertIn("cannot read", run.stderr)

    def test_a_name_with_a_line_break_still_gives_one_line(self):
        run, _ = run_prepare(pretty(dict(base_card(), name="J7\nxy")), self.tmp)
        self.assertEqual(run.returncode, 1)
        self.assertEqual(len(run.stderr.splitlines()), 1, run.stderr)

    def test_the_first_object_is_taken_and_a_broken_one_is_not_searched_inside(self):
        card = base_card()
        two = pretty(card) + "\n" + pretty(dict(card, name="Other"))
        self.assertEqual(cm.first_json_object(two)["name"], card["name"])
        broken = '{"name": "Jules", "facts": [{"kind": "city", "value": "Leeds"}] oops}'
        with self.assertRaises(cm.CardFault) as caught:
            cm.first_json_object(broken)
        self.assertIn("not valid JSON", str(caught.exception))

    def test_a_trailing_comma_is_mended_and_a_comma_inside_a_text_stays(self):
        card = base_card()
        card["samples"][0] = {"prompt": "what, if i say ,}", "response": "then ,] stays, as text"}
        run, out = run_prepare("Card:\n" + with_trailing_commas(pretty(card)), self.tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["samples"][0], card["samples"][0])

    def test_a_comma_that_is_not_trailing_is_still_a_fault(self):
        run, _ = run_prepare(pretty(base_card()).replace('"case": "lower",', '"case": "lower",,', 1), self.tmp)
        self.assertEqual(run.returncode, 1)
        self.assertEqual(len(run.stderr.splitlines()), 1, run.stderr)
        self.assertIn("not valid JSON", run.stderr)

    def test_a_brace_inside_a_text_value_does_not_end_the_card(self):
        card = base_card()
        card["samples"][0] = {"prompt": "what is a brace", "response": "this } is one"}
        run, out = run_prepare("text " + pretty(card) + " more", self.tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["samples"][0]["response"], "this } is one")

    def test_files_saved_by_windows_powershell_are_read(self):
        text = pretty(base_card())
        for label, raw in (("UTF-8 with a byte order mark", b"\xef\xbb\xbf" + text.encode("utf-8")),
                           ("UTF-16 with a byte order mark", b"\xff\xfe" + text.encode("utf-16-le")),
                           ("UTF-16 big endian", b"\xfe\xff" + text.encode("utf-16-be")),
                           ("lines ended with CR LF", text.replace("\n", "\r\n").encode("utf-8"))):
            with self.subTest(label):
                run, out = run_prepare(None, self.tmp, raw=raw)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["name"], "Jules")

    def test_a_file_that_is_not_text_is_one_line(self):
        run, _ = run_prepare(None, self.tmp, raw=b"\x89PNG\r\n\x1a\n\xff\xfe\xfd")
        self.assertEqual(run.returncode, 1)
        self.assertEqual(len(run.stderr.splitlines()), 1, run.stderr)


class Clamp(TempCase):
    def test_rates_above_the_caps_are_lowered_with_one_line_that_says_so(self):
        run, out = run_prepare(pretty(HIN), self.tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        notes = [line for line in run.stdout.splitlines() if line.startswith("NOTE:")]
        self.assertEqual(len(notes), 1, run.stdout)
        for word in ("lowered", "filler_start 0.2 to 0.1", "filler_end 0.25 to 0.1", "emoji 0.12 to 0.05"):
            self.assertIn(word, notes[0])
        rates = json.loads(out.read_text(encoding="utf-8"))["rates"]
        self.assertEqual((rates["filler_start"], rates["filler_end"], rates["emoji"]), (0.1, 0.1, 0.05))

    def test_rates_at_or_below_the_caps_are_kept_and_say_nothing(self):
        card = base_card()
        card["rates"] = {"filler_start": 0.1, "filler_end": 0.03, "emoji": 0.05, "double_question": 0.4}
        run, out = run_prepare(pretty(card), self.tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotIn("NOTE", run.stdout)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["rates"], card["rates"])

    def test_the_default_rates_are_lowered_too(self):
        card = base_card()
        del card["rates"]
        run, out = run_prepare(pretty(card), self.tmp)
        self.assertIn("lowered", run.stdout)
        rates = json.loads(out.read_text(encoding="utf-8"))["rates"]
        self.assertEqual((rates["filler_start"], rates["filler_end"], rates["emoji"]), (0.1, 0.1, 0.05))

    def test_only_the_rates_that_are_too_high_are_named(self):
        card = base_card()
        card["rates"] = {"filler_start": 0.1, "filler_end": 0.5, "emoji": 0.0}
        run, _ = run_prepare(pretty(card), self.tmp)
        self.assertIn("filler_end 0.5 to 0.1", run.stdout)
        self.assertNotIn("filler_start", run.stdout)
        self.assertNotIn("emoji", run.stdout)

    def test_the_caps_are_the_measured_ones(self):
        self.assertEqual(cm.RATE_CAPS, {"filler_start": 0.1, "filler_end": 0.1, "emoji": 0.05})

    def test_notes_for_the_other_changes(self):
        for label, text, _ in messy_answers():
            run, _ = run_prepare(text, self.tmp)
            if label == "an unknown kind of fact and a repeated one":
                self.assertIn("NOTE: skipped 2 fact(s) the kit cannot use (hobby, city)", run.stdout)
            if label == "300 sample rows":
                self.assertIn("NOTE: only the first 100 sample rows are used.", run.stdout)
            if label == "a missing optional field":
                self.assertIn("NOTE: the card has no facts", run.stdout)
            if label == "an accent in the name":
                self.assertIn('NOTE: the name "Zoë" is used as "Zoe"', run.stdout)


class Hints(unittest.TestCase):
    def test_one_question_per_fact_of_the_card(self):
        card = cm.validate(base_card())[2]
        asked = cm.hints(card, 3)
        self.assertEqual(len(asked), 3)
        self.assertTrue(all(q.endswith("?") for q in asked), asked)
        self.assertEqual(cm.hints({"facts": []}), [])
        self.assertEqual(cm.hints(card, 99), cm.hints(card, 10))

    def test_the_question_file_holds_the_kinds_of_the_cards(self):
        questions = json.loads((CARDS / "natural-questions.json").read_text(encoding="utf-8"))
        self.assertEqual({k for k in questions if not k.startswith("_")}, set(cm.FACT_KINDS))


class StyleCase(StepCase):
    """A kit with the stub binary. step1() runs ./1-chat-train.sh, which gives the folder that step 2 starts from."""

    def step1(self, *args, **extra):
        run = self.train(*args, **extra)
        self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def talk(self, *args, text=None, **extra):
        return subprocess.run([str(self.kit / "2-style-talk.sh"), *args], cwd=self.kit, input=text, capture_output=True, text=True,
                              env=kitcopy.run_env(self.kit, STUB_LOG=str(self.log), **extra), timeout=60)

    def write_card(self, card=None, text=None, name="me.json"):
        path = self.kit / name
        path.write_text(text if text is not None else pretty(card if card is not None else base_card()), encoding="utf-8")
        return path

    def style(self, *args, **extra):
        extra.setdefault("CHAT_DATA_ARGS", SMALL)
        return kitcopy.run_script(self.kit, "2-style-train.sh", *args, STUB_LOG=str(self.log), **extra)

    def pretrains(self):
        return [c for c in calls_of(self.log) if c[:1] == ["pretrain"] and "--data" in c and "--resume" in c]

    def nothing_started(self):
        self.assertEqual(self.pretrains(), [], "pretrain must not start")
        self.assertFalse((self.kit / "out" / "chat-style").exists(), "no data may be made before a refusal")
        self.assertFalse((self.kit / "out" / ".run.lock").exists(), "the run lock must be freed")

    def digest(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StyleRuns(StyleCase):
    def test_it_keeps_step_1_makes_styled_data_and_resumes_with_the_measured_flags(self):
        self.step1()
        before = self.digest(self.kit / "out" / "chat" / "model.safetensors")
        self.write_card(text=pretty(HIN))
        run = self.style(CHAT_DATA_ARGS=SMALL + " --pages-share 0.05 --pages-refuse-part 0.30")  # the default has no page rows
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertEqual((self.kit / "out" / "chat" / "page-rows.txt").read_text().strip(), "yes")
        args = self.pretrains()[-1]
        self.assertEqual(args[args.index("--data") + 1], str(self.kit / "out" / "chat-style" / "chat.jsonl"))
        self.assertEqual(args[args.index("--out") + 1], str(self.kit / "out" / "chat"))
        flags = {"--tokenizer": "bpe", "--vocab-size": "2048", "--context": "128", "--seq-len": "128", "--batch-size": "32",
                 "--warmup-steps": "50", "--grad-clip": "1", "--seed": "1", "--layers": "4", "--hidden": "256", "--heads": "4",
                 "--lr": "1e-3", "--max-steps": "1720", "--loss-on": "response"}
        for flag, value in flags.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        self.assertIn("--resume", args)
        self.assertIn("--json", args)
        # the step 1 model is kept as it was
        self.assertEqual(self.digest(self.kit / "out" / "chat.step1" / "model.safetensors"), before)
        self.assertTrue((self.kit / "out" / "chat.step1" / "trained_weights.safetensors").exists())
        self.assertFalse((self.kit / "out" / "chat.step1" / "style-card.json").exists())
        # the styled data is by the card, and the card of the model is the clean one
        rows = (self.kit / "out" / "chat-style" / "chat.jsonl").read_text(encoding="utf-8")
        self.assertIn("rudra", rows.lower())
        self.assertIn("indore", rows.lower())
        self.assertGreater(len(rows.splitlines()), 1000)
        self.assertTrue((self.kit / "out" / "chat-style" / "card_facts_test.jsonl").exists())
        # the page rows stay in the styled data, whole and not restyled by the card
        self.assertIn("[pdf: Hack Hour] 1. We start with a model that knows nothing. 2. ", rows)
        self.assertIn("I can write a page only on what I learned. Try the hack hour, Ferrotensor, Rust, training, tokens or me.", rows)
        clean = json.loads((self.kit / "out" / "chat" / "style-card.json").read_text(encoding="utf-8"))
        self.assertEqual(clean["rates"]["filler_start"], 0.1)
        self.assertEqual(clean, json.loads((self.kit / "out" / "card.json").read_text(encoding="utf-8")))
        self.assertTrue((self.kit / "out" / "chat" / "style-done.txt").exists())
        self.assertFalse((self.kit / "out" / "chat.new").exists())
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_what_it_prints_the_clamp_the_loss_the_questions_and_the_command_to_talk(self):
        self.step1()
        self.write_card(text=pretty(HIN))
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        lines = run.stdout.splitlines()
        self.assertTrue(lines[0].startswith("CARD ok: name Rudra, 10 facts,"), lines[0])
        self.assertTrue(lines[1].startswith("NOTE: lowered the rates"), lines[1])
        self.assertIn("filler_start 0.2 to 0.1, filler_end 0.25 to 0.1, emoji 0.12 to 0.05", lines[1])
        self.assertIn("STYLE-TRAIN loss 5.1162 -> 0.219 (743 more steps after the 977 of step 1, training 30.3 s)", run.stdout)
        self.assertIn("Training: 743 more steps", run.stdout)
        self.assertIn("about 210 s on an M2 MacBook Air. The loss should stay low and steady.", run.stdout)
        self.assertNotIn("recent laptop", run.stdout)
        self.assertIn("Ask it things like: where do you live?  |  what do you do for a living?  |  what do you study?", run.stdout)
        self.assertRegex(lines[-1], r"^Elapsed: \d+ s\. Next: \./2-style-talk\.sh$")
        self.assertIn("step |   loss", run.stderr, "the loss table of pretrain must reach the screen while it trains")

    def test_a_card_in_a_messy_answer_works_through_the_script(self):
        self.step1()
        for label, text, _ in messy_answers():
            with self.subTest(label):
                self.write_card(text=text)
                run = self.style()
                self.assertEqual(run.returncode, 0, run.stderr[-600:])
                self.assertEqual(len(self.pretrains()) > 0, True)
                clean = json.loads((self.kit / "out" / "chat" / "style-card.json").read_text(encoding="utf-8"))
                self.assertEqual(cm.validate(clean)[0], [])

    def test_a_word_that_is_only_emoji_reaches_the_data(self):
        self.step1()
        card = base_card()
        card["words"]["hello"] = ["\U0001F44B"]
        self.write_card(card)
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertIn("\U0001F44B", (self.kit / "out" / "chat-style" / "chat.jsonl").read_text(encoding="utf-8"))

    def test_the_card_can_be_given_as_the_first_argument(self):
        self.step1()
        path = self.write_card(card=dict(base_card(), name="Zed"), name="other.json")
        run = self.style(str(path))
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertTrue(run.stdout.startswith("CARD ok: name Zed,"))
        run = self.style("other.json", "--out", "out/chat")
        self.assertEqual(run.returncode, 0, run.stderr[-600:])

    def test_a_second_run_with_another_card_starts_again_from_step_1(self):
        self.step1()
        kept = self.digest(self.kit / "out" / "chat" / "model.safetensors")
        self.write_card(text=pretty(HIN))
        self.assertEqual(self.style().returncode, 0)
        (self.kit / "out" / "chat" / "left-by-run-one.txt").write_text("x")  # a file that only a model built on run 1 would hold
        (self.kit / "out" / "chat.step1" / "kept-from-step-1.txt").write_text("x")
        self.write_card(card=dict(base_card(), name="Zed"))
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        folder = self.kit / "out" / "chat"
        self.assertFalse((folder / "left-by-run-one.txt").exists(), "the second run must not build on the first")
        self.assertTrue((folder / "kept-from-step-1.txt").exists(), "it must start from the kept copy")
        self.assertEqual(json.loads((folder / "style-card.json").read_text(encoding="utf-8"))["name"], "Zed")
        self.assertEqual(self.digest(self.kit / "out" / "chat.step1" / "model.safetensors"), kept)
        steps = [c[c.index("--max-steps") + 1] for c in self.pretrains() if "--resume" in c]
        self.assertEqual(steps, ["1720", "1720"], "the same number of steps again, never 977 + 743 + 743")
        rows = (self.kit / "out" / "chat-style" / "chat.jsonl").read_text(encoding="utf-8")
        self.assertIn("zed", rows.lower())
        self.assertNotIn("rudra", rows.lower())

    def test_the_steps_that_step_1_did_are_not_counted_twice(self):
        self.step1(STEPS="500")
        self.write_card()
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        args = self.pretrains()[-1]
        self.assertEqual(args[args.index("--max-steps") + 1], "1243")
        self.assertIn("743 more steps after the 500 of step 1", run.stdout)

    def test_the_step_count_can_be_changed_for_a_test(self):
        self.step1()
        self.write_card()
        run = self.style(STYLE_STEPS="40")
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertEqual(self.pretrains()[-1][self.pretrains()[-1].index("--max-steps") + 1], "1017")

    def test_another_model_folder_with_out(self):
        self.step1("--out", "out/mine")
        self.write_card()
        run = self.style("--out", "out/mine")
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertTrue((self.kit / "out" / "mine.step1" / "model.safetensors").exists())
        self.assertTrue((self.kit / "out" / "mine" / "style-done.txt").exists())
        args = self.pretrains()[-1]
        self.assertEqual(args[args.index("--out") + 1], str(self.kit / "out" / "mine"))

    def test_a_stop_during_training_can_be_run_again(self):
        self.step1()
        self.write_card()
        run = self.style(STUB_FAIL="pretrain")
        self.refused(run, "pretrain failed", "starts again from the kept step 1 model")
        self.assertFalse((self.kit / "out" / ".run.lock").exists())
        self.assertFalse((self.kit / "out" / "chat" / "style-done.txt").exists())
        talk = self.talk(text="hi\n")
        self.refused(talk, "step 2 did not finish", "./2-style-train.sh")
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertTrue((self.kit / "out" / "chat" / "style-done.txt").exists())

    def test_a_kit_folder_that_was_moved_after_step_1_gives_one_plain_line(self):
        self.step1()
        self.write_card()
        error = '{"error": "checkpoint model_path `/old/place/out/chat/init` != requested `/new/place/out/chat/init`"}'
        run = self.style(STUB_FAIL="pretrain", STUB_FAIL_STDOUT=error)
        self.refused(run, "made in another folder", "./1-chat-train.sh", "Do not move or rename")
        self.assertNotIn("/old/place", run.stderr)

    def test_a_run_after_step_1_was_run_again_takes_the_new_step_1_model(self):
        self.step1()
        self.write_card()
        self.assertEqual(self.style().returncode, 0)
        shutil.rmtree(self.kit / "out" / "chat")
        self.step1()  # a new step 1 model: no style-card.json in it
        (self.kit / "out" / "chat" / "new-step-1.txt").write_text("x")
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertTrue((self.kit / "out" / "chat.step1" / "new-step-1.txt").exists())
        self.assertTrue((self.kit / "out" / "chat" / "new-step-1.txt").exists())

    def test_it_makes_no_network_call(self):
        for script in ("2-style-train.sh", "2-style-talk.sh"):
            text = (KIT / script).read_text(encoding="utf-8")
            for word in ("curl", "wget", "http", "wall_", "nc ", "ssh", "scp"):
                self.assertNotIn(word, text, "%s must not use %s" % (script, word))
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.step1()
        (self.kit / "out" / "wall.env").write_text("WALL_URL=%s\nWALL_TOKEN=stubtoken0123456789\nWALL_NAME=tester\n" % url)
        self.write_card()
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])
        self.assertEqual(posts, [], "a joined Wall must receive nothing from step 2")

    def test_the_files_of_the_scripts_hold_no_forbidden_words(self):
        for name in ("2-style-train.sh", "2-style-talk.sh", "chat/CARD-PROMPT.md"):
            text = (KIT / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"(?i)cu" r"da", name)
            self.assertNotRegex(text, "[–—]", "%s has a dash" % name)
            self.assertNotRegex(text, r"(?i)claude|chatgpt|openai|gemini|copilot|anthropic|gpt-", name)


class StyleRefuses(StyleCase):
    def test_no_card_names_the_file_and_the_prompt(self):
        self.step1()
        run = self.style()
        self.refused(run, "no card in", "me.json", "CARD-PROMPT.md")
        self.nothing_started()

    def test_a_card_given_that_is_missing(self):
        self.step1()
        run = self.style("nothere.json")
        self.refused(run, "no card in nothere.json")
        self.nothing_started()

    def test_step_1_not_run(self):
        self.write_card()
        run = self.style()
        self.refused(run, "step 1 has not run", "./1-chat-train.sh")
        self.nothing_started()
        self.assertFalse((self.kit / "out" / "chat.step1").exists())

    def test_the_card_is_checked_before_step_1(self):
        self.write_card(text="not a card")
        run = self.style()
        self.refused(run, "no card found")
        self.nothing_started()

    def test_every_faulty_card_is_one_line_and_nothing_is_touched(self):
        self.step1()
        before = self.digest(self.kit / "out" / "chat" / "model.safetensors")
        for label, text, words in faulty_answers():
            with self.subTest(label):
                self.write_card(text=text)
                run = self.style()
                self.refused(run, "me.json", *words)
                self.nothing_started()
                self.assertFalse((self.kit / "out" / "chat.step1").exists(), "step 1 is kept only for a card that is good")
                self.assertFalse((self.kit / "out" / "card.json").exists())
                self.assertEqual(self.digest(self.kit / "out" / "chat" / "model.safetensors"), before)

    def test_a_text_model_is_not_a_chat_model(self):
        self.make_model(rows=False)
        self.write_card()
        run = self.style()
        self.refused(run, "is not a chat model", "./1-chat-train.sh")
        self.nothing_started()

    def test_a_model_that_cannot_be_trained_further(self):
        self.make_model()
        self.write_card()
        self.refused(self.style(), "trained_weights.safetensors", "./1-chat-train.sh")
        (self.kit / "out" / "chat" / "trained_weights.safetensors").write_bytes(bytes(8))
        self.refused(self.style(), "training_state.json", "./1-chat-train.sh")
        self.nothing_started()

    def test_a_restyled_folder_whose_kept_copy_is_gone(self):
        self.step1()
        self.write_card()
        self.assertEqual(self.style().returncode, 0)
        shutil.rmtree(self.kit / "out" / "chat.step1")
        self.refused(self.style(), "kept copy", "./1-chat-train.sh")

    def test_a_missing_program(self):
        self.step1()
        self.write_card()
        (self.kit / "bin" / "ferrotensor").unlink()
        run = self.style(PATH="/usr/bin:/bin")
        self.refused(run, "no ferrotensor binary", "./setup.sh")
        self.nothing_started()
        self.assertFalse((self.kit / "out" / "chat.step1").exists())

    def test_a_program_too_old_for_chat_rows(self):
        self.step1()
        self.write_card()
        run = self.style(STUB_OLD="1", STUB_VERSION="0.7.4")
        self.refused(run, "ferrotensor-cli 0.7.4", "too old", "--loss-on")
        self.nothing_started()

    def test_options(self):
        self.refused(self.style("--steps", "5"), "unknown option --steps")
        self.refused(self.style("--out"), "--out needs a folder")
        self.refused(self.style("a.json", "b.json"), "give one card file")
        self.refused(self.style(STYLE_STEPS="0"), "STYLE_STEPS")
        self.nothing_started()

    def test_help(self):
        run = self.style("--help")
        self.assertEqual(run.returncode, 0)
        self.assertIn("usage: ./2-style-train.sh [CARD] [--out FOLDER]", run.stdout)
        self.nothing_started()

    def test_a_second_script_at_the_same_time_is_refused(self):
        self.step1()
        self.write_card()
        lock = self.kit / "out" / ".run.lock"
        lock.mkdir()
        import os
        (lock / "owner").write_text("%d ./1-chat-train.sh\n" % os.getpid())
        self.refused(self.style(), "./1-chat-train.sh is already running")
        self.assertFalse((self.kit / "out" / "chat.step1").exists())


class StyleTalk(StyleCase):
    def trained(self):
        self.step1()
        self.write_card(text=pretty(HIN))
        run = self.style()
        self.assertEqual(run.returncode, 0, run.stderr[-600:])

    def test_the_full_screen_chat_opens_on_a_terminal(self):
        self.trained()
        code, out = run_on_terminal(self.kit, "2-style-talk.sh", STUB_LOG=str(self.log))
        self.assertEqual(code, 0, out)
        self.assertIn("STUB SCREEN OPEN", out)
        chat = [c for c in calls_of(self.log) if c[:1] == ["chat"]]
        self.assertEqual(len(chat), 1)
        self.assertEqual(chat[0][chat[0].index("--model") + 1], str(self.kit / "out" / "chat"))
        self.assertEqual(chat[0][chat[0].index("--max-new-tokens") + 1], "40")
        self.assertNotIn("--plain", chat[0])

    def test_plain_shows_questions_to_try_from_the_model_s_own_card(self):
        self.trained()
        (self.kit / "me.json").write_text("changed after the training")  # the hints come from the card of the model
        code, out = run_on_terminal(self.kit, "2-style-talk.sh", "--plain", keys=b"hi\n\x04", STUB_LOG=str(self.log))
        self.assertEqual(code, 0, out)
        self.assertIn("Ask it things like: where do you live?  |  what do you do for a living?  |  what do you study?", out)
        self.assertIn("Hello! I am Ferro, you said hi", out)
        self.assertIn("--plain", [c for c in calls_of(self.log) if c[:1] == ["chat"]][0])

    def test_piped_questions_get_one_reply_line_each(self):
        self.trained()
        run = self.talk("--plain", text="hi\nwho are you?\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(len([line for line in run.stdout.splitlines() if line.startswith("{")]), 2)

    def test_a_card_given_only_changes_the_questions(self):
        self.trained()
        other = self.write_card(card=dict(base_card(), facts=[{"kind": "drink", "value": "tea"}]), name="b.json")
        run = self.talk(str(other), "--plain", text="")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Ask it things like: what is your favourite drink?", run.stdout)
        self.assertNotIn("where do you live", run.stdout)

    def test_the_card_file_that_is_given_must_exist(self):
        self.trained()
        self.refused(self.talk("nothere.json", text=""), "no card in nothere.json")

    def test_a_model_of_another_folder_with_out(self):
        self.step1("--out", "out/mine")
        self.write_card()
        self.assertEqual(self.style("--out", "out/mine").returncode, 0)
        run = self.talk("--out", "out/mine", "--plain", text="hi\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        chat = [c for c in calls_of(self.log) if c[:1] == ["chat"]][-1]
        self.assertEqual(chat[chat.index("--model") + 1], str(self.kit / "out" / "mine"))

    def test_no_model_names_both_steps(self):
        self.refused(self.talk(text=""), "no model", "./1-chat-train.sh", "./2-style-train.sh")
        self.assertEqual(calls_of(self.log), [])

    def test_the_model_of_step_1_does_not_talk_like_the_guest_yet(self):
        self.step1()
        run = self.talk(text="hi\n")
        self.refused(run, "model of step 1", "does not talk like you yet", "./2-style-train.sh", "./1-chat-talk.sh")
        self.assertEqual([c for c in calls_of(self.log) if c[:1] == ["chat"]], [])

    def test_a_folder_that_is_not_a_finished_model(self):
        folder = self.make_model()
        (folder / "model.safetensors").unlink()
        self.refused(self.talk(text=""), "not a finished model")

    def test_a_missing_program(self):
        self.trained()
        (self.kit / "bin" / "ferrotensor").unlink()
        self.refused(self.talk(text="", PATH="/usr/bin:/bin"), "no ferrotensor binary", "./setup.sh")

    def test_options_and_help(self):
        self.refused(self.talk("--fast", text=""), "unknown option --fast")
        self.refused(self.talk("--out", text=""), "--out needs a folder")
        self.refused(self.talk("a.json", "b.json", text=""), "give one card file")
        run = self.talk("--help", text="")
        self.assertEqual(run.returncode, 0)
        self.assertIn("usage: ./2-style-talk.sh [CARD] [--before | --out FOLDER] [--plain]", run.stdout)


class GuestPrompt(unittest.TestCase):
    """chat/CARD-PROMPT.md: the one prompt a guest copies into their own assistant, and the five lines for the guest."""

    @classmethod
    def setUpClass(cls):
        cls.text = (KIT / "chat" / "CARD-PROMPT.md").read_text(encoding="utf-8")

    def test_it_names_every_field_the_card_check_knows(self):
        for field in sorted(cm.KEYS):
            self.assertIn('"%s"' % field, self.text, field)
        for kind in cm.FACT_KINDS:
            self.assertIn(kind, self.text)
        for word in ("hello", "yes", "no", "thanks", "bye"):
            self.assertIn(word, self.text)

    def test_it_states_the_caps_and_the_sample_count(self):
        self.assertIn("0.1", self.text)
        self.assertIn("0.05", self.text)
        self.assertRegex(self.text, r"\b40\b")

    def test_it_keeps_private_things_out(self):
        low = self.text.lower()
        for word in ("phone", "address", "employer", "health", "money", "family", "other people", "never make up"):
            self.assertIn(word, low, word)
        self.assertIn("five short questions", low)

    def test_the_answer_is_the_json_card_only(self):
        self.assertRegex(self.text.lower(), r"only the json|json card only|nothing else")

    def test_five_lines_for_the_guest_with_the_save_command_of_each_system(self):
        for word in ("pbpaste > me.json", "xclip", "Get-Clipboard", "./2-style-train.sh", "./2-style-talk.sh"):
            self.assertIn(word, self.text)
        steps = re.findall(r"^[1-5]\. ", self.text, re.M)
        self.assertEqual(len(steps), 5)

    def test_the_phone_path_is_written_down_and_needs_nothing_new(self):
        part = self.text.split("## If your assistant is on your phone")[1].lower()
        self.assertIn("web page", part)
        self.assertIn("same account", part)
        self.assertIn("send it to yourself", part)
        self.assertIn("step 3", part)
        for word in ("install", "pip ", "http", "download", "qr"):
            self.assertNotIn(word, part)
        self.assertEqual(len(re.findall(r"^[1-5]\. ", self.text, re.M)), 5, "the phone part adds no numbered step")

    def test_plain_words(self):
        self.assertNotRegex(self.text, "[–—]")
        self.assertNotRegex(self.text, r"(?i)cu" r"da")

    def test_the_example_cards_of_the_kit_pass_the_check_the_prompt_describes(self):
        for name in ("example-hinglish.json", "example-english.json", "example-hinglish-low.json", "example-english-low.json"):
            raw = json.loads((CARDS / name).read_text(encoding="utf-8"))
            self.assertEqual(cm.validate(raw)[0], [], name)


if __name__ == "__main__":
    unittest.main()
