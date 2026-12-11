"""Tests for chat/page_talk.py and ./3-page-talk.sh (list H): a page request becomes a PDF, with a fake chat child.

The fake child (tests/fake_page_chat.py) answers like `ferrotensor chat --json`; the page it writes is cut short when the child
has already answered more than three messages, as a conversation that crowds out the page would. Standard library only.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402

FAKE = TESTS / "fake_page_chat.py"


def load(name, path):
    sys.path.insert(0, str(KIT / "chat"))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PAGE = load("fake_page_chat_module", FAKE).PAGE
page_limits = load("page_limits_for_talk_tests", KIT / "chat" / "page_limits.py")
pt = load("page_talk_under_test", KIT / "chat" / "page_talk.py")
ASK = "make a pdf for the hack hour, what all should i say"


class SharedLength(unittest.TestCase):
    def test_the_talk_and_the_check_read_one_constant_that_leaves_room_for_a_spoken_message(self):
        self.assertEqual(pt.MAX_NEW_TOKENS, str(page_limits.REPLY_TOKENS))
        self.assertGreaterEqual(page_limits.MESSAGE_TOKENS, 44)
        self.assertEqual(page_limits.MESSAGE_TOKENS + page_limits.REPLY_TOKENS, 128)
        self.assertNotIn("REPLY_TOKENS =", (KIT / "chat" / "pages_check.py").read_text())
        self.assertIn("LIMITS.REPLY_TOKENS", (KIT / "chat" / "pages_check.py").read_text())


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pagetalk"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.log = self.tmp / "fake.log"
        os.environ["FAKE_LOG"] = str(self.log)
        self.addCleanup(os.environ.pop, "FAKE_LOG", None)
        self.pages = self.tmp / "out" / "pages"

    def events(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def starts(self):
        return [e["start"] for e in self.events() if "start" in e]

    def messages(self, pid=None):
        return [e["message"] for e in self.events() if "message" in e and (pid is None or e["pid"] == pid)]

    def talk(self, typed, opened=None, **env):
        """Runs the loop on the fake child over the typed lines. Returns (stdout, number of pages written)."""
        opened = [] if opened is None else opened
        out = io.StringIO()
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with contextlib.redirect_stdout(out):
                n = pt.talk(str(FAKE), "out/chat", str(self.pages), "out/chat", io.StringIO(typed),
                            opener=lambda path: opened.append(path) or True, stderr=subprocess.DEVNULL)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return out.getvalue(), n


class Loop(Base):
    def test_a_page_request_writes_the_pdf_says_where_and_opens_it(self):
        opened = []
        out, n = self.talk(ASK + "\n/exit\n", opened)
        path = self.pages / "hack-hour.pdf"
        self.assertEqual(n, 1)
        self.assertTrue(path.read_bytes().startswith(b"%PDF-1.4"))
        self.assertIn("== Page written to %s" % path, out)
        self.assertEqual(opened, [str(path)])
        self.assertIn(b"(Text: the chat model in out/chat. Page: chat/make_pdf.py.) Tj", path.read_bytes())
        self.assertIn(b"(We start with a model that knows nothing.) Tj", path.read_bytes())

    def test_the_child_is_started_with_the_flags_of_the_brief(self):
        self.talk("hi\n/exit\n")
        self.assertEqual(self.starts(), [["chat", "--model", "out/chat", "--max-new-tokens", str(page_limits.REPLY_TOKENS), "--temperature", "0", "--json"]])

    def test_the_prompt_is_you_and_an_ordinary_reply_makes_no_file(self):
        out, n = self.talk("hello there\n/exit\n")
        self.assertTrue(out.startswith("you> "))
        self.assertEqual(n, 0)
        self.assertFalse(self.pages.exists())

    def test_a_page_request_after_six_ordinary_turns_still_gets_the_whole_page(self):
        """The old child has answered six messages, so it would cut the page: the request goes to a new child."""
        typed = "".join("ordinary message %d\n" % i for i in range(6)) + ASK + "\n/exit\n"
        out, n = self.talk(typed)
        self.assertEqual(n, 1, out)
        self.assertIn(b"(5.) Tj", (self.pages / "hack-hour.pdf").read_bytes())
        self.assertEqual(len(self.starts()), 2, "one child for the talk, one for the page")
        pids = [e["pid"] for e in self.events() if "start" in e]
        self.assertEqual(self.messages(pids[1]), [ASK])
        self.assertEqual(len(self.messages(pids[0])), 6)

    def test_the_same_fake_cuts_the_page_when_the_old_child_is_asked(self):
        """Proof that the test above would fail without the new child: the fake really cuts the page of a crowded child."""
        child = pt.Chat(str(FAKE), "out/chat", subprocess.DEVNULL)
        try:
            for i in range(6):
                self.assertIsNone(child.ask("ordinary %d" % i)[1])
            reply, why = child.ask(ASK)
        finally:
            child.close()
        self.assertIsNone(why)
        self.assertIsNone(pt.make_pdf.parse_reply(reply))
        self.assertTrue(reply.startswith("[pdf: Hack Hour]"))

    def test_a_cut_page_makes_no_pdf_and_says_so(self):
        out, n = self.talk(ASK + "\n/exit\n", FAKE_LIMIT="-1")   # the fake cuts every page
        self.assertEqual(n, 0)
        self.assertFalse(self.pages.exists())
        self.assertIn("That page is not whole", out)

    def test_reset_clears_the_talk_without_waiting_for_a_reply_the_real_chat_never_sends(self):
        out, n = self.talk("hello\n/reset\nagain\n/exit\n")
        self.assertIn("The conversation is cleared.", out)
        self.assertEqual(self.messages(), ["hello", "again"])
        self.assertEqual(len(self.starts()), 2)

    def test_a_refusal_makes_no_pdf(self):
        out, n = self.talk("refuse me pdf about bananas\n/exit\n")
        self.assertEqual(n, 0)
        self.assertFalse(self.pages.exists())
        self.assertNotIn("not whole", out)

    def test_every_page_request_gets_its_own_child(self):
        self.talk(ASK + "\n" + ASK + "\n/exit\n")
        self.assertEqual(len(self.starts()), 2)

    def test_no_open_skips_opening_and_the_page_is_still_written(self):
        """The real opener runs here, so NO_OPEN=1 is what keeps a viewer from opening during the tests."""
        os.environ["NO_OPEN"] = "1"
        self.addCleanup(os.environ.pop, "NO_OPEN", None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            path = pt.save_page(PAGE, str(self.pages), "out/chat")
        self.assertEqual(path, str(self.pages / "hack-hour.pdf"))
        self.assertTrue(Path(path).exists())
        self.assertIn("Page written to", out.getvalue())
        self.assertNotIn("did not open", out.getvalue())

    def test_a_child_that_stops_is_started_again_and_the_talk_goes_on(self):
        out, n = self.talk("die\nhello\n" + ASK + "\n/exit\n")
        self.assertIn("No reply: the model program stopped without a reply", out)
        self.assertEqual(n, 1)
        self.assertEqual(self.messages().count("hello"), 1)
        self.assertEqual(len(self.starts()), 3)

    def test_a_message_that_is_too_long_gets_one_plain_line_and_the_talk_goes_on(self):
        out, n = self.talk("toolong\n" + ASK + "\n/exit\n")
        self.assertIn("That is too long for this small model. Say it in fewer words.", out)
        self.assertNotIn("No reply", out)
        self.assertNotIn("128 positions", out)
        self.assertEqual(n, 1)

    def test_blank_lines_and_the_end_of_input_end_nicely(self):
        out, n = self.talk("\n\n")
        self.assertEqual(n, 0)
        self.assertEqual(self.starts(), [])

    def test_exit_and_quit_end_the_talk_before_the_next_line(self):
        for word in ("/exit", "/quit"):
            self.log.unlink(missing_ok=True)
            self.talk("hi\n%s\nnever sent\n" % word)
            self.assertNotIn("never sent", self.messages())

    def test_page_requests_are_told_by_pdf_or_page(self):
        for line in ("make a pdf about rust", "Can you make me a PDF", "write a page on tokens", "i want a handout"):
            self.assertTrue(pt.is_page_request(line), line)
        for line in ("hello", "who trained you", "what is your name", "pagination", "my pdfsize"):
            self.assertFalse(pt.is_page_request(line), line)


class Opener(unittest.TestCase):
    def test_macos_opens_with_open_linux_with_xdg_open_windows_with_startfile(self):
        calls = []
        run = lambda command, **kw: calls.append(command)  # noqa: E731
        self.assertTrue(pt.open_file("/x/a.pdf", platform="darwin", run=run, env={}))
        self.assertTrue(pt.open_file("/x/a.pdf", platform="linux", run=run, env={}))
        self.assertEqual(calls, [["open", "/x/a.pdf"], ["xdg-open", "/x/a.pdf"]])
        started = []
        self.assertTrue(pt.open_file("C:\\a.pdf", platform="win32", startfile=started.append, env={}))
        self.assertEqual(started, ["C:\\a.pdf"])

    def test_no_open_skips_all_three(self):
        def boom(*a, **k):
            raise AssertionError("must not be called")
        for platform in ("darwin", "linux", "win32"):
            self.assertFalse(pt.open_file("/x/a.pdf", platform=platform, run=boom, startfile=boom, env={"NO_OPEN": "1"}))

    def test_a_missing_opener_is_not_an_error(self):
        def missing(*a, **k):
            raise FileNotFoundError("xdg-open")
        self.assertFalse(pt.open_file("/x/a.pdf", platform="linux", run=missing, env={}))


class Script(unittest.TestCase):
    def setUp(self):
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.log = self.kit / "fake.log"
        folder = self.kit / "out" / "chat"
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(bytes(64))
        (folder / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"content": "<|im_start|>"}, {"content": "<|im_end|>"}]}))
        (self.kit / "bin" / "ferrotensor").unlink()
        os.symlink(FAKE, self.kit / "bin" / "ferrotensor")

    def run3(self, *args, text="", **extra):
        env = kitcopy.run_env(self.kit, FAKE_LOG=str(self.log), NO_OPEN="1", **extra)
        return subprocess.run([str(self.kit / "3-page-talk.sh"), *args], cwd=self.kit, input=text, capture_output=True, text=True,
                              env=env, timeout=60)

    def test_the_script_writes_a_page_into_out_pages_and_names_the_model(self):
        run = self.run3(text=ASK + "\n/exit\n")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("== Model loaded: the model of step 1 (trained from scratch, not styled), from out/chat", run.stdout)
        self.assertIn("make a pdf for the hack hour, what all should i say", run.stdout)
        self.assertIn("you> ", run.stdout)
        path = self.kit / "out" / "pages" / "hack-hour.pdf"
        self.assertIn("== Page written to %s" % path, run.stdout)
        self.assertTrue(path.read_bytes().startswith(b"%PDF-1.4"))
        self.assertIn(b"the chat model in out/chat.", path.read_bytes())

    def test_a_model_trained_without_page_rows_says_so_in_one_line_and_how_to_train_one(self):
        marker = self.kit / "out" / "chat" / "page-rows.txt"
        marker.write_text("no\n")
        run = self.run3(text="/exit\n")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        lines = [l for l in run.stdout.splitlines() if "without page rows" in l]
        self.assertEqual(len(lines), 1, run.stdout)
        self.assertIn("will not write a page", lines[0])
        self.assertIn('CHAT_DATA_ARGS="--pages-share 0.05 --pages-refuse-part 0.30" ./1-chat-train.sh --name YourName --out out/chat-pages', lines[0])
        self.assertIn("./3-page-talk.sh --out out/chat-pages", lines[0])
        marker.write_text("yes\n")
        self.assertNotIn("without page rows", self.run3(text="/exit\n").stdout)
        marker.unlink()
        run = self.run3(text="/exit\n")
        self.assertNotIn("without page rows", run.stdout)
        lines = [l for l in run.stdout.splitlines() if "no page-rows.txt" in l]
        self.assertEqual(len(lines), 1, run.stdout)
        self.assertIn("not known", lines[0])
        self.assertIn("./1-chat-train.sh --name YourName --out out/chat-pages, then ./3-page-talk.sh --out out/chat-pages", lines[0])

    def test_a_styled_model_is_named_as_styled_and_out_picks_another_folder(self):
        other = self.kit / "out" / "mine"
        shutil.copytree(self.kit / "out" / "chat", other)
        (other / "style-card.json").write_text("{}")
        run = self.run3("--out", "out/mine", text="/exit\n")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("the styled model of step 2", run.stdout)
        self.assertIn("from out/mine", run.stdout)

    def test_refusals(self):
        for args, word in ((("--out", "out/none"), "there is no model in"), (("--wat",), "unknown option"), (("--out",), "--out needs a folder")):
            run = self.run3(*args)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertIn("FAIL:", run.stderr)
            self.assertIn(word, run.stderr)
            self.assertNotIn("Traceback", run.stderr)
        text = self.kit / "out" / "text"
        text.mkdir()
        (text / "model.safetensors").write_bytes(bytes(8))
        (text / "tokenizer.json").write_text("{}")
        run = self.run3("--out", "out/text")
        self.assertIn("trained on a text file", run.stderr)

    def test_help_exits_zero(self):
        run = self.run3("--help")
        self.assertEqual(run.returncode, 0)
        self.assertIn("usage: ./3-page-talk.sh [--out FOLDER]", run.stdout)

    def test_the_script_makes_no_network_call(self):
        text = (KIT / "3-page-talk.sh").read_text() + (KIT / "chat" / "page_talk.py").read_text()
        for word in ("curl", "wget", "http://", "https://", "socket", "urllib"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
