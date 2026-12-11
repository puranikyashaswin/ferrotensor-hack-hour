"""The two chat steps: ./1-chat-train.sh (data, pretrain on chat rows) and ./1-chat-talk.sh (the chat), their options and refusals,
and chat/exam.py --ask chat. They run in a copy of the kit with the stub `ferrotensor`: no GPU, no network beyond 127.0.0.1.
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import errno
import importlib.util
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_wall  # noqa: E402

SMALL = "--rows 1500 --val-rows 100"  # the generator's own flags: the stub trains nothing, so a small file does
FLAGS = {"--tokenizer": "bpe", "--vocab-size": "2048", "--context": "128", "--seq-len": "128", "--batch-size": "32",
         "--warmup-steps": "50", "--grad-clip": "1", "--seed": "1", "--layers": "4", "--hidden": "256", "--heads": "4",
         "--lr": "1e-3", "--max-steps": "977", "--loss-on": "response"}


def calls_of(log):
    """The argument lists that the stub binary was called with."""
    return [json.loads(line) for line in Path(log).read_text().splitlines()] if Path(log).exists() else []


def run_on_terminal(kit, script, *args, keys=b"", **extra):
    """Run a script with a terminal as its stdin and stdout, as a person at a keyboard has: keys are typed at once
    (b"hi\\n\\x04" is a message and then Ctrl-D). Returns (exit code, output)."""
    master, slave = pty.openpty()
    proc = subprocess.Popen([str(kit / script), *args], cwd=kit, env=kitcopy.run_env(kit, **extra), stdin=slave, stdout=slave,
                            stderr=subprocess.PIPE, text=True, close_fds=True)
    os.close(slave)
    if keys:
        os.write(master, keys)
    chunks = []
    end = time.time() + 30
    while time.time() < end:
        ready, _, _ = select.select([master], [], [], 0.5)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        try:
            data = os.read(master, 4096)
        except OSError as err:
            if err.errno == errno.EIO:  # the other end is closed: the script has ended
                break
            raise
        if not data:
            break
        chunks.append(data)
    proc.wait(timeout=10)
    os.close(master)
    proc.stderr.close()
    return proc.returncode, b"".join(chunks).decode("utf-8", "replace")


class StepCase(unittest.TestCase):
    def setUp(self):
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.log = self.kit / "calls.log"

    def train(self, *args, bare=False, **extra):
        """Runs ./1-chat-train.sh. It needs a name (the model says it), so --name Tester is added unless bare=True or --name is given."""
        extra.setdefault("CHAT_DATA_ARGS", SMALL)
        if not bare and "--name" not in args:
            args = ("--name", "Tester") + args
        return kitcopy.run_script(self.kit, "1-chat-train.sh", *args, STUB_LOG=str(self.log), **extra)

    def talk(self, *args, text=None, **extra):
        return subprocess.run([str(self.kit / "1-chat-talk.sh"), *args], cwd=self.kit, input=text, capture_output=True, text=True,
                              env=kitcopy.run_env(self.kit, STUB_LOG=str(self.log), **extra), timeout=60)

    def refused(self, run, *words):
        """A refusal ends with exit 1, one FAIL line that names the fix, and no traceback."""
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        fails = [line for line in run.stderr.splitlines() if line.startswith("FAIL:")]
        self.assertEqual(len(fails), 1, run.stderr)
        for word in words:
            self.assertIn(word, fails[0])
        self.assertNotIn("Traceback", run.stderr)

    def make_model(self, name="chat", rows=True):
        folder = self.kit / "out" / name
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(bytes(64))
        tokens = {"added_tokens": [{"content": "<|im_start|>"}, {"content": "<|im_end|>"}]} if rows else {"model": {"type": "BPE"}}
        (folder / "tokenizer.json").write_text(json.dumps(tokens))
        return folder


class TrainRuns(StepCase):
    def test_it_makes_the_data_trains_with_the_picked_flags_and_ends_with_the_time(self):
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        pretrain = [c for c in calls_of(self.log) if c[:1] == ["pretrain"] and "--data" in c]
        self.assertEqual(len(pretrain), 1)
        args = pretrain[0]
        self.assertEqual(args[args.index("--data") + 1], str(self.kit / "out" / "chat-data" / "chat.jsonl"))
        self.assertEqual(args[args.index("--out") + 1], str(self.kit / "out" / "chat"))
        for flag, value in FLAGS.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        self.assertIn("--json", args)
        self.assertGreater(len((self.kit / "out" / "chat-data" / "chat.jsonl").read_text().splitlines()), 1000)
        self.assertTrue((self.kit / "out" / "chat" / "model.safetensors").exists())
        self.assertIn("CHAT-TRAIN loss 5.1162 -> 0.219 (5245184 parameters, 977 steps, training 30.3 s)", run.stdout)
        self.assertRegex(run.stdout.splitlines()[-1], r"^Elapsed: \d+ s\. Next: \./1-chat-talk\.sh$")
        self.assertIn("step |   loss", run.stderr, "the loss table of pretrain must reach the screen while it trains")
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_name_and_place_reach_the_data(self):
        run = self.train("--name", "Zed", "--place", "Bay Four")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        rows = (self.kit / "out" / "chat-data" / "chat.jsonl").read_text()
        self.assertIn("Zed", rows)
        self.assertIn("Bay Four", rows)
        self.assertNotIn("Asha", rows)

    def test_steps_and_out_can_be_changed(self):
        run = self.train("--out", "out/mine", STEPS="40")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        args = [c for c in calls_of(self.log) if c[:1] == ["pretrain"] and "--data" in c][0]
        self.assertEqual(args[args.index("--max-steps") + 1], "40")
        self.assertEqual(args[args.index("--out") + 1], str(self.kit / "out" / "mine"))
        self.assertTrue((self.kit / "out" / "mine" / "model.safetensors").exists())
        self.assertFalse((self.kit / "out" / "chat").exists())

    def test_the_loss_goes_to_the_wall_when_joined(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        (self.kit / "out" / "wall.env").write_text("WALL_URL=%s\nWALL_TOKEN=stubtoken0123456789\nWALL_NAME=tester\n" % url)
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        metrics = [p["body"] for p in posts if p["path"] == "/api/metric"]
        self.assertTrue(metrics, "no metric reached the Wall")
        self.assertTrue(all(m["phase"] == "pretrain" for m in metrics))


class TrainRefuses(StepCase):
    def assert_untouched(self):
        self.assertEqual([c for c in calls_of(self.log) if "--data" in c], [], "pretrain must not start")
        self.assertFalse((self.kit / "out" / "chat-data").exists(), "no data may be made before a refusal")
        self.assertFalse((self.kit / "out" / ".run.lock").exists(), "the run lock must be freed")

    def test_an_existing_output_folder(self):
        folder = self.make_model()
        run = self.train()
        self.refused(run, "out/chat", "already exists", "--out")
        self.assertTrue((folder / "model.safetensors").exists(), "the old model must stay")
        self.assert_untouched()

    def test_an_existing_folder_given_with_out(self):
        (self.kit / "out" / "mine").mkdir()
        run = self.train("--out", "out/mine")
        self.refused(run, "out/mine", "already exists")
        self.assert_untouched()

    def test_a_missing_program(self):
        os.unlink(self.kit / "bin" / "ferrotensor")
        run = self.train(PATH="/usr/bin:/bin")
        self.refused(run, "no ferrotensor binary", "./setup.sh")
        self.assert_untouched()

    def test_a_program_too_old_for_chat_rows(self):
        run = self.train(STUB_OLD="1", STUB_VERSION="0.7.4")
        self.refused(run, "ferrotensor-cli 0.7.4", "too old", "--loss-on")
        self.assert_untouched()

    def test_an_unknown_option_and_a_missing_value(self):
        self.refused(self.train("--steps", "5"), "unknown option --steps")
        self.refused(self.train("--name"), "--name needs a value")
        self.refused(self.train("--place", ""), "--place needs a value")
        self.assert_untouched()

    def test_help_prints_the_usage_and_does_nothing(self):
        run = self.train("--help")
        self.assertEqual(run.returncode, 0)
        self.assertIn("usage: ./1-chat-train.sh [--name NAME] [--place PLACE] [--out FOLDER]", run.stdout)
        self.assert_untouched()

    def test_the_help_still_names_steps_as_an_option(self):
        run = self.train("--help")
        self.assertIn("STEPS=N ./1-chat-train.sh", run.stdout)
        self.assertIn("default 977", run.stdout)

    def test_the_pretrain_line_names_its_machine_gives_no_limit_and_no_restart_and_names_the_rescue_path(self):
        """The Air run: a restart with STEPS=500 gains nothing, and a laptop at 0.5 s per step still ends 977 steps in about 8 minutes."""
        run = self.train(STEPS="200")
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        line = next(l for l in run.stdout.splitlines() if l.startswith("== Training:"))
        self.assertIn("200 steps on out/chat-data/chat.jsonl, about 43 s on an M2 MacBook Air.", line)
        self.assertNotIn("recent laptop", run.stdout)
        for word in ("STEPS=500", "rougher", "faster", "restart", "Ctrl-C", "0.5", "s/step column", "press"):
            self.assertNotIn(word, run.stdout)
        slow = next(l for l in run.stdout.splitlines() if "slower laptop" in l)
        self.assertIn("A slower laptop needs longer: let it run.", slow)
        self.assertIn("still training when part two starts", slow)
        self.assertIn("finished model on a stick: ./1-chat-rescue.sh FOLDER.", slow)

    def test_a_failed_pretrain_says_so(self):
        run = self.train(STUB_FAIL="pretrain")
        self.refused(run, "pretrain failed")
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_step_1_data_has_no_page_rows_by_default_and_chat_data_args_turns_them_on(self):
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        text = (self.kit / "out" / "chat-data" / "chat.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("[pdf: ", text)
        self.assertNotIn("I can write a page only", text)
        self.assertEqual((self.kit / "out" / "chat" / "page-rows.txt").read_text().strip(), "no")
        shutil.rmtree(self.kit / "out" / "chat")
        run = self.train(CHAT_DATA_ARGS=SMALL + " --pages-share 0.05 --pages-refuse-part 0.30")
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        self.assertEqual((self.kit / "out" / "chat" / "page-rows.txt").read_text().strip(), "yes")
        rows = [json.loads(l) for l in (self.kit / "out" / "chat-data" / "chat.jsonl").read_text(encoding="utf-8").splitlines()]
        pages = [r for r in rows if r["response"].startswith("[pdf: ")]
        refusals = [r for r in rows if r["response"].startswith("I can write a page only")]
        self.assertAlmostEqual(len(pages) / len(rows), 0.035, delta=0.007)
        self.assertAlmostEqual(len(refusals) / len(rows), 0.015, delta=0.007)

    def test_step_1_data_has_talk_rows_by_default_and_talk_share_zero_leaves_them_out(self):
        run = self.train(CHAT_DATA_ARGS=SMALL)
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        labels = (self.kit / "out" / "chat-data" / "chat_labels.tsv").read_text(encoding="utf-8").split("\n")
        n = len([x for x in labels if x])
        for kind, part in (("talk_hello", 0.22), ("talk_react", 0.34), ("talk_nonsense", 0.28), ("talk_unknown", 0.16)):
            got = sum(x.startswith(kind + "\t") for x in labels)
            self.assertAlmostEqual(got / n, 0.09 * part, delta=0.008, msg=kind)
        self.assertAlmostEqual(sum(x.startswith("talk_how\t") for x in labels) / n, 0.03, delta=0.008, msg="talk_how")
        shutil.rmtree(self.kit / "out" / "chat")
        run = self.train(CHAT_DATA_ARGS=SMALL, TALK_SHARE="0", HOW_SHARE="0")
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        labels = (self.kit / "out" / "chat-data" / "chat_labels.tsv").read_text(encoding="utf-8")
        self.assertNotIn("talk_", labels)

    def test_a_failed_data_step_says_so(self):
        run = self.train(CHAT_DATA_ARGS="--rows 0")
        self.refused(run)
        self.assertEqual([c for c in calls_of(self.log) if "--data" in c], [])

    def test_a_second_script_at_the_same_time_is_refused(self):
        lock = self.kit / "out" / ".run.lock"
        lock.mkdir()
        (lock / "owner").write_text("%d ./1-chat-train.sh\n" % os.getpid())
        run = self.train()
        self.refused(run, "./1-chat-train.sh is already running")
        self.assert_untouched_except_lock()

    def assert_untouched_except_lock(self):
        self.assertEqual([c for c in calls_of(self.log) if "--data" in c], [])
        self.assertFalse((self.kit / "out" / "chat-data").exists())


class TalkOpens(StepCase):
    def test_a_rows_model_opens_the_full_screen_chat_on_a_terminal(self):
        self.make_model()
        code, out = run_on_terminal(self.kit, "1-chat-talk.sh", STUB_LOG=str(self.log))
        self.assertEqual(code, 0, out)
        self.assertIn("STUB SCREEN OPEN", out)
        chat = [c for c in calls_of(self.log) if c[:1] == ["chat"]]
        self.assertEqual(len(chat), 1)
        self.assertEqual(chat[0][chat[0].index("--model") + 1], str(self.kit / "out" / "chat"))
        self.assertEqual(chat[0][chat[0].index("--max-new-tokens") + 1], "40")
        self.assertNotIn("--plain", chat[0])

    def test_plain_asks_for_the_line_chat_even_on_a_terminal(self):
        self.make_model()
        code, out = run_on_terminal(self.kit, "1-chat-talk.sh", "--plain", keys=b"hi\n\x04", STUB_LOG=str(self.log))
        self.assertEqual(code, 0, out)
        self.assertNotIn("STUB SCREEN OPEN", out)
        self.assertIn("Hello! I am Ferro, you said hi", out)
        chat = [c for c in calls_of(self.log) if c[:1] == ["chat"]][0]
        self.assertIn("--plain", chat)

    def test_piped_questions_get_one_reply_line_each(self):
        self.make_model()
        run = self.talk(text="hi\nwho are you?\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        replies = [json.loads(line)["reply"] for line in run.stdout.splitlines() if line.startswith("{")]
        self.assertEqual(replies, ["Hello! I am Ferro, you said hi", "Hello! I am Ferro, you said who are you?"])
        self.assertNotIn("STUB SCREEN OPEN", run.stdout)

    def test_a_model_in_another_folder_with_out(self):
        self.make_model("other")
        run = self.talk("--out", "out/other", text="hi\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        chat = [c for c in calls_of(self.log) if c[:1] == ["chat"]][0]
        self.assertEqual(chat[chat.index("--model") + 1], str(self.kit / "out" / "other"))

    def test_a_text_model_gets_the_plain_question_and_answer_loop(self):
        self.make_model(rows=False)
        run = self.talk(text="hello there\nhow are you\n\nignored after the empty line\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines()[-2:], ["Hello! I am Ferro.", "Hello! I am Ferro."], run.stdout)
        self.assertNotIn("User:", run.stdout, "the prompt and the next line of the dialogue must be cut away")
        calls = calls_of(self.log)
        self.assertEqual([c for c in calls if c[:1] == ["chat"]], [], "chat cannot open a text model")
        generate = [c for c in calls if c[:1] == ["generate"]]
        self.assertEqual(len(generate), 2, "one call per message, and none after the empty line")
        self.assertIn("--raw", generate[0])
        self.assertEqual(generate[0][generate[0].index("--prompt") + 1], "User: hello there\nBot:")
        self.assertEqual(generate[1][generate[1].index("--prompt") + 1], "User: how are you\nBot:")

    def test_the_loop_goes_on_when_one_answer_fails(self):
        self.make_model(rows=False)
        run = self.talk(text="one\ntwo\n", STUB_GENERATE_FAIL_ONCE=str(self.kit / "failed.once"))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("(the model could not answer: stub: the first generate call fails)", run.stdout)
        self.assertIn("Hello! I am Ferro.", run.stdout)
        self.assertEqual(list((self.kit / "out").glob("chat-talk.*.json")), [], "the reply file must be removed")


class TalkRefuses(StepCase):
    def test_no_model_names_the_training_step(self):
        self.refused(self.talk(text=""), "no model", "./1-chat-train.sh")
        self.assertEqual(calls_of(self.log), [])

    def test_a_folder_that_is_not_a_finished_model(self):
        folder = self.make_model()
        (folder / "model.safetensors").unlink()
        self.refused(self.talk(text=""), "not a finished model", "./1-chat-train.sh")
        self.assertEqual(calls_of(self.log), [])

    def test_a_missing_program(self):
        self.make_model()
        os.unlink(self.kit / "bin" / "ferrotensor")
        self.refused(self.talk(text="", PATH="/usr/bin:/bin"), "no ferrotensor binary", "./setup.sh")

    def test_an_unknown_option_and_a_missing_folder_value(self):
        self.refused(self.talk("--fast", text=""), "unknown option --fast")
        self.refused(self.talk("--out", text=""), "--out needs a folder")

    def test_help(self):
        run = self.talk("--help", text="")
        self.assertEqual(run.returncode, 0)
        self.assertIn("usage: ./1-chat-talk.sh [--out FOLDER] [--plain]", run.stdout)


class KitHelpers(unittest.TestCase):
    def kit_py(self, *args):
        return subprocess.run([sys.executable, "-I", str(KIT / "kit.py"), *args], capture_output=True, text=True, timeout=30)

    def test_chat_kind(self):
        tmp = Path(kitcopy.tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self.assertEqual(self.kit_py("chat-kind", str(tmp)).stdout, "\n")
        (tmp / "tokenizer.json").write_text('{"model": {}}')
        self.assertEqual(self.kit_py("chat-kind", str(tmp)).stdout, "text\n")
        (tmp / "tokenizer.json").write_text('{"added_tokens": [{"content": "<|im_start|>"}]}')
        self.assertEqual(self.kit_py("chat-kind", str(tmp)).stdout, "text\n", "both tokens are needed")
        (tmp / "tokenizer.json").write_text('{"added_tokens": [{"content": "<|im_start|>"}, {"content": "<|im_end|>"}]}')
        self.assertEqual(self.kit_py("chat-kind", str(tmp)).stdout, "rows\n")

    def test_reply_cuts_the_prompt_and_the_next_line(self):
        tmp = Path(kitcopy.tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        path = tmp / "r.json"
        prompt = "User: hi\nBot:"
        for text, want in ((prompt + " Hi! I am Ferro.\nUser: next", "Hi! I am Ferro."), ("Hi!\nmore", "Hi!"),
                           (prompt + "\n", "(no reply)"), (prompt + " bell\x07 ok", "bell ok")):
            path.write_text(json.dumps({"text": text}))
            self.assertEqual(self.kit_py("reply", str(path), prompt).stdout.strip(), want)
        self.assertEqual(self.kit_py("reply", str(tmp / "missing.json"), prompt).stdout.strip(), "(no reply)")


class ExamAsksThroughChat(StepCase):
    def run_exam(self, *args):
        folder = self.make_model()
        save = self.kit / "exam.json"
        run = subprocess.run([sys.executable, "-I", str(KIT / "chat" / "exam.py"), "--bin", str(self.kit / "bin" / "ferrotensor"),
                              "--model", str(folder), "--save", str(save), *args], capture_output=True, text=True, timeout=120,
                             env=kitcopy.run_env(self.kit, STUB_LOG=str(self.log)))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        return json.loads(save.read_text())

    def test_chat_mode_is_one_fresh_greedy_process_per_message(self):
        saved = self.run_exam("--ask", "chat")
        self.assertEqual(saved["ask"], "chat")
        self.assertEqual(len(saved["rows"]), 72)
        calls = calls_of(self.log)
        self.assertEqual([c[0] for c in calls], ["chat"] * 72)
        for call in calls:
            self.assertEqual(call[call.index("--max-new-tokens") + 1], "40")
            self.assertEqual(call[call.index("--temperature") + 1], "0")
            self.assertIn("--json", call)
        self.assertTrue(all(r["reply"] == "Hello! I am Ferro, you said " + r["text"] for r in saved["rows"]))

    def test_the_default_is_still_generate_raw(self):
        saved = self.run_exam()
        self.assertEqual(saved["ask"], "generate")
        calls = calls_of(self.log)
        self.assertEqual({c[0] for c in calls}, {"generate"})
        self.assertIn("--raw", calls[0])
        self.assertEqual(calls[0][calls[0].index("--prompt") + 1].split("\n")[1], "Bot:")

    def test_an_error_line_of_chat_is_a_wrong_reply_not_a_crash(self):
        spec = importlib.util.spec_from_file_location("exam_for_steps", KIT / "chat" / "exam.py")
        exam = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exam)
        folder = self.kit / "out" / "notchat"
        folder.mkdir(parents=True)
        (folder / "tokenizer.json").write_text("{}")  # the stub refuses it as the real chat refuses a text model
        reply = exam.ask(str(self.kit / "bin" / "ferrotensor"), str(folder), "hi", how="chat")
        self.assertTrue(reply.startswith("ERROR rc=2"), reply)
        self.assertIn("ChatML", reply)


if __name__ == "__main__":
    unittest.main()
