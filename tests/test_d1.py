"""List D1 of the kit: the name of the model, the two posts of step 1 to the Wall, the check of the binary and the talk scripts.
They run in a copy of the kit with the stub `ferrotensor` and the stub Wall: no GPU, no network beyond 127.0.0.1.
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_wall  # noqa: E402
from test_chat_steps import SMALL, calls_of  # noqa: E402


class D1Case(unittest.TestCase):
    def make(self, wall_url=None):
        self.kit = kitcopy.make_kit(wall_url)
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.log = self.kit / "calls.log"

    def train(self, *args, **extra):
        extra.setdefault("CHAT_DATA_ARGS", SMALL)
        extra.setdefault("STUB_CHECKPOINT_GAP", "1.5")
        return kitcopy.run_script(self.kit, "1-chat-train.sh", *args, STUB_LOG=str(self.log), **extra)

    def talk(self, script, *args, text="", **extra):
        return subprocess.run([str(self.kit / script), *args], cwd=self.kit, input=text, capture_output=True, text=True,
                              env=kitcopy.run_env(self.kit, STUB_LOG=str(self.log), **extra), timeout=60)

    def wall(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return posts, url

    def rows(self):
        return (self.kit / "out" / "chat-data" / "chat.jsonl").read_text()


class TheName(D1Case):
    def test_without_a_name_it_stops_with_one_line_that_shows_the_command(self):
        self.make()
        run = self.train()
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        fails = [line for line in run.stderr.splitlines() if line.startswith("FAIL:")]
        self.assertEqual(len(fails), 1, run.stderr)
        self.assertIn("./1-chat-train.sh --name YOURNAME", fails[0])
        self.assertIn("./join.sh", fails[0])
        self.assertNotIn("Traceback", run.stderr)
        self.assertFalse((self.kit / "out" / "chat-data").exists(), "nothing is made before the name is known")
        self.assertFalse(self.log.exists(), "the binary is not called")
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_the_name_given_to_join_is_the_name_of_the_model(self):
        _, url = self.wall()
        self.make(url)   # out/wall.env holds WALL_NAME=tester, as ./join.sh writes it
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        rows = self.rows()
        self.assertIn("tester", rows)
        self.assertNotIn("Asha", rows)

    def test_the_name_of_join_may_have_a_number_the_wall_added(self):
        _, url = self.wall()
        self.make(url)
        env = self.kit / "out" / "wall.env"
        env.write_text(env.read_text().replace("WALL_NAME=tester", "WALL_NAME=Mia-2"))
        self.assertEqual(self.train().returncode, 0)
        self.assertIn("Mia-2", self.rows())

    def test_a_name_on_the_command_line_wins(self):
        _, url = self.wall()
        self.make(url)
        run = self.train("--name", "Zed")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        rows = self.rows()
        self.assertIn("Zed", rows)
        self.assertNotIn("tester", rows)

    def test_a_wall_file_without_a_name_is_the_same_as_none(self):
        _, url = self.wall()
        self.make(url)
        (self.kit / "out" / "wall.env").write_text("WALL_URL=%s\nWALL_TOKEN=stubtoken0123456789\n" % url)
        run = self.train()
        self.assertEqual(run.returncode, 1)
        self.assertIn("--name YOURNAME", run.stderr)

    def test_the_model_answers_who_trained_you_with_the_name(self):
        _, url = self.wall()
        self.make(url)
        self.assertEqual(self.train().returncode, 0)
        talk = self.talk("1-chat-talk.sh", "--plain", text="who trained you?\n/exit\n")
        self.assertEqual(talk.returncode, 0, talk.stderr)
        self.assertIn("tester", talk.stdout)

    def test_the_generator_keeps_its_default_name_for_its_own_tests(self):
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, True)
        done = subprocess.run([sys.executable, "-I", str(KIT / "chat" / "gen_chat.py"), "--out", str(out / "d"), "--seed", "1",
                               "--rows", "1500", "--val-rows", "100"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-300:])
        self.assertIn("Asha", (out / "d" / "chat.jsonl").read_text())


def samples(posts):
    return [p["body"] for p in posts if p["path"] == "/api/sample"]


class TheWallPosts(D1Case):
    def test_it_posts_hi_at_step_0_a_third_two_thirds_and_the_end_then_who_trained_you(self):
        posts, url = self.wall()
        self.make(url)
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        sent = samples(posts)
        steps = [b.get("step") for b in sent]
        self.assertEqual(steps, [0, 326, 652, 977, None], "texts in the order they were posted: %s" % sent)
        for body in sent[:4]:
            self.assertTrue(body["text"].startswith("Hello! I am Ferro, you said hi"), body)
            self.assertNotIn("before", body)
        self.assertIn("(step 326)", sent[1]["text"])
        self.assertIn("(step 652)", sent[2]["text"])
        last = sent[4]
        self.assertNotIn("step", last)
        self.assertNotIn("before", last)
        self.assertIn("tester", last["text"], "the reply to who trained you? names the one who joined")
        for body in sent:
            self.assertEqual(body["token"], stub_wall.TOKEN)
            self.assertLessEqual(len(body["text"]), 200)
        pretrain = [c for c in calls_of(self.log) if c[:1] == ["pretrain"] and "--data" in c][0]
        self.assertEqual(pretrain[pretrain.index("--save-every") + 1], "326")
        self.assertFalse((self.kit / "out" / "chat-live").exists(), "the copy of the checkpoints is removed")

    def test_the_two_questions_are_asked_to_the_finished_model(self):
        posts, url = self.wall()
        self.make(url)
        self.assertEqual(self.train().returncode, 0)
        chats = [c for c in calls_of(self.log) if c[:1] == ["chat"]]
        final = [c for c in chats if c[c.index("--model") + 1] == str(self.kit / "out" / "chat")]
        self.assertEqual(len(final), 2, chats)
        for call in final:
            self.assertEqual(call[call.index("--max-new-tokens") + 1], "40")   # chat refuses the default of 128 with 128 positions
            self.assertIn("--json", call)

    def test_without_a_wall_nothing_extra_is_asked_or_saved(self):
        self.make()
        run = self.train("--name", "Zed")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        calls = calls_of(self.log)
        self.assertEqual([c for c in calls if c[:1] == ["chat"]], [])
        pretrain = [c for c in calls if c[:1] == ["pretrain"] and "--data" in c][0]
        self.assertNotIn("--save-every", pretrain)
        self.assertNotIn("Live text", run.stderr)
        self.assertNotIn("Wall", run.stderr + run.stdout)

    def test_a_save_every_of_the_tests_is_kept(self):
        posts, url = self.wall()
        self.make(url)
        run = self.train(PRETRAIN_ARGS="--save-every 400")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        pretrain = [c for c in calls_of(self.log) if c[:1] == ["pretrain"] and "--data" in c][0]
        self.assertEqual(pretrain.count("--save-every"), 1)

    def test_a_dead_network_does_not_fail_or_delay_the_training(self):
        self.make("http://127.0.0.1:9")   # nothing listens there
        started = time.monotonic()
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertIn("CHAT-TRAIN loss", run.stdout)
        self.assertTrue((self.kit / "out" / "chat" / "model.safetensors").is_file())
        self.assertLess(time.monotonic() - started, 60)
        self.assertNotIn("Traceback", run.stderr)

    def test_a_wall_that_answers_500_does_not_fail_the_training(self):
        server, posts, url = stub_wall.start(status=500)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.make(url)
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertIn("CHAT-TRAIN loss", run.stdout)
        self.assertNotIn("Traceback", run.stderr)

    def test_a_chat_that_fails_posts_no_reply_and_does_not_fail_the_training(self):
        posts, url = self.wall()
        self.make(url)
        run = self.train(STUB_CHAT_FAIL="1")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertEqual(samples(posts), [])
        self.assertIn("CHAT-TRAIN loss", run.stdout)
        self.assertNotIn("Traceback", run.stderr)

    def test_the_metric_lines_still_go_to_the_wall(self):
        posts, url = self.wall()
        self.make(url)
        self.assertEqual(self.train().returncode, 0)
        self.assertGreater(len([p for p in posts if p["path"] == "/api/metric"]), 0)


class TheCheck(D1Case):
    def check(self, **extra):
        return kitcopy.run_script(self.kit, "setup.sh", "--check", **extra)

    def missing(self, done):
        return [line for line in done.stdout.splitlines() if line.startswith("MISSING")]

    def test_a_binary_without_loss_on_fails_the_check_with_one_plain_line(self):
        self.make()
        done = self.check(STUB_OLD="1")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        lines = self.missing(done)
        self.assertEqual(len(lines), 1, done.stdout)
        self.assertIn("binary:", lines[0])
        self.assertIn("cannot train on chat rows", lines[0])
        self.assertIn("--loss-on", lines[0])
        self.assertIn("organiser", lines[0])
        self.assertIn("CHECK FAIL: 1 thing(s) missing", done.stdout)
        self.assertNotIn("Traceback", done.stdout + done.stderr)

    def test_the_line_names_the_release_from_one_place(self):
        self.make()
        done = self.check(STUB_OLD="1", FT_VERSION="0.7.5")
        self.assertIn("release 0.7.5", self.missing(done)[0])
        found = [f.name for f in KIT.glob("*.sh") if "FT_VERSION=" in f.read_text() and not f.read_text().count("FT_VERSION=$") ]
        self.assertEqual(found, ["setup.sh"], "FT_VERSION is set in one file")
        self.assertEqual((KIT / "setup.sh").read_text().count('FT_VERSION="${FT_VERSION:-'), 1)

    def test_a_binary_with_loss_on_passes_and_says_so(self):
        self.make()
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.missing(done), [])
        binary = [line for line in done.stdout.splitlines() if "binary:" in line]
        self.assertEqual(len(binary), 1)
        self.assertTrue(binary[0].startswith("PASS"))
        self.assertIn("trains on chat rows", binary[0])

    def test_a_pretrain_help_that_fails_is_the_same_line(self):
        self.make()
        bin_dir = self.kit / "bin"
        (bin_dir / "ferrotensor").unlink()
        (bin_dir / "ferrotensor").write_text('#!/bin/sh\ncase "$1" in --version) echo "ferrotensor-cli 0.7.4" ;; pretrain) exit 1 ;; '
                                            '*) cat "%s" ;; esac\n' % (self.kit / "out" / "info.json"))
        (bin_dir / "ferrotensor").chmod(0o755)
        done = self.check()
        self.assertEqual(len(self.missing(done)), 1, done.stdout)
        self.assertIn("cannot train on chat rows", self.missing(done)[0])


class TheJoin(D1Case):
    def test_join_prints_the_v3_next_step_and_nothing_of_the_v2_story(self):
        self.make()
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        done = kitcopy.run_script(self.kit, "join.sh", "ada", url)
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        out = done.stdout
        self.assertIn("./1-chat-train.sh", out.splitlines()[-1])
        self.assertIn("JOINED as ada", out)
        self.assertIn('"who trained you?"', out)
        self.assertIn('"hi"', out)
        for word in ("1-pretrain", "2-finetune", "3-score", "ROMEO", "SCORE", "scoring", "adapter", "untouched"):
            self.assertNotIn(word, out)
        self.assertIn("WALL_NAME=ada", (self.kit / "out" / "wall.env").read_text())

    def test_join_then_train_gives_the_model_the_joined_name(self):
        self.make()
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        done = kitcopy.run_script(self.kit, "join.sh", "taken-ada", url)   # the stub Wall adds -2 to a name that starts with taken-
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        self.assertIn("so the room's screen named you taken-ada-2", done.stdout)
        self.assertEqual(self.train().returncode, 0)
        self.assertIn("taken-ada-2", self.rows())


class TheTalk(D1Case):
    def step2(self):
        run = kitcopy.run_script(self.kit, "2-style-train.sh", str(KIT / "chat" / "cards" / "example-english.json"),
                                 CHAT_DATA_ARGS=SMALL, STUB_LOG=str(self.log))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def model_lines(self, run):
        return [line for line in run.stdout.splitlines() if line.startswith("== Model loaded")]

    def refused(self, run, *words):
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        fails = [line for line in run.stderr.splitlines() if line.startswith("FAIL:")]
        self.assertEqual(len(fails), 1, run.stderr)
        for word in words:
            self.assertIn(word, fails[0])
        self.assertNotIn("Traceback", run.stderr)

    def test_the_first_talk_script_names_the_model_of_step_1(self):
        self.make()
        self.assertEqual(self.train("--name", "Zed").returncode, 0)
        run = self.talk("1-chat-talk.sh", "--plain", text="hi\n/exit\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = self.model_lines(run)
        self.assertEqual(len(lines), 1, run.stdout)
        self.assertIn("model of step 1", lines[0])
        self.assertIn("out/chat", lines[0])

    def test_after_step_2_both_scripts_name_the_styled_model(self):
        self.make()
        self.assertEqual(self.train("--name", "Zed").returncode, 0)
        self.step2()
        for script in ("1-chat-talk.sh", "2-style-talk.sh"):
            run = self.talk(script, "--plain", text="hi\n/exit\n")
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = self.model_lines(run)
            self.assertEqual(len(lines), 1, run.stdout)
            self.assertIn("styled model of step 2", lines[0])

    def test_before_talks_to_the_kept_model_of_step_1(self):
        self.make()
        self.assertEqual(self.train("--name", "Zed").returncode, 0)
        self.step2()
        self.assertTrue((self.kit / "out" / "chat.step1" / "model.safetensors").is_file())
        run = self.talk("2-style-talk.sh", "--before", "--plain", text="who trained you?\n/exit\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = self.model_lines(run)
        self.assertEqual(len(lines), 1, run.stdout)
        self.assertIn("model of step 1", lines[0])
        self.assertIn("out/chat.step1", lines[0])
        chats = [c for c in calls_of(self.log) if c[:1] == ["chat"]]
        self.assertEqual(chats[-1][chats[-1].index("--model") + 1], str(self.kit / "out" / "chat.step1"))
        self.assertIn("Zed", run.stdout, "the model of step 1 still says who trained it")

    def test_before_without_step_2_says_what_to_run(self):
        self.make()
        self.assertEqual(self.train("--name", "Zed").returncode, 0)
        self.refused(self.talk("2-style-talk.sh", "--before", text=""), "out/chat.step1", "./2-style-train.sh")

    def test_before_and_out_together_are_refused(self):
        self.make()
        self.refused(self.talk("2-style-talk.sh", "--before", "--out", "out/x", text=""), "--before or --out")

    def test_the_old_ways_of_the_talk_scripts_still_work(self):
        self.make()
        self.assertEqual(self.train("--name", "Zed").returncode, 0)
        run = self.talk("2-style-talk.sh", text="")
        self.refused(run, "step 1", "./2-style-train.sh")
        self.step2()
        self.assertEqual(self.talk("2-style-talk.sh", "--out", "out/chat", "--plain", text="hi\n").returncode, 0)

    def test_the_second_talk_script_makes_no_network_call(self):
        posts, url = self.wall()
        self.make(url)
        self.assertEqual(self.train().returncode, 0)
        self.step2()
        before = len(posts)
        for args in (("--plain",), ("--before", "--plain")):
            self.assertEqual(self.talk("2-style-talk.sh", *args, text="hi\n").returncode, 0)
        self.assertEqual(len(posts), before)


if __name__ == "__main__":
    unittest.main()
