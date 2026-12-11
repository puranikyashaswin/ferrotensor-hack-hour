"""Breaking the kit on purpose: a broken Wall, odd paths and names, two runs at once, a folder that cannot be written,
and a script run without its binary. Each test says what a person sees and holds the kit to one clear line, no traceback.

Run with the others: python3 -I -m unittest discover -s tests -v (from the kit folder). The stub binary stands in for ferrotensor.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_wall  # noqa: E402

TRAIN = dict(STEPS="200", PRETRAIN_ARGS="--save-every 50", CHAT_DATA_ARGS="--rows 1500 --val-rows 100")


def flow(kit):
    """Run step 1 of the hour. Returns (seconds, [CompletedProcess])."""
    started = time.monotonic()
    runs = [kitcopy.run_script(kit, "1-chat-train.sh", "--name", "ada", timeout=300, **TRAIN)]
    return time.monotonic() - started, runs


class BrokenWall(unittest.TestCase):
    """(a) The Wall answers every post with HTTP 500, then every post only after 10 s."""

    @classmethod
    def setUpClass(cls):
        kit = kitcopy.make_kit()
        try:
            cls.base_seconds, runs = flow(kit)
        finally:
            shutil.rmtree(kit, True)
        assert all(r.returncode == 0 for r in runs), [r.stderr[-300:] for r in runs]

    def check(self, status=200, delay=0, final_seconds=0):
        server, posts, url = stub_wall.start(status=status, delay=delay)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = kitcopy.make_kit(wall_url=url)
        self.addCleanup(shutil.rmtree, kit, True)
        seconds, runs = flow(kit)
        for run in runs:
            self.assertEqual(run.returncode, 0, run.stderr[-500:])
            self.assertNotIn("Traceback", run.stdout + run.stderr)
        # A final post (the last text of a run) ignores the pause and tries 3 times with a 2 s limit (ruling of 9 Dec 2026).
        # After the first one fails all its tries, the later ones in the next 120 s try once with a 1 s limit.
        # Every other post, and every final post to a Wall that answers at once, must add nothing.
        allowed = 3.0 + final_seconds
        self.assertLessEqual(seconds - self.base_seconds, allowed, "the run took %.1f s longer than without a Wall" % (seconds - self.base_seconds))
        self.assertGreater(len(posts), 0, "the kit should have tried the Wall")
        self.assertFalse(kitcopy.processes_of(kit), "a process is left")
        return runs

    def test_every_post_answered_with_http_500(self):
        runs = self.check(status=500)
        self.assertIn("CHAT-TRAIN loss", runs[0].stdout)  # the result is still printed on the screen

    def test_every_post_stalled_for_ten_seconds(self):
        runs = self.check(delay=10, final_seconds=20)
        self.assertIn("CHAT-TRAIN loss", runs[0].stdout)

    def test_the_pause_ends_by_itself_and_a_working_wall_clears_it(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = kitcopy.make_kit(wall_url=url)
        self.addCleanup(shutil.rmtree, kit, True)
        pause = kit / "out" / "wall.pause"
        code = "import sys; sys.path.insert(0, '.'); import kit; kit.post_wall(sys.argv[1], {'token': 'stubtoken0123456789'})"
        post = lambda: subprocess.run(["python3", "-I", "-c", code, url + "/api/metric"], cwd=kit,
                                      capture_output=True, text=True, env=kitcopy.run_env(kit))
        pause.write_text(json.dumps({"fails": 3, "until": time.time() + 60}))
        post()
        self.assertEqual(posts, [], "a paused Wall must not be called")
        pause.write_text(json.dumps({"fails": 3, "until": time.time() - 1}))
        done = post()
        self.assertEqual(len(posts), 1, done.stderr)
        self.assertFalse(pause.exists(), "a post that works ends the pause")


def one_line_failure(test, run, *words):
    """A failed script run: exit status 1, stderr is exactly one FAIL line holding the words, and no traceback."""
    test.assertEqual(run.returncode, 1, run.stdout[-300:] + run.stderr[-300:])
    lines = [l for l in run.stderr.splitlines() if l.strip()]
    test.assertEqual(len(lines), 1, lines)
    test.assertTrue(lines[0].startswith("FAIL: "), lines[0])
    for word in words:
        test.assertIn(word, lines[0])
    test.assertNotIn("Traceback", run.stdout + run.stderr)


class OddPath(unittest.TestCase):
    """(b) The kit lives under a path with a space and a letter that is not ASCII."""

    def test_the_whole_flow_works_and_posts(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = kitcopy.make_kit(wall_url=url, name="my kit \u00e9\u00fc ")
        self.addCleanup(shutil.rmtree, kit, True)
        self.assertIn(" ", str(kit))
        seconds, runs = flow(kit)
        for run in runs:
            self.assertEqual(run.returncode, 0, run.stderr[-500:])
            self.assertNotIn("Traceback", run.stdout + run.stderr)
        self.assertTrue((kit / "out" / "chat" / "model.safetensors").is_file())
        self.assertIn("/api/sample", [p["path"] for p in posts])
        self.assertFalse(kitcopy.processes_of(kit))

    def test_setup_check_and_join_work(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = kitcopy.make_kit(name="my kit \u00e9\u00fc ")
        self.addCleanup(shutil.rmtree, kit, True)
        joined = kitcopy.run_script(kit, "join.sh", "ada", url)
        self.assertEqual(joined.returncode, 0, joined.stderr[-400:])
        self.assertIn("WALL_NAME=ada", (kit / "out" / "wall.env").read_text())


class OddNames(unittest.TestCase):
    """(c) join.sh keeps what is stored and sent safe and short, whatever the name holds."""

    NAMES = {
        "quotes": "a\"b'c`d$(touch pwned)",
        "newline": "line1\nWALL_URL=http://evil.example",
        "long": "x" * 300,
        "emoji": "ada\U0001F600\U0001F680",
        "all": "q\"'\n" + "y" * 300 + "\U0001F600",
    }

    def setUp(self):
        self.server, self.posts, self.url = stub_wall.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)

    def test_each_name_is_cleaned_capped_and_stored_on_three_lines(self):
        for label, name in self.NAMES.items():
            with self.subTest(label):
                del self.posts[:]
                (self.kit / "out" / "wall.env").unlink(missing_ok=True)  # join.sh refuses to join twice (9 Dec 2026)
                run = kitcopy.run_script(self.kit, "join.sh", name, self.url)
                self.assertEqual(run.returncode, 0, run.stderr[-300:])
                sent = self.posts[0]["body"]["name"]
                self.assertRegex(sent, r"^[A-Za-z0-9_.-]{1,32}$")
                lines = (self.kit / "out" / "wall.env").read_text().splitlines()
                self.assertEqual(len(lines), 3, lines)
                self.assertEqual(lines[2], "WALL_NAME=" + sent)
                self.assertTrue(lines[0].startswith("WALL_URL=http://127.0.0.1"))
                self.assertFalse((self.kit / "pwned").exists())
                self.assertNotIn("evil.example", run.stdout)

    def test_a_name_with_no_letter_or_digit_is_refused(self):
        for name in ("\U0001F600\U0001F680", "\"'\n", "..", "___"):
            with self.subTest(name):
                run = kitcopy.run_script(self.kit, "join.sh", name, self.url)
                one_line_failure(self, run, "letter or digit")
        self.assertEqual(self.posts, [], "nothing is sent for a refused name")
        self.assertFalse((self.kit / "out" / "wall.env").exists())

    def test_the_name_of_the_model_is_safe_too(self):
        run = kitcopy.run_script(self.kit, "1-chat-train.sh", "--name", "ada\"'\n" + "z" * 300, timeout=300, **TRAIN)
        self.assertNotIn("Traceback", run.stderr)


class TwoRunsAtOnce(unittest.TestCase):
    """(d) A second run in the same folder refuses with one line and leaves the first alone."""

    def setUp(self):
        self.kit = kitcopy.make_kit()
        self.addCleanup(kitcopy.kill_all, self.kit)
        self.addCleanup(shutil.rmtree, self.kit, True)

    def reap(self, proc):
        """End a run that a test left going, and close its pipe, so that nothing outlives the test."""
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()

    def first(self, script="1-chat-train.sh", **extra):
        env = dict(TRAIN, STUB_RUN_SECONDS="30")
        env.update(extra)
        proc = kitcopy.start_script(self.kit, script, "--name", "ada", **env)
        self.addCleanup(self.reap, proc)
        self.assertTrue(kitcopy.wait_for(lambda: kitcopy.has(self.kit, "ferrotensor", "pretrain")))
        return proc

    def test_the_second_train_refuses_with_one_clear_line(self):
        first = self.first()
        second = kitcopy.run_script(self.kit, "1-chat-train.sh", "--name", "bob", "--out", "out/other", timeout=20)
        one_line_failure(self, second, "already running", "./1-chat-train.sh")
        self.assertIsNone(first.poll(), "the first run must go on")
        self.assertTrue(kitcopy.has(self.kit, "ferrotensor", "pretrain"))
        first.send_signal(signal.SIGTERM)
        first.wait(timeout=10)
        first.stderr.close()

    def test_another_script_is_refused_too(self):
        self.first()
        run = kitcopy.run_script(self.kit, "2-style-train.sh", timeout=20)
        one_line_failure(self, run, "already running")

    def test_the_lock_is_gone_after_a_normal_end_and_after_a_stop(self):
        run = kitcopy.run_script(self.kit, "1-chat-train.sh", "--name", "ada", timeout=300, **TRAIN)
        self.assertEqual(run.returncode, 0, run.stderr[-300:])
        self.assertFalse((self.kit / "out" / ".run.lock").exists())
        shutil.rmtree(self.kit / "out" / "chat")  # training never overwrites a model
        first = self.first()
        first.send_signal(signal.SIGINT)
        first.wait(timeout=10)
        first.stderr.close()
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_a_lock_left_by_a_killed_run_does_not_block(self):
        first = self.first()
        os.killpg(first.pid, signal.SIGKILL)  # nothing can clean up after this
        first.wait(timeout=10)
        first.stderr.close()
        self.assertTrue((self.kit / "out" / ".run.lock").exists())
        kitcopy.kill_all(self.kit)
        shutil.rmtree(self.kit / "out" / "chat", ignore_errors=True)  # a killed run leaves a part-made model, and training never overwrites one
        run = kitcopy.run_script(self.kit, "1-chat-train.sh", "--name", "ada", timeout=300, **TRAIN)
        self.assertEqual(run.returncode, 0, run.stderr[-300:])


class FolderCannotBeWritten(unittest.TestCase):
    """(e) out/ is read-only or full."""

    def setUp(self):
        if os.geteuid() == 0:
            self.skipTest("root can write to a read-only folder")
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)
        os.chmod(self.kit / "out", 0o555)
        self.addCleanup(os.chmod, self.kit / "out", 0o755)

    def test_every_script_names_the_problem_in_one_line(self):
        for script in ("1-chat-train.sh", "2-style-train.sh", "join.sh"):
            with self.subTest(script):
                args = ("ada", "http://127.0.0.1:9") if script == "join.sh" else ("--name", "ada") if script == "1-chat-train.sh" else ()
                run = kitcopy.run_script(self.kit, script, *args, timeout=30)
                one_line_failure(self, run, "out", "read-only or the disk is full")

    def test_a_missing_out_in_a_read_only_kit_folder_is_named_too(self):
        shutil.rmtree(self.kit / "out", ignore_errors=True)
        os.chmod(self.kit, 0o555)
        self.addCleanup(os.chmod, self.kit, 0o755)
        run = kitcopy.run_script(self.kit, "1-chat-train.sh", "--name", "ada", timeout=30)
        one_line_failure(self, run, "out")


class WithoutTheBinary(unittest.TestCase):
    """(f) A script run before ./setup.sh has put the binary in place."""

    def test_train_without_the_binary_names_setup(self):
        kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, kit, True)
        os.unlink(kit / "bin" / "ferrotensor")
        run = kitcopy.run_script(kit, "1-chat-train.sh", "--name", "ada", PATH="/usr/bin:/bin", **TRAIN)
        one_line_failure(self, run, "./setup.sh")


if __name__ == "__main__":
    unittest.main()
