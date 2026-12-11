"""No process is left behind: whatever ends a script, the helpers and the binary calls it started end too.

Run with the others: python3 -I -m unittest discover -s tests -v (from the kit folder).
The scripts run with the stub binary and a stub Wall on 127.0.0.1. Each test starts a script, waits until its helpers are
running, ends the script in one way, and then looks 3 s later for any process whose command line holds the test kit's path.
"""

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

from kitcopy import has, processes_of, start_script, wait_for  # noqa: E402

KIT = TESTS.parent


class NoProcessLeftBehind(unittest.TestCase):
    def setUp(self):
        self.server, self.posts, self.url = stub_wall.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.kit = kitcopy.make_kit(self.url)
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.addCleanup(kitcopy.kill_all, self.kit)

    def assert_nothing_left(self, wait=3.0):
        time.sleep(wait)
        left = processes_of(self.kit)
        self.assertEqual(left, [], "processes of the run are still alive: %s" % left)

    def pretrain(self, **extra):
        env = dict(STEPS="200", PRETRAIN_ARGS="--save-every 50", CHAT_DATA_ARGS="--rows 1500 --val-rows 100", STUB_RUN_SECONDS="30", **extra)
        script = start_script(self.kit, "1-chat-train.sh", "--name", "ada", **env)
        self.addCleanup(lambda: script.poll() is None and script.kill())
        return script

    def end(self, script, number, expected_code):
        script.send_signal(number)
        try:
            script.wait(timeout=10)
        except subprocess.TimeoutExpired:
            script.kill()
            self.fail("the script did not end after the signal")
        err = script.stderr.read()
        script.stderr.close()
        self.assertEqual(script.returncode, expected_code)
        self.assertNotIn("Traceback", err)

    def running_helpers(self):
        return has(self.kit, "kit.py", "feed") and has(self.kit, "kit.py", "live") and has(self.kit, "ferrotensor", "pretrain")

    def test_ctrl_c_during_pretraining(self):
        script = self.pretrain()
        self.assertTrue(wait_for(self.running_helpers), "the feed, the watcher and the binary should be running")
        self.end(script, signal.SIGINT, 130)
        self.assert_nothing_left()

    def test_a_kill_during_pretraining(self):
        script = self.pretrain()
        self.assertTrue(wait_for(self.running_helpers))
        self.end(script, signal.SIGTERM, 143)
        self.assert_nothing_left()

    def test_the_terminal_closing_during_pretraining(self):
        script = self.pretrain()
        self.assertTrue(wait_for(self.running_helpers))
        self.end(script, signal.SIGHUP, 129)
        self.assert_nothing_left()

    def test_a_kill_while_the_watcher_waits_for_a_chat_call(self):
        script = self.pretrain(STUB_CHAT_SECONDS="40")
        self.assertTrue(wait_for(lambda: has(self.kit, "ferrotensor", "chat")), "a chat call should be running")
        self.end(script, signal.SIGTERM, 143)
        self.assert_nothing_left()

    def test_a_failing_binary_leaves_nothing(self):
        script = start_script(self.kit, "1-chat-train.sh", "--name", "ada", STEPS="200", PRETRAIN_ARGS="--save-every 50",
                              CHAT_DATA_ARGS="--rows 1500 --val-rows 100", STUB_FAIL="pretrain", STUB_RUN_SECONDS="1.5")
        self.assertTrue(wait_for(self.running_helpers))
        script.wait(timeout=20)
        self.assertEqual(script.returncode, 1)
        self.assertIn("pretrain failed", script.stderr.read())
        script.stderr.close()
        self.assert_nothing_left()

    def test_a_normal_run_leaves_nothing(self):
        script = start_script(self.kit, "1-chat-train.sh", "--name", "ada", STEPS="200", PRETRAIN_ARGS="--save-every 50",
                              CHAT_DATA_ARGS="--rows 1500 --val-rows 100", STUB_RUN_SECONDS="0.5")
        script.wait(timeout=60)
        script.stderr.close()
        self.assertEqual(script.returncode, 0)
        self.assert_nothing_left()

    def test_a_kill_that_cannot_be_caught_still_ends_the_helpers(self):
        # SIGKILL cannot be trapped: the helpers notice that their script is gone (the parent check) and leave on their own.
        script = self.pretrain(STUB_CHAT_SECONDS="40")
        self.assertTrue(wait_for(lambda: has(self.kit, "kit.py", "live") and has(self.kit, "ferrotensor", "chat")))
        pretrain_pids = [pid for pid, cmd in processes_of(self.kit) if "ferrotensor" in cmd and "pretrain" in cmd]
        script.kill()
        script.wait(timeout=5)
        script.stderr.close()
        time.sleep(3)
        left = [(pid, cmd) for pid, cmd in processes_of(self.kit) if pid not in pretrain_pids]
        for pid in pretrain_pids:  # the binary itself is not a helper; it ends at the end of its run, and is stopped here
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self.assertEqual(left, [], "helpers outlived a script that was killed: %s" % left)


if __name__ == "__main__":
    unittest.main()
