"""The text of step 0 is retried on the next polls until one chat call succeeds or the run ends (kit.py cmd_live).
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder). 127.0.0.1 only.
"""

import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_ferrotensor  # noqa: E402
import stub_wall  # noqa: E402
from test_checkpoints import wait_for  # noqa: E402


def init_folder(out):
    (out / "init").mkdir(parents=True)
    (out / "init" / "config.json").write_text("{}")
    (out / "init" / "tokenizer.json").write_text('{"added_tokens": ["<|im_start|>", "<|im_end|>"]}')
    stub_ferrotensor.write_model(out / "init" / "model.safetensors", 0, trained=False)


class LiveStep0(unittest.TestCase):
    def watch(self, **extra):
        server, self.posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.kit = kitcopy.make_kit(wall_url=url)
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.out = self.kit / "out" / "pretrain"
        init_folder(self.out)
        self.log = self.kit / "calls.log"
        env = kitcopy.run_env(self.kit, STUB_LOG=str(self.log), **extra)
        proc = subprocess.Popen(["python3", "-I", "kit.py", "live", str(self.out), str(self.kit / "bin" / "ferrotensor"),
                                 str(self.kit / "out" / "chat-live"), "400", "hi"], cwd=self.kit, env=env,
                                stderr=subprocess.DEVNULL)
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.terminate)

    def steps(self):
        return sorted(p["body"]["step"] for p in self.posts if p["path"] == "/api/sample")

    def chat_calls(self):
        try:
            return sum("chat" in line for line in self.log.read_text().splitlines())
        except OSError:
            return 0

    def test_a_failed_first_chat_call_is_tried_again_and_the_text_is_posted(self):
        self.watch(STUB_CHAT_FAIL_ONCE=str(Path(tempfile.mkdtemp()) / "marker"))
        self.assertTrue(wait_for(lambda: self.steps() == [0], 30), "steps posted: %s" % self.steps())
        self.assertEqual(self.chat_calls(), 2)

    def test_a_chat_call_that_keeps_failing_is_tried_again_but_not_in_a_tight_loop(self):
        self.watch(STUB_CHAT_FAIL="1")
        self.assertTrue(wait_for(lambda: self.chat_calls() >= 2, 20), "calls: %d" % self.chat_calls())
        threading.Event().wait(3.0)
        self.assertLessEqual(self.chat_calls(), 6, "a failing chat call must not be called in a tight loop")
        self.assertEqual(self.steps(), [])


if __name__ == "__main__":
    unittest.main()
