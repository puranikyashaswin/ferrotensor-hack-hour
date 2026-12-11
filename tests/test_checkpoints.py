"""A checkpoint that lands while a text is being made must still get its own text under its own step (kit.py cmd_live). Run with the others: python3 -I -m unittest discover -s tests (from the kit folder). 127.0.0.1 only.
"""

import json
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
import stub_ferrotensor  # noqa: E402
import stub_wall  # noqa: E402

def save_checkpoint(out, step):
    """What pretrain does: replace the weights by a rename, then name the step in training_state.json."""
    stub_ferrotensor.write_model(out / "trained_weights.safetensors", step, trained=True)
    (out / "training_state.json").write_text(json.dumps({"step": step, "total_steps": 400}))


def wait_for(test, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


class LiveWatcher(unittest.TestCase):
    def test_a_checkpoint_saved_during_a_chat_call_is_posted_under_its_own_step(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = kitcopy.make_kit(wall_url=url)
        self.addCleanup(shutil.rmtree, kit, True)
        out = kit / "out" / "pretrain"
        (out / "init").mkdir(parents=True)
        (out / "init" / "config.json").write_text("{}")
        (out / "init" / "tokenizer.json").write_text('{"added_tokens": ["<|im_start|>", "<|im_end|>"]}')
        stub_ferrotensor.write_model(out / "init" / "model.safetensors", 0, trained=False)
        log = kit / "calls.log"
        env = kitcopy.run_env(kit, STUB_LOG=str(log), STUB_CHAT_SECONDS="1.0")
        proc = subprocess.Popen(["python3", "-I", "kit.py", "live", str(out), str(kit / "bin" / "ferrotensor"),
                                 str(kit / "out" / "chat-live"), "400", "hi"], cwd=kit, env=env,
                                stderr=(kit / "live.stderr").open("w"))   # kept: a failure below prints it
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.terminate)

        def why():
            """What the watcher said and which calls it made, for the message of a failed assertion."""
            parts = [(kit / name).read_text()[-400:] for name in ("live.stderr", "calls.log") if (kit / name).exists()]
            return " | ".join(parts) + " | watcher exit: %s" % proc.poll()

        def steps():
            return sorted(p["body"]["step"] for p in posts if p["path"] == "/api/sample")

        def live_calls():
            try:
                return sum("chat-live" in line for line in log.read_text().splitlines())
            except OSError:
                return 0

        self.assertTrue(wait_for(lambda: steps() == [0], 30), "%s %s" % (steps(), why()))
        save_checkpoint(out, 100)
        self.assertTrue(wait_for(lambda: live_calls() == 1, 30))  # the text of step 100 is being made
        save_checkpoint(out, 200)  # the next checkpoint lands during that chat call
        self.assertTrue(wait_for(lambda: steps() == [0, 100, 200], 30), "steps posted: %s" % steps())


if __name__ == "__main__":
    unittest.main()
