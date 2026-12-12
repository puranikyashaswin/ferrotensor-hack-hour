"""./setup.sh --check for the chat kit: one pass, no download, one line of what to do for each failure.

Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
The stub binary answers `--version` and `info --check --json`. Stand-ins on PATH make an old python3 and a small disk:
a python3 that says 3.7 and a df that reports free space. A curl, hf and wget only note their call.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
from kitcopy import snapshot  # noqa: E402


class CheckV3(unittest.TestCase):
    def setUp(self):
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.shims = Path(tempfile.mkdtemp(prefix="shims"))
        self.addCleanup(shutil.rmtree, self.shims, True)
        self.calls = self.shims / "calls.log"
        for name in ("curl", "hf", "huggingface-cli", "wget"):
            shim = self.shims / name
            shim.write_text('#!/bin/sh\necho "%s $*" >> "%s"\nexit 1\n' % (name, self.calls))
            shim.chmod(0o755)
        # No model and no corpus: the chat kit trains from nothing and needs neither.
        shutil.rmtree(self.kit / "offline", True)

    def check(self, shims=(), **extra):
        path = os.pathsep.join([str(self.shims), str(Path(sys.executable).parent), "/usr/bin", "/bin"])
        return kitcopy.run_script(self.kit, "setup.sh", "--check", PATH=path, **extra)

    def shim(self, name, text):
        path = self.shims / name
        path.write_text(text)
        path.chmod(0o755)

    def line(self, done, word):
        found = [l for l in done.stdout.splitlines() if l.strip() and l.split(None, 1)[-1].startswith(word)]
        self.assertEqual(len(found), 1, "one line for %s in:\n%s" % (word, done.stdout))
        return found[0]

    def test_a_good_laptop_passes_with_one_line_per_thing_and_asks_for_no_model(self):
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for word in ("python:", "binary:", "gpu:", "disk:", "lock:"):
            self.assertTrue(self.line(done, word).startswith("PASS"), self.line(done, word))
        self.assertIn("kernel checks passed", self.line(done, "gpu:"))
        self.assertIn("CHECK PASS: ./1-chat-train.sh and ./2-style-train.sh", done.stdout)
        self.assertNotIn("model:", done.stdout)
        self.assertNotIn("270", done.stdout)
        self.assertNotIn("corpus", done.stdout)
        self.assertEqual(done.stderr, "")
        self.assertFalse(self.calls.exists(), "the check called a network tool")

    def test_it_runs_the_self_check_live_and_changes_nothing_in_the_folder(self):
        before = snapshot(self.kit)
        log = self.shims / "stub.log"
        done = self.check(STUB_LOG=str(log))
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(snapshot(self.kit), before)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertIn(["info", "--check", "--json"], calls)
        self.assertEqual(sorted(p.name for p in (self.kit / "out").iterdir()), ["info.json"], "only what make_kit put there")

    def test_a_failed_self_check_names_the_fix(self):
        bad = self.shims / "no-gpu.json"
        bad.write_text('{"adapters": [], "checks": []}')
        done = self.check(STUB_INFO_FILE=str(bad))
        self.assertEqual(done.returncode, 1)
        line = self.line(done, "gpu:")
        self.assertTrue(line.startswith("MISSING"), line)
        self.assertIn("sit with a neighbour", line)
        self.assertIn("CHECK FAIL: 1 thing(s) missing", done.stdout)

    def test_a_binary_that_does_not_run_and_no_binary(self):
        (self.kit / "bin" / "ferrotensor").unlink()
        (self.kit / "bin" / "ferrotensor").write_text("#!/bin/sh\nexit 1\n")
        (self.kit / "bin" / "ferrotensor").chmod(0o755)
        done = self.check()
        self.assertEqual(done.returncode, 1)
        self.assertTrue(self.line(done, "binary:").startswith("MISSING"))
        self.assertIn("gpu: not checked", done.stdout)
        (self.kit / "bin" / "ferrotensor").unlink()
        done = self.check()
        self.assertEqual(done.returncode, 1)
        self.assertIn("no ferrotensor binary", self.line(done, "binary:"))
        self.assertIn("Fix: ./setup.sh.", self.line(done, "binary:"))

    def test_python_below_3_8_says_what_to_do(self):
        real = sys.executable
        self.shim("python3", '#!/bin/sh\ncase "$*" in\n  *version_info*) exit 1 ;;\n  --version) echo "Python 3.7.9" ;;\n  *) exec "%s" "$@" ;;\nesac\n' % real)
        done = self.check()
        self.assertEqual(done.returncode, 1)
        line = self.line(done, "python:")
        self.assertTrue(line.startswith("MISSING"), line)
        self.assertIn("Python 3.7.9", line)
        self.assertIn("needs 3.8 or newer", line)
        self.assertIn("sit with a neighbour", line)

    def test_python_3_8_passes(self):
        real = sys.executable
        self.shim("python3", '#!/bin/sh\ncase "$*" in\n  *version_info*) exit 0 ;;\n  --version) echo "Python 3.8.0" ;;\n  *) exec "%s" "$@" ;;\nesac\n' % real)
        done = self.check()
        self.assertTrue(self.line(done, "python:").startswith("PASS"))
        self.assertIn("Python 3.8.0", self.line(done, "python:"))

    def test_too_little_free_disk_says_the_numbers_and_the_fix(self):
        self.shim("df", '#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\necho "/dev/x 1000000 700000 120000 86%% /"\n')
        done = self.check()
        self.assertEqual(done.returncode, 1)
        line = self.line(done, "disk:")
        self.assertTrue(line.startswith("MISSING"), line)
        self.assertIn("117 MB free", line)
        self.assertIn("400 MB", line)
        self.assertIn("sit with a neighbour", line)

    def test_exactly_enough_disk_passes_and_an_unreadable_df_fails_with_a_line(self):
        self.shim("df", '#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\necho "/dev/x 1000000 500000 409600 55%% /"\n')
        self.assertTrue(self.line(self.check(), "disk:").startswith("PASS"))
        self.shim("df", "#!/bin/sh\nexit 1\n")
        done = self.check()
        self.assertTrue(self.line(done, "disk:").startswith("MISSING"))
        self.assertIn("could not read the free space", self.line(done, "disk:"))

    def test_a_running_script_and_a_stale_lock_are_told_apart(self):
        lock = self.kit / "out" / ".run.lock"
        lock.mkdir(parents=True)
        sleeper = subprocess.Popen(["sleep", "30"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        (lock / "owner").write_text("%d ./1-chat-train.sh\n" % sleeper.pid)
        done = self.check()
        self.assertEqual(done.returncode, 1)
        line = self.line(done, "lock:")
        self.assertIn("./1-chat-train.sh is running in this folder (pid %d)" % sleeper.pid, line)
        self.assertIn("Ctrl-C", line)
        sleeper.kill()
        sleeper.wait()
        done = self.check()
        self.assertEqual(done.returncode, 1)
        line = self.line(done, "lock:")
        self.assertIn("left out/.run.lock behind", line)
        self.assertIn("rm -r out/.run.lock", line)
        self.assertTrue(lock.exists(), "the check only looks")

    def test_every_failure_is_its_own_line_and_each_names_what_to_do(self):
        self.shim("df", '#!/bin/sh\necho h\necho "/dev/x 1 1 1 1%% /"\n')
        bad = self.shims / "no-gpu.json"
        bad.write_text("{}")
        done = self.check(STUB_INFO_FILE=str(bad))
        self.assertEqual(done.returncode, 1)
        self.assertIn("CHECK FAIL: 2 thing(s) missing", done.stdout)
        for line in done.stdout.splitlines():
            if line.startswith("MISSING"):
                self.assertTrue("Fix:" in line, line)

    def test_a_wrong_flag_prints_the_usage(self):
        done = kitcopy.run_script(self.kit, "setup.sh", "--chek")
        self.assertEqual(done.returncode, 2)
        self.assertIn("usage: ./setup.sh [--check]", done.stderr)

    def test_no_word_cuda_and_no_network_tool_in_the_check(self):
        text = (self.kit / "setup.sh").read_text()
        body = text[text.index("run_check()"):text.index('if [ "$CHECK" = "1" ]')]
        self.assertNotIn("cuda", body.lower())
        for tool in ("curl", "wget", "hf "):
            self.assertNotIn(tool + " ", body.replace("\\$FERROTENSOR", ""))


if __name__ == "__main__":
    unittest.main()
