"""The full ./setup.sh runs the same chat-rows check as --check: SETUP PASS only when the program can train on chat rows.

Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
The stub binary is already in bin/, so nothing is downloaded. STUB_OLD makes its `pretrain --help` lack --loss-on, as in a
release before chat rows. FT_VERSION and STUB_VERSION are set together, so the test does not depend on the release number.
"""

import shutil
import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402

VERSION = "9.9.9"


class SetupFull(unittest.TestCase):
    def setUp(self):
        self.kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.kit, True)

    def setup(self, **extra):
        return kitcopy.run_script(self.kit, "setup.sh", FT_VERSION=VERSION, STUB_VERSION=VERSION, **extra)

    def test_a_program_that_trains_on_chat_rows_passes(self):
        done = self.setup()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("SETUP PASS", done.stdout)
        self.assertIn("Next: ./join.sh YOURNAME URL if the organisers gave you an address, then ./1-chat-train.sh", done.stdout)
        self.assertNotIn("FAIL", done.stdout)

    def test_a_program_without_chat_rows_fails_with_one_line_that_names_the_fix(self):
        done = self.setup(STUB_OLD="1")
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertNotIn("SETUP PASS", done.stdout)
        self.assertNotIn("Next: ./join.sh YOURNAME URL if the organisers gave you an address, then ./1-chat-train.sh", done.stdout)
        fails = [l for l in done.stdout.splitlines() if l.startswith("FAIL")]
        self.assertEqual(len(fails), 1, fails)
        self.assertIn("--loss-on", fails[0])
        self.assertIn("Fix:", fails[0])
        self.assertIn("organiser", fails[0])
        self.assertIn("SETUP FAIL", done.stdout)

    def test_the_check_and_the_full_setup_agree(self):
        for env in ({}, {"STUB_OLD": "1"}):
            full = self.setup(**env)
            check = kitcopy.run_script(self.kit, "setup.sh", "--check", FT_VERSION=VERSION, STUB_VERSION=VERSION, **env)
            self.assertEqual(full.returncode, check.returncode, (env, full.stdout, check.stdout))


if __name__ == "__main__":
    unittest.main()
