"""./join.sh when out/wall.env already exists: the same Wall URL says so and exits 0 with no request; another URL asks the guest
to delete out/wall.env first and exits 1. A guest who joined on the web page and pasted its command has the same file.
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder). 127.0.0.1 only.
"""

import shutil
import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
import stub_wall  # noqa: E402


class JoinTwice(unittest.TestCase):
    def setUp(self):
        self.server, self.posts, self.url = stub_wall.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.kit = kitcopy.make_kit(wall_url=self.url)   # out/wall.env: WALL_NAME=tester, as a pasted page command writes it
        self.addCleanup(shutil.rmtree, self.kit, True)
        self.env = self.kit / "out" / "wall.env"

    def test_the_same_url_says_already_joined_and_sends_nothing(self):
        before = self.env.read_text()
        run = kitcopy.run_script(self.kit, "join.sh", "ada", self.url)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), "already joined as tester on %s. To join again under a new name, delete out/wall.env first." % self.url)
        self.assertEqual(self.posts, [])
        self.assertEqual(self.env.read_text(), before)

    def test_a_trailing_slash_is_the_same_url(self):
        run = kitcopy.run_script(self.kit, "join.sh", "ada", self.url + "/")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("already joined as tester", run.stdout)
        self.assertEqual(self.posts, [])

    def test_another_url_asks_to_delete_the_file_and_exits_1(self):
        before = self.env.read_text()
        run = kitcopy.run_script(self.kit, "join.sh", "ada", "http://127.0.0.1:9")
        self.assertEqual(run.returncode, 1, run.stdout)
        lines = [l for l in run.stderr.splitlines() if l.strip()]
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].startswith("FAIL: "), lines[0])
        self.assertIn("tester", lines[0])
        self.assertIn(self.url, lines[0])
        self.assertIn("http://127.0.0.1:9", lines[0])
        self.assertIn("delete out/wall.env first", lines[0])
        self.assertEqual(self.posts, [])
        self.assertEqual(self.env.read_text(), before)

    def test_after_deleting_the_file_joining_works_again(self):
        self.env.unlink()
        run = kitcopy.run_script(self.kit, "join.sh", "ada", self.url)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([p["path"] for p in self.posts], ["/api/join"])
        self.assertIn("WALL_NAME=ada", self.env.read_text())

    def test_a_file_with_no_url_is_not_overwritten(self):
        self.env.write_text("WALL_NAME=tester\n")
        run = kitcopy.run_script(self.kit, "join.sh", "ada", self.url)
        self.assertEqual(run.returncode, 1, run.stdout)
        self.assertIn("delete out/wall.env first", run.stderr)
        self.assertEqual(self.posts, [])


if __name__ == "__main__":
    unittest.main()
