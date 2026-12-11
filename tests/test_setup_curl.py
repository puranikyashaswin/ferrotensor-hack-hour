"""The curl calls of setup.sh (the release file and its .sha256) get the download limits of the kit:
10 s to connect, and a stop after 30 s under 50 KB/s. When the download stops, setup says so in one clear line with the
offline/ hint. A shim `curl` stands in for the real one: it records its arguments, fetches nothing and never touches a
network. Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402

SHIM = """#!/bin/bash
echo "$*" >> "$SHIM_LOG"
exit 28
"""
LIMITS = ("--connect-timeout 10", "--speed-limit 50000", "--speed-time 30")
SUPPORTED = (platform.system(), platform.machine()) in (("Darwin", "arm64"), ("Linux", "x86_64"))


class SetupCurl(unittest.TestCase):
    @unittest.skipUnless(SUPPORTED, "no prebuilt release file for this machine")
    def test_the_release_file_is_limited_and_fails_in_one_clear_line(self):
        kit = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, kit, True)
        (kit / "bin" / "ferrotensor").unlink()
        shim = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, shim, True)
        (shim / "curl").write_text(SHIM)
        (shim / "curl").chmod(0o755)
        log = shim / "log"
        env = kitcopy.run_env(kit, SHIM_LOG=str(log))
        env["PATH"] = str(shim) + os.pathsep + env["PATH"]
        done = subprocess.run(["bash", "setup.sh"], cwd=kit, env=env, capture_output=True, text=True, timeout=120)
        calls = log.read_text().splitlines()
        self.assertTrue(any("releases/download" in c for c in calls), calls)
        for call in calls:
            for flag in LIMITS:
                self.assertIn(flag, call)
        fails = [l for l in (done.stdout + done.stderr).splitlines() if l.startswith("FAIL")]
        self.assertEqual(len(fails), 1, fails)
        self.assertIn("offline/README.md", fails[0])
        self.assertIn("Wi-Fi", fails[0])


if __name__ == "__main__":
    unittest.main()
