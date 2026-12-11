"""AGENTS.md at the kit's root: short, every command it names exists in the kit and can run, and it keeps its fixed words.
Run with the others: python3 -I -m unittest discover -s tests (from the kit folder).
"""

import os
import re
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
TEXT = (KIT / "AGENTS.md").read_text(encoding="utf-8")
LINES = TEXT.splitlines()
COMMAND = re.compile(r"\./[A-Za-z0-9_./-]+\.sh")
PATH = re.compile(r"`((?:chat|data|offline|out|bin)/[A-Za-z0-9_./-]+)`")
# A file that the text names only "if it exists" may be missing; when it is there it must still be runnable.
IF_EXISTS = re.compile(r"\bif the file `[^`]+` exists\b", re.IGNORECASE)


class AgentsMd(unittest.TestCase):
    def test_under_70_lines(self):
        self.assertLess(len(LINES), 70)

    def test_every_command_exists_and_is_executable(self):
        found = 0
        for number, line in enumerate(LINES, 1):
            optional = bool(IF_EXISTS.search(line))
            for name in COMMAND.findall(line):
                found += 1
                path = KIT / name[2:]
                if optional and not path.exists():
                    continue
                self.assertTrue(path.is_file(), f"line {number}: {name} is not in the kit")
                self.assertTrue(os.access(path, os.X_OK), f"line {number}: {name} is not executable")
        self.assertGreaterEqual(found, 5)

    def test_the_steps_use_the_commands_in_order(self):
        order = ["./setup.sh", "./setup.sh --check", "./1-chat-train.sh --name", "./1-chat-talk.sh", "./2-style-train.sh"]
        at = [TEXT.find(item) for item in order]
        self.assertTrue(all(i >= 0 for i in at), at)
        self.assertEqual(at, sorted(at))

    def test_files_it_names_in_the_kit_exist(self):
        for name in PATH.findall(TEXT):
            if name.startswith(("out/", "bin/")):
                continue  # made by the scripts
            self.assertTrue((KIT / name).exists(), f"{name} is not in the kit")

    def test_the_message_to_the_user_is_there_word_for_word(self):
        self.assertIn("The model is trained. To chat with it, run this in your own terminal: cd FOLDER && ./1-chat-talk.sh", TEXT)
        self.assertIn("Run it yourself: the chat takes the whole screen.", TEXT)

    def test_the_never_list_and_the_screen_rule(self):
        for word in ("Install anything", "Change a system setting", "Run `./1-chat-talk.sh`", "Post or upload", "Edit the kit's files"):
            self.assertIn(word, TEXT)
        self.assertIn("Do not join by default", TEXT)
        self.assertIn("Do not stop to ask questions before training", TEXT)

    def test_the_one_line_in_the_readme(self):
        readme = (KIT / "README.md").read_text(encoding="utf-8")
        found = re.findall(r"`(Get the kit from https://github.com/puranikyashaswin/ferrotensor-hack-hour[^`]*)`", readme)
        self.assertEqual(len(found), 1)
        self.assertLessEqual(len(found[0].split()), 40)
        for word in ("AGENTS.md", "follow", "Stop when the model is trained", "command that opens the chat"):
            self.assertIn(word, found[0])

    def test_house_style(self):
        self.assertNotIn("—", TEXT)
        self.assertNotIn("–", TEXT)
        self.assertNotIn("CUDA", TEXT)


if __name__ == "__main__":
    unittest.main()
