"""./1-chat-rescue.sh: a step 1 model that lies on a stick is installed as out/chat in another kit, and step 2 then runs.
The stub binary refuses a resume whose saved model_path is another folder, as the real one does (checked on the box:
`checkpoint model_path ... != requested ...`), so these tests see the fault and the fix. No GPU, no network.
Run with the others: python3 -I -m unittest discover -s tests, or only this file with -p test_rescue.py.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
sys.path.insert(0, str(TESTS))
import kitcopy  # noqa: E402
from test_chat_steps import SMALL, StepCase, calls_of  # noqa: E402
from test_style_steps import HIN, pretty  # noqa: E402

STATE_FILES = ("training_state.json", "trained_weights.safetensors.state.json")
KEPT = ("config.json", "tokenizer.json", "model.safetensors", "trained_weights.safetensors",
        "trained_weights.safetensors.state.json", "trained_weights.safetensors.state.safetensors", "training_state.json",
        "metrics.jsonl", "init/config.json", "init/tokenizer.json", "init/model.safetensors")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(folder):
    """{relative path: sha256} of every file under folder."""
    return {str(p.relative_to(folder)): digest(p) for p in sorted(Path(folder).rglob("*")) if p.is_file()}


class RescueCase(StepCase):
    def setUp(self):
        super().setUp()
        self.stick = Path(tempfile.mkdtemp(prefix="stick"))
        self.addCleanup(shutil.rmtree, self.stick, True)
        self.other = kitcopy.make_kit()
        self.addCleanup(shutil.rmtree, self.other, True)
        self.other_log = self.other / "calls.log"

    def run_in(self, kit, script, *args, **extra):
        return kitcopy.run_script(kit, script, *args, STUB_LOG=str(kit / "calls.log"), **extra)

    def step1(self):
        run = self.train()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])

    def make(self, *args, folder=None):
        return self.run_in(self.kit, "1-chat-rescue.sh", "--make", str(folder or self.stick / "rescue"), *args)

    def install(self, *args, folder=None, kit=None):
        return self.run_in(kit or self.other, "1-chat-rescue.sh", str(folder or self.stick / "rescue"), *args)

    def made(self):
        self.step1()
        run = self.make()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        return self.stick / "rescue"


class Maker(RescueCase):
    def test_it_keeps_what_step_2_needs_leaves_out_what_step_2_makes_again_and_prints_the_size(self):
        rescue = self.made()
        for name in KEPT:
            self.assertTrue((rescue / name).is_file(), name)
        for name in ("tokens.bin", "loss_mask.bin"):
            self.assertFalse((rescue / name).exists(), name)
        run = self.make(folder=self.stick / "second")
        self.assertRegex(run.stdout, r"Rescue folder .*second: \d+ MB, from ")
        self.assertEqual(tree(rescue), tree(self.stick / "second"))
        self.assertFalse((self.kit / "out" / ".run.lock").exists())

    def test_it_never_overwrites_a_folder(self):
        rescue = self.made()
        before = tree(rescue)
        run = self.make()
        self.refused(run, "already exists", "never overwrites")
        self.assertEqual(tree(rescue), before)

    def test_after_step_2_it_takes_the_kept_step_1_model(self):
        self.step1()
        (self.kit / "me.json").write_text(pretty(HIN), encoding="utf-8")
        run = self.run_in(self.kit, "2-style-train.sh", CHAT_DATA_ARGS=SMALL)
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertTrue((self.kit / "out" / "chat" / "style-card.json").exists())
        run = self.make()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertIn("chat.step1", run.stdout)
        self.assertFalse((self.stick / "rescue" / "style-card.json").exists())

    def test_it_refuses_a_styled_model_a_missing_model_and_an_incomplete_one(self):
        self.refused(self.make(), "no finished step 1 model")
        self.step1()
        styled = self.kit / "out" / "styled"
        shutil.copytree(self.kit / "out" / "chat", styled)
        (styled / "style-card.json").write_text("{}")
        self.refused(self.make("--from", str(styled)), "trained by step 2", ".step1")
        broken = self.kit / "out" / "broken"
        shutil.copytree(self.kit / "out" / "chat", broken)
        (broken / "trained_weights.safetensors.state.json").unlink()
        self.refused(self.make("--from", str(broken)), "not a finished step 1 model", "trained_weights.safetensors.state.json")
        self.assertFalse((self.stick / "rescue").exists())
        self.assertFalse((self.stick / "rescue.part").exists())

    def test_it_needs_a_folder_and_knows_its_options(self):
        self.refused(self.run_in(self.kit, "1-chat-rescue.sh"), "give the folder")
        self.refused(self.run_in(self.kit, "1-chat-rescue.sh", "--bogus"), "unknown option")
        self.refused(self.run_in(self.kit, "1-chat-rescue.sh", "a", "b"), "one folder")
        self.refused(self.run_in(self.kit, "1-chat-rescue.sh", "--make", "x", "--replace"), "--replace belongs to the install")
        self.refused(self.run_in(self.kit, "1-chat-rescue.sh", "x", "--from", "y"), "--from belongs to --make")
        helped = self.run_in(self.kit, "1-chat-rescue.sh", "--help")
        self.assertEqual(helped.returncode, 0)
        self.assertIn("usage: ./1-chat-rescue.sh", helped.stdout)


class Install(RescueCase):
    def test_it_installs_the_model_so_that_talk_and_step_2_work_in_another_folder(self):
        rescue = self.made()
        stick_before = tree(rescue)
        run = self.install()
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertIn("Installed the model", run.stdout)
        out = self.other / "out" / "chat"
        for name in KEPT:
            self.assertTrue((out / name).is_file(), name)
        for name in STATE_FILES:
            saved = json.loads((out / name).read_text())
            saved = saved.get("training_state", saved)
            self.assertEqual(saved["model_path"], str(out / "init"), name)
        # The weights and the optimizer state are copied byte for byte.
        for name in ("model.safetensors", "trained_weights.safetensors", "trained_weights.safetensors.state.safetensors",
                     "init/model.safetensors", "tokenizer.json", "metrics.jsonl"):
            self.assertEqual(digest(out / name), digest(rescue / name), name)
        self.assertEqual(tree(rescue), stick_before, "the stick must stay as it was")
        self.assertFalse((self.other / "out" / "chat.part").exists())
        self.assertFalse((self.other / "out" / ".run.lock").exists())
        self.assertFalse(self.other_log.exists(), "the rescue must not call the binary")
        talk = subprocess.run([str(self.other / "1-chat-talk.sh"), "--plain"], cwd=self.other, input="hi\n", capture_output=True,
                              text=True, env=kitcopy.run_env(self.other, STUB_LOG=str(self.other_log)), timeout=60)
        self.assertEqual(talk.returncode, 0, talk.stderr[-400:])
        (self.other / "me.json").write_text(pretty(HIN), encoding="utf-8")
        style = self.run_in(self.other, "2-style-train.sh", CHAT_DATA_ARGS=SMALL)
        self.assertEqual(style.returncode, 0, style.stdout[-300:] + style.stderr[-600:])
        resumed = [c for c in calls_of(self.other_log) if c[:1] == ["pretrain"] and "--resume" in c]
        self.assertEqual(len(resumed), 1)
        self.assertIn("STYLE-TRAIN", style.stdout)

    def test_a_plain_copy_of_the_folder_still_fails_so_the_rewrite_is_what_fixes_it(self):
        self.step1()
        shutil.copytree(self.kit / "out" / "chat", self.other / "out" / "chat")
        (self.other / "me.json").write_text(pretty(HIN), encoding="utf-8")
        style = self.run_in(self.other, "2-style-train.sh", CHAT_DATA_ARGS=SMALL)
        self.refused(style, "made in another folder")

    def test_only_the_model_path_changes(self):
        rescue = self.made()
        self.assertEqual(self.install().returncode, 0)
        out = self.other / "out" / "chat"
        for name in STATE_FILES:
            old = (rescue / name).read_text()
            new = (out / name).read_text()
            old_model = json.loads(json.dumps(json.loads(old)))
            old_path = (old_model.get("training_state") or old_model)["model_path"]
            self.assertEqual(new, old.replace(json.dumps(old_path)[1:-1], str(out / "init")), name)
            self.assertIn(str(self.kit / "out" / "chat" / "tokens.bin"), new, "dataset_path is not touched")

    def test_a_finished_out_chat_is_kept_unless_replace_is_given(self):
        rescue = self.made()
        self.assertEqual(self.install().returncode, 0)
        mine = self.other / "out" / "chat"
        (mine / "mine.txt").write_text("my model")
        before = tree(mine)
        run = self.install()
        self.refused(run, "out/chat already holds a finished model", "--replace")
        self.assertEqual(len([line for line in run.stderr.splitlines() if line.strip()]), 1, run.stderr)
        self.assertEqual(tree(mine), before)
        self.assertFalse((self.other / "out" / ".run.lock").exists())
        run = self.install("--replace")
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertFalse((mine / "mine.txt").exists())
        self.assertEqual(digest(mine / "model.safetensors"), digest(rescue / "model.safetensors"))

    def test_a_folder_without_a_model_is_refused_without_replace_too(self):
        self.made()
        (self.other / "out" / "chat").mkdir()
        (self.other / "out" / "chat" / "half.txt").write_text("x")
        self.refused(self.install(), "holds no finished model", "--replace")
        self.assertTrue((self.other / "out" / "chat" / "half.txt").exists())

    def test_refusals_name_the_fix_and_change_nothing(self):
        rescue = self.made()
        self.refused(self.install(folder=self.stick / "nothing"), "there is no folder")
        (rescue / "init" / "model.safetensors").unlink()
        self.refused(self.install(), "not a whole rescue folder", "init/model.safetensors")
        (rescue / "init" / "model.safetensors").write_bytes(bytes(8))
        (rescue / "style-card.json").write_text("{}")
        self.refused(self.install(), "trained by step 2")
        (rescue / "style-card.json").unlink()
        (rescue / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE"}}))
        self.refused(self.install(), "not a chat model")
        self.assertFalse((self.other / "out" / "chat").exists())
        self.assertFalse((self.other / "out" / "chat.part").exists())

    def test_a_folder_with_a_broken_state_file_is_refused_and_leaves_no_half_copy(self):
        rescue = self.made()
        (rescue / "training_state.json").write_text(json.dumps({"step": 977, "model_path": "somewhere"}))
        run = self.install()
        self.refused(run, "saved paths of the model could not be changed")
        self.assertFalse((self.other / "out" / "chat").exists())
        self.assertFalse((self.other / "out" / "chat.part").exists())

    def test_it_refuses_while_another_script_runs_in_the_folder(self):
        self.made()
        lock = self.other / "out" / ".run.lock"
        lock.mkdir()
        sleeper = subprocess.Popen(["sleep", "30"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        (lock / "owner").write_text("%d ./1-chat-train.sh\n" % sleeper.pid)
        self.refused(self.install(), "already running")
        self.assertFalse((self.other / "out" / "chat").exists())

    def test_a_relative_folder_works_and_a_folder_with_spaces_and_a_trailing_slash_too(self):
        rescue = self.made()
        spaced = self.stick / "my rescue folder"
        shutil.copytree(rescue, spaced)
        run = kitcopy.run_script(self.other, "1-chat-rescue.sh", "../" + self.stick.name + "/my rescue folder/", STUB_LOG=str(self.other_log))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        self.assertTrue((self.other / "out" / "chat" / "model.safetensors").exists())


class SavedPaths(unittest.TestCase):
    """kit.py rescue-paths on its own, with paths that real laptops have."""

    def rewrite(self, folder):
        return subprocess.run([sys.executable, "-I", str(KIT / "kit.py"), "rescue-paths", str(folder)], capture_output=True, text=True)

    def test_a_windows_path_and_a_path_with_spaces_and_accents(self):
        for old, separator in (("C:\\Users\\Ana\\kit\\out\\chat\\", "\\"), ("/Users/a b/kit \u00e9/out/chat/", "/")):
            folder = Path(tempfile.mkdtemp(prefix="saved \u00e9"))
            self.addCleanup(shutil.rmtree, folder, True)
            state = {"step": 977, "model_path": old + "init", "dataset_path": old + "tokens.bin", "seed": 1}
            (folder / "training_state.json").write_text(json.dumps(state, indent=2))
            (folder / "trained_weights.safetensors.state.json").write_text(
                json.dumps({"training_state": state, "optimizer_state": {"a": 1}}, indent=2))
            done = self.rewrite(folder)
            self.assertEqual(done.stdout.strip(), "2", done.stderr)
            for name in STATE_FILES:
                saved = json.loads((folder / name).read_text())
                saved = saved.get("training_state", saved)
                self.assertEqual(saved["model_path"], str(folder) + separator + "init")
                self.assertEqual(saved["dataset_path"], old + "tokens.bin")
                self.assertEqual(saved["seed"], 1)

    def test_a_state_without_a_model_path_is_an_error_with_one_line_and_changes_nothing(self):
        folder = Path(tempfile.mkdtemp(prefix="saved"))
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / "training_state.json").write_text(json.dumps({"step": 1}))
        done = self.rewrite(folder)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("cannot rewrite the saved paths", done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertEqual(json.loads((folder / "training_state.json").read_text()), {"step": 1})


if __name__ == "__main__":
    unittest.main()
