"""Tests for kit.py. Run: python3 -I -m unittest discover -s tests -v (from the kit folder).

They use a stub `ferrotensor` and a stub Wall on 127.0.0.1. No GPU, no model and no network.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
STUB_BIN = TESTS / "stub_ferrotensor.py"
sys.path.insert(0, str(TESTS))
import stub_ferrotensor  # noqa: E402
import stub_wall  # noqa: E402


def make_kit_copy(url, token=stub_wall.TOKEN):
    """A throwaway kit folder with kit.py and an out/wall.env that points at url."""
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(KIT / "kit.py", tmp / "kit.py")
    (tmp / "out").mkdir()
    (tmp / "out" / "wall.env").write_text("WALL_URL=%s\nWALL_TOKEN=%s\n" % (url, token))
    return tmp


def load_kit():
    spec = importlib.util.spec_from_file_location("kit", KIT / "kit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded(name):
    return [line for line in (TESTS / "fixtures" / name).read_text().splitlines() if line.strip()]


class TrainingFields(unittest.TestCase):
    def setUp(self):
        self.kit = load_kit()

    def test_recorded_lines_carry_grad_norm_and_tokens(self):
        lines = recorded("pretrain-metrics.jsonl")
        pre = self.kit.metric_body(lines[0], "pretrain", "tok")
        self.assertEqual((pre["step"], pre["grad_norm"], pre["tokens"]), (50, 1.3377, 102000))
        last = self.kit.metric_body(lines[1], "pretrain", "tok")
        self.assertEqual((last["step"], last["grad_norm"], last["tokens"]), (100, 0.556, 102000))

    def test_null_missing_or_bad_values_are_left_out(self):
        base = {"step": 5, "loss": 1.0, "elapsed": 2.0}
        for extra in ({"grad_norm": None, "tokens": None}, {}, {"grad_norm": "NaN", "tokens": "7"},
                      {"grad_norm": float("nan"), "tokens": -1}, {"grad_norm": float("inf"), "tokens": True},
                      {"grad_norm": -0.5}):
            body = self.kit.metric_body(json.dumps({**base, **extra}), "pretrain", "tok")
            self.assertNotIn("grad_norm", body, extra)
            self.assertNotIn("tokens", body, extra)
        text = '{"step": 5, "loss": 1.0, "elapsed": 2.0, "grad_norm": null, "tokens": 12}'
        body = self.kit.metric_body(text, "pretrain", "tok")
        self.assertEqual((body.get("grad_norm"), body["tokens"]), (None, 12))
        self.assertNotIn("grad_norm", body)

    def test_backend_name_from_the_recorded_info(self):
        self.assertEqual(self.kit.backend_name(str(TESTS / "fixtures" / "info.json")), "Metal")

    def test_backend_name_other_cases(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        cases = {"Vulkan": "Vulkan", "Dx12": "DX12", "Gl": None}
        for raw, want in cases.items():
            path = tmp / "info.json"
            path.write_text(json.dumps({"adapters": [{"backend": "Metal", "selected": False},
                                                     {"backend": raw, "selected": True}]}))
            self.assertEqual(self.kit.backend_name(str(path)), want, raw)
        path.write_text("not json")
        self.assertIsNone(self.kit.backend_name(str(path)))
        self.assertIsNone(self.kit.backend_name(str(tmp / "missing.json")))
        path.write_text('{"adapters": []}')
        self.assertIsNone(self.kit.backend_name(str(path)))

    def feed_run(self, with_info):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = make_kit_copy(url)
        self.addCleanup(shutil.rmtree, kit, True)
        if with_info:
            shutil.copy(TESTS / "fixtures" / "info.json", kit / "out" / "info.json")
        metrics = kit / "out" / "metrics.jsonl"
        metrics.write_text("")
        feed = subprocess.Popen([sys.executable, "-I", str(kit / "kit.py"), "feed", str(metrics), "pretrain"],
                                stderr=subprocess.PIPE, text=True)
        try:
            for line in recorded("pretrain-metrics.jsonl"):
                with open(metrics, "a") as handle:
                    handle.write(line + "\n")
                before = len(posts)
                deadline = time.time() + 5
                while len(posts) == before and time.time() < deadline:
                    time.sleep(0.05)
        finally:
            feed.send_signal(signal.SIGTERM)
            feed.communicate(timeout=10)
        return [p["body"] for p in posts if p["path"] == "/api/metric"]

    def test_feed_puts_backend_on_the_first_post_only(self):
        bodies = self.feed_run(with_info=True)
        self.assertEqual([b["step"] for b in bodies], [50, 100])
        self.assertEqual(bodies[0]["backend"], "Metal")
        self.assertTrue(all("backend" not in b for b in bodies[1:]))
        self.assertTrue(all("grad_norm" in b and "tokens" in b for b in bodies))

    def test_feed_without_info_leaves_backend_out(self):
        bodies = self.feed_run(with_info=False)
        self.assertEqual(len(bodies), 2)
        self.assertTrue(all("backend" not in b for b in bodies))


def run_kit(kit, *args):
    return subprocess.run([sys.executable, "-I", str(kit / "kit.py"), *args], capture_output=True, text=True, timeout=30)


def chat_folder(root, name="chat-model"):
    """A model folder that the stub `chat` accepts: a tokenizer with the two ChatML tokens."""
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tokenizer.json").write_text('{"added_tokens": ["<|im_start|>", "<|im_end|>"]}')
    (folder / "config.json").write_text("{}")
    return folder


def ask(kit, message="hi", *more):
    """`kit.py ask`: the stub chat model answers MESSAGE and the reply goes to the Wall as a sample."""
    return run_kit(kit, "ask", str(chat_folder(kit)), str(STUB_BIN), message, *more)


class OneJoinPath(unittest.TestCase):
    """join.sh saves the name the Wall returned; every script uses it; every post carries the kit version."""

    def setUp(self):
        self.server, self.posts, self.url = stub_wall.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.kit = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.kit, True)
        for name in ("kit.py", "lib.sh", "join.sh"):
            shutil.copy(KIT / name, self.kit / name)
        (self.kit / "out").mkdir()
        self.env = {**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

    def join(self, name):
        done = subprocess.run(["bash", str(self.kit / "join.sh"), name, self.url], capture_output=True, text=True,
                              timeout=30, env=self.env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done

    def test_join_stores_the_name_and_the_link(self):
        self.join("ada")
        text = (self.kit / "out" / "wall.env").read_text()
        self.assertEqual(text, "WALL_URL=%s\nWALL_TOKEN=%s\nWALL_NAME=ada\n" % (self.url, stub_wall.TOKEN))
        self.assertEqual((self.kit / "out" / "wall.env").stat().st_mode & 0o077, 0)  # the token is private

    def test_join_stores_the_name_the_wall_returned(self):
        done = self.join("taken-ada")
        self.assertIn("taken-ada-2", done.stdout)
        self.assertIn("WALL_NAME=taken-ada-2\n", (self.kit / "out" / "wall.env").read_text())
        self.assertEqual(run_kit(self.kit, "name").stdout.strip(), "taken-ada-2")

    def test_join_without_a_name_in_the_reply_keeps_the_asked_for_name(self):
        kit = load_kit()
        for reply in ('{"id": "r1", "token": "tok0123456789"}', '{"id": "r1", "token": "tok0123456789", "name": " "}'):
            kit.post_json = lambda url, body, timeout=2, reply=reply: (True, reply)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                kit.cmd_join("http://127.0.0.1:9", "ada")
            self.assertEqual(out.getvalue().split(), ["r1", "tok0123456789", "ada"])

    def test_a_bad_saved_name_is_ignored(self):
        (self.kit / "out" / "wall.env").write_text(
            "WALL_URL=%s\nWALL_TOKEN=%s\nWALL_NAME=a b;rm\n" % (self.url, stub_wall.TOKEN))
        self.assertEqual(run_kit(self.kit, "name").stdout, "")

    def test_every_kind_of_post_carries_the_kit_version(self):
        self.join("ada")
        version = run_kit(self.kit, "version").stdout.strip()
        self.assertRegex(version, r"^kit-v\d+")
        out = self.kit / "out"
        ask(self.kit)
        metrics = out / "metrics.jsonl"
        metrics.write_text(recorded("pretrain-metrics.jsonl")[0] + "\n")
        feed = subprocess.Popen([sys.executable, "-I", str(self.kit / "kit.py"), "feed", str(metrics), "pretrain"],
                                stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 5
        while not any(p["path"] == "/api/metric" for p in self.posts) and time.time() < deadline:
            time.sleep(0.05)
        feed.send_signal(signal.SIGTERM)
        feed.communicate(timeout=10)
        paths = [p["path"] for p in self.posts]
        self.assertEqual(paths, ["/api/join", "/api/sample", "/api/metric"])
        self.assertTrue(all(p["body"]["kit"] == version for p in self.posts), [p["body"] for p in self.posts])

    def test_the_feed_posts_carry_the_kit_version(self):
        self.join("ada")
        metrics = self.kit / "out" / "metrics.jsonl"
        metrics.write_text(recorded("pretrain-metrics.jsonl")[1] + "\n")
        feed = subprocess.Popen([sys.executable, "-I", str(self.kit / "kit.py"), "feed", str(metrics), "pretrain"],
                                stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 5
        while not any(p["path"] == "/api/metric" for p in self.posts) and time.time() < deadline:
            time.sleep(0.05)
        feed.send_signal(signal.SIGTERM)
        feed.communicate(timeout=10)
        metric = [p["body"] for p in self.posts if p["path"] == "/api/metric"]
        self.assertTrue(metric and all(b["kit"] == "kit-v3" for b in metric))

    def test_a_post_that_failed_prints_no_posted_and_one_that_arrived_does(self):
        self.join("ada")
        self.assertEqual(ask(self.kit).stdout.strip(), "POSTED")
        (self.kit / "out" / "wall.env").write_text("WALL_URL=http://127.0.0.1:1\nWALL_TOKEN=%s\n" % stub_wall.TOKEN)
        done = ask(self.kit)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, ""))


def trained_file(path, tensors):
    """Write {name: (shape, values)} as an F32 safetensors file in the layout of trained_weights.safetensors."""
    import struct
    header, data, offset = {"__metadata__": {"format": "pt"}}, b"", 0
    for name, (shape, values) in sorted(tensors.items()):
        raw = struct.pack("<%df" % len(values), *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        data += raw
        offset += len(raw)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    Path(path).write_bytes(len(text).to_bytes(8, "little") + text + data)


def reference_export(tensors):
    """The export rule written out by hand, with lists and no array module: the answer the converter must give."""
    import struct
    out = {}
    for name, (shape, values) in tensors.items():
        if len(shape) == 2 and name != "model.embed_tokens.weight":
            rows, cols = shape
            out[name] = ([cols, rows], [values[r * cols + c] for c in range(cols) for r in range(rows)])
        else:
            out[name] = (shape, list(values))
    return {n: (sh, struct.pack("<%df" % len(v), *v)) for n, (sh, v) in out.items()}


def read_tensors(path):
    """Parse a safetensors file independently of kit.py: {name: (shape, raw bytes)} and the raw header text."""
    raw = Path(path).read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + length])
    body = raw[8 + length:]
    return ({n: (t["shape"], body[t["data_offsets"][0]:t["data_offsets"][1]]) for n, t in header.items() if n != "__metadata__"},
            raw[8:8 + length], length)


SMALL_MODEL = {
    "model.embed_tokens.weight": ([5, 3], [i * 0.5 for i in range(15)]),
    "model.layers.0.mlp.up_proj.weight": ([3, 4], [i + 0.25 for i in range(12)]),
    "model.layers.0.self_attn.q_proj.weight": ([4, 4], [i * -1.5 for i in range(16)]),
    "model.norm.weight": ([3], [1.0, 2.0, 3.0]),
    "a.scalar": ([], [7.0]),
}


class LiveText(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_the_conversion_follows_the_export_rule_tensor_by_tensor(self):
        src, dst = self.tmp / "trained_weights.safetensors", self.tmp / "model.safetensors"
        trained_file(src, SMALL_MODEL)
        load_kit().convert_trained(str(src), str(dst))
        got, header, length = read_tensors(dst)
        self.assertEqual(got, reference_export(SMALL_MODEL))
        self.assertEqual(length % 8, 0)
        self.assertEqual(json.loads(header)["__metadata__"], {"format": "pt"})
        self.assertEqual(got["model.layers.0.mlp.up_proj.weight"][0], [4, 3])  # a linear weight is [out, in] after
        self.assertEqual(got["model.embed_tokens.weight"][0], [5, 3])  # the embedding keeps its shape
        self.assertFalse((self.tmp / "model.safetensors.tmp").exists())

    def test_a_converted_file_is_byte_identical_to_the_one_the_binary_wrote(self):
        # Set KIT_PROOF_DIR to a run's out/pretrain folder (it holds trained_weights.safetensors and model.safetensors).
        folder = os.environ.get("KIT_PROOF_DIR")
        if not folder:
            self.skipTest("KIT_PROOF_DIR is not set")
        dst = self.tmp / "model.safetensors"
        load_kit().convert_trained(str(Path(folder) / "trained_weights.safetensors"), str(dst))
        self.assertEqual(dst.read_bytes(), (Path(folder) / "model.safetensors").read_bytes())

    def test_a_file_that_is_not_whole_is_refused_at_every_length(self):
        kit = load_kit()
        src = self.tmp / "t.safetensors"
        trained_file(src, SMALL_MODEL)
        whole = src.read_bytes()
        for cut in list(range(0, 40)) + list(range(40, len(whole), 7)) + [len(whole) - 1]:
            src.write_bytes(whole[:cut])
            with self.assertRaises(ValueError, msg="a file cut to %d bytes" % cut):
                kit.read_safetensors(str(src))
        src.write_bytes(whole + b"\0")  # longer than its header says
        with self.assertRaises(ValueError):
            kit.read_safetensors(str(src))
        src.write_bytes(whole)
        self.assertEqual(set(kit.read_safetensors(str(src))), set(SMALL_MODEL))

    def test_a_refused_file_leaves_no_model_behind(self):
        src, dst = self.tmp / "t.safetensors", self.tmp / "model.safetensors"
        trained_file(src, SMALL_MODEL)
        src.write_bytes(src.read_bytes()[:-4])
        done = run_kit(self.tmp_kit(), "convert", str(src), str(dst))
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(dst.exists())

    def tmp_kit(self):
        kit = self.tmp / "kit"
        (kit / "out").mkdir(parents=True)
        shutil.copy(KIT / "kit.py", kit / "kit.py")
        return kit

    def start_live(self, total=200):
        """Start `kit.py live` on a fake pretrain folder with the stub binary. Returns (process, out dir, posts)."""
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = make_kit_copy(url)
        self.addCleanup(shutil.rmtree, kit, True)
        out = self.tmp / "pretrain"
        (out / "init").mkdir(parents=True)
        chat_folder(out, "init")
        stub_ferrotensor.write_model(out / "init" / "model.safetensors", 0, trained=False)
        proc = subprocess.Popen([sys.executable, "-I", str(kit / "kit.py"), "live", str(out), str(STUB_BIN),
                                 str(self.tmp / "chat-live"), str(total), "hi"], stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        return proc, out, posts

    def save(self, out, step, total=200):
        stub_ferrotensor.write_model(out / "trained_weights.safetensors", step, trained=True)
        (out / "training_state.json").write_text(json.dumps({"step": step, "total_steps": total}))

    def wait_for(self, posts, count, seconds=10):
        end = time.time() + seconds
        while time.time() < end and len([p for p in posts if p["path"] == "/api/sample"]) < count:
            time.sleep(0.05)

    def stop(self, proc):
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=10)
        return err

    def test_the_watcher_posts_step_0_then_each_checkpoint_but_not_the_last_step(self):
        proc, out, posts = self.start_live()
        self.wait_for(posts, 1)
        self.save(out, 50)
        self.wait_for(posts, 2)
        self.save(out, 100)
        self.wait_for(posts, 3)
        self.save(out, 200)  # the end: the script posts that one, with both texts
        time.sleep(1.0)
        err = self.stop(proc)
        samples = [p["body"] for p in posts if p["path"] == "/api/sample"]
        self.assertEqual([b["step"] for b in samples], [0, 50, 100])
        self.assertEqual([b["text"] for b in samples[1:]], ["Hello! I am Ferro, you said hi (step 50)", "Hello! I am Ferro, you said hi (step 100)"])
        self.assertTrue(all("before" not in b for b in samples))
        self.assertIn("3 texts posted, 0 skipped", err)
        self.assertEqual(len((self.tmp / "chat-live.log").read_text().splitlines()), 3)

    def test_a_half_written_checkpoint_is_never_sampled(self):
        proc, out, posts = self.start_live()
        self.wait_for(posts, 1)
        stub_ferrotensor.write_model(out / "trained_weights.safetensors", 50, trained=True)
        whole = (out / "trained_weights.safetensors").read_bytes()
        (out / "trained_weights.safetensors").write_bytes(whole[:-9])  # written in place, not finished
        (out / "training_state.json").write_text(json.dumps({"step": 50, "total_steps": 200}))
        time.sleep(1.2)
        self.assertEqual(len([p for p in posts if p["path"] == "/api/sample"]), 1, "nothing is posted for a cut file")
        (out / "trained_weights.safetensors").write_bytes(whole)  # now it is whole
        self.wait_for(posts, 2)
        err = self.stop(proc)
        samples = [p["body"] for p in posts if p["path"] == "/api/sample"]
        self.assertEqual([(b["step"], b["text"]) for b in samples], [(0, samples[0]["text"]), (50, "Hello! I am Ferro, you said hi (step 50)")])
        self.assertIn("1 skipped", err)

    def test_the_watcher_stops_with_its_parent(self):
        server, posts, url = stub_wall.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kit = make_kit_copy(url)
        self.addCleanup(shutil.rmtree, kit, True)
        out = self.tmp / "pretrain"
        out.mkdir()
        # The parent lives 1.5 s, so that the watcher has noted who its parent is before that one exits.
        code = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-I', %r, 'live', %r, %r, %r, '200', 'hi'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "print(p.pid, flush=True); import time; time.sleep(1.5)" % (str(kit / "kit.py"), str(out), str(STUB_BIN), str(self.tmp / "chat-live")))
        pid = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10).stdout)
        end = time.time() + 5
        while time.time() < end:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
            self.fail("the watcher outlived its parent")

    def test_without_a_wall_the_watcher_does_nothing(self):
        kit = self.tmp_kit()
        done = subprocess.run([sys.executable, "-I", str(kit / "kit.py"), "live", str(self.tmp / "p"), str(STUB_BIN),
                               str(self.tmp / "chat-live"), "200", "hi"], capture_output=True, text=True, timeout=10)
        self.assertEqual((done.returncode, done.stdout), (0, ""))
        self.assertFalse((self.tmp / "chat-live").exists())
