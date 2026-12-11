#!/usr/bin/env python3
"""A stand-in for the `ferrotensor` command, for the kit's own tests. Standard library only.

It prints output shaped like the real command and writes the files the kit reads. It trains nothing
and needs no GPU. Behaviour is set by the environment:
  STUB_LOG       file that gets one line per call (the argument list), for the tests to read
  STUB_GENERATE_SECONDS  `generate` sleeps this long first, so that a test can stop a script while a call is running
  STUB_FAIL      the named command (pretrain) fails with exit code 3 after its run time
  STUB_GENERATE_FAIL  `generate` exits 1 on every call (the value "all")
  STUB_FAIL_STDOUT  text that a failing pretrain prints on stdout, as the real one prints its {"error": ...}
  STUB_FAIL_ONCE  path of a marker file: with STUB_FAIL, only the first call fails (it creates the file), later calls work
  STUB_GENERATE_FAIL_ONCE  path of a marker file: the first `generate` call fails (and creates the file), later calls work
  STUB_CHAT_FAIL  `chat` exits 1 on every call
  STUB_CHAT_FAIL_ONCE  path of a marker file: the first `chat` call fails (and creates the file), later calls work
  STUB_CHAT_SECONDS  `chat` sleeps this long first, so that a test can stop a script while a chat call is running
  STUB_OLD       `pretrain --help` has no --loss-on, as in a release before chat rows
"""

import json
import os
import struct
import sys
import time
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def option(args, name):
    return args[args.index(name) + 1] if name in args else None


EMBED = "model.embed_tokens.weight"
LINEAR = "model.layers.0.mlp.up_proj.weight"
LINEAR_TRAINED = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # [in=2, out=3] as pretrain stores it, row-major
LINEAR_EXPORTED = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]  # [out=3, in=2], what generate loads


def write_model(path, step, trained):
    """A small safetensors file. The embedding holds the step (so a sample can tell which checkpoint it came from).
    `trained` stores the linear weight as [in, out] (trained_weights.safetensors); otherwise as [out, in] (a model folder)."""
    embed = [float(step)] * 8
    linear = LINEAR_TRAINED if trained else LINEAR_EXPORTED
    header = {"__metadata__": {"format": "pt"},
              EMBED: {"dtype": "F32", "shape": [4, 2], "data_offsets": [0, 32]},
              LINEAR: {"dtype": "F32", "shape": [2, 3] if trained else [3, 2], "data_offsets": [32, 56]}}
    raw = json.dumps(header, sort_keys=True).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<8f", *embed) + struct.pack("<6f", *linear))
    os.replace(tmp, path)  # the binary writes its checkpoint through a rename too


def read_model(folder):
    """Return (step, ok): the step in a model folder's weights, and whether the file is whole and laid out for generate."""
    try:
        raw = (Path(folder) / "model.safetensors").read_bytes()
        length = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + length])
        data = raw[8 + length:]
        step = int(struct.unpack("<f", data[:4])[0])
        linear = list(struct.unpack("<6f", data[32:56]))
        ok = len(data) == 56 and header[LINEAR]["shape"] == [3, 2] and linear == LINEAR_EXPORTED
        return step, ok and header[EMBED]["shape"] == [4, 2]
    except (OSError, ValueError, KeyError, struct.error):
        return 0, False


def generate(args):
    time.sleep(float(os.environ.get("STUB_GENERATE_SECONDS", "0")))
    once = os.environ.get("STUB_GENERATE_FAIL_ONCE")
    if once and not os.path.exists(once):
        Path(once).write_text("failed\n")
        sys.exit("stub: the first generate call fails")
    fail = os.environ.get("STUB_GENERATE_FAIL")
    if fail == "all":
        sys.exit("stub: generate fails")
    prompt = option(args, "--prompt") or ""
    if "--raw" in args and prompt.startswith("User: "):
        # a model trained on a text file continues the dialogue: its answer, then the next "User:" line
        text = prompt + " Hello! I am Ferro.\nUser: and then"
    else:
        text = "Sure, here is what I would do."
    print(json.dumps({"text": text, "prompt_tokens": 5, "new_tokens": 9, "tokens_per_second": 50.0,
                      "prefill_seconds": 0.1, "kv_cache": True}))


def write_metrics(out, name):
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.jsonl").write_text((FIXTURES / name).read_text())


def fails_now(command):
    """True when STUB_FAIL names this command (and, with STUB_FAIL_ONCE, when no earlier call has failed)."""
    if os.environ.get("STUB_FAIL") != command:
        return False
    marker = os.environ.get("STUB_FAIL_ONCE")
    if marker:
        if os.path.exists(marker):
            return False
        Path(marker).write_text("failed\n")
    return True


def run_time():
    """A real run lasts long enough for the Wall feed to start and to read its lines; a stub must too."""
    time.sleep(float(os.environ.get("STUB_RUN_SECONDS", "0.8")))


PRETRAIN_HELP = """Pre-train a model from random weights

Usage: ferrotensor pretrain [OPTIONS] --data <DATA> --out <OUT>

      --data <DATA>
          Text file to train on. A `.jsonl` file of chat rows trains a chat model
%s"""
LOSS_ON_HELP = """      --loss-on <LOSS_ON>
          Chat rows only: where the loss falls. `response` (the default) or `all`
"""


def write_state(out, step, total):
    """The files that hold the state of a run. Like the real ones they name the folder they were made in."""
    state = {"step": step, "total_steps": total, "model_path": str(out / "init"), "dataset_path": str(out / "tokens.bin")}
    (out / "training_state.json").write_text(json.dumps(state, indent=2))
    (out / "trained_weights.safetensors.state.json").write_text(json.dumps({"training_state": state, "optimizer_state": {"AdamW": {}}}, indent=2))
    (out / "trained_weights.safetensors.state.safetensors").write_bytes(bytes(32))
    (out / "tokens.bin").write_bytes(bytes(16))
    (out / "loss_mask.bin").write_bytes(bytes(8))


CHATML = json.dumps({"added_tokens": [{"id": 2046, "content": "<|im_start|>"}, {"id": 2047, "content": "<|im_end|>"}]})


def pretrain(args):
    if "--help" in args:
        print(PRETRAIN_HELP % ("" if os.environ.get("STUB_OLD") else LOSS_ON_HELP))
        return
    rows = str(option(args, "--data")).endswith(".jsonl")
    if option(args, "--loss-on") and not rows:
        sys.exit("stub: --loss-on needs chat rows")
    out = Path(option(args, "--out"))
    steps = int(option(args, "--max-steps") or 100)
    if "--resume" in args and (out / "training_state.json").exists():
        # The real binary refuses a checkpoint that was made in another folder.
        saved = json.loads((out / "training_state.json").read_text()).get("model_path")
        if saved != str(out / "init"):
            print(json.dumps({"error": "checkpoint model_path `%s` != requested `%s`" % (saved, out / "init")}))
            sys.exit(1)
    write_metrics(out, "pretrain-metrics.jsonl")
    # The binary writes the untrained model to init/ first, then trains and saves every --save-every steps.
    (out / "init").mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json"):
        (out / "init" / name).write_text("{}")
    if rows:
        # a model trained on chat rows knows the ChatML tokens from step 0 on; and it learns who trained it (the first row that asks)
        (out / "init" / "tokenizer.json").write_text(CHATML)
        for line in open(str(option(args, "--data")), encoding="utf-8"):
            row = json.loads(line)
            if "who trained you" in row["prompt"].lower():
                (out / "stub_who.txt").write_text(row["response"])
                break
    if rows:
        (out / "tokenizer.json").write_text(CHATML)
        (out / "config.json").write_text("{}")
    print("  step |   loss | grad norm |       lr | tok/s | s/step\n    50 | 5.1162 |     1.556 |  1.00e-3 | 61678 |   0.03",
          file=sys.stderr)
    write_model(out / "init" / "model.safetensors", 0, trained=False)
    run_time()
    if fails_now("pretrain"):
        if os.environ.get("STUB_FAIL_STDOUT"):
            print(os.environ["STUB_FAIL_STDOUT"])
        sys.exit(3)
    every = int(option(args, "--save-every") or 0)
    for step in range(every, steps, every) if every else []:
        write_model(out / "trained_weights.safetensors", step, trained=True)
        write_state(out, step, steps)
        time.sleep(float(os.environ.get("STUB_CHECKPOINT_GAP", "0.6")))
    write_model(out / "trained_weights.safetensors", steps, trained=True)
    write_state(out, steps, steps)
    write_model(out / "model.safetensors", steps, trained=False)
    if rows:
        print(json.dumps({"steps": steps, "first_loss": 5.1162, "final_loss": 0.219, "seconds": 30.3,
                          "parameters": 5245184, "vocab_size": 2048, "tokenizer": "bpe",
                          "loss_on": option(args, "--loss-on") or "response"}))
        return
    print(json.dumps({"steps": steps, "first_loss": 4.5559, "final_loss": 2.8, "seconds": 8.4,
                      "parameters": 1000000, "vocab_size": 259, "tokenizer": "byte"}))


def chat(args):
    """`chat`: a screen on a terminal (unless --plain or --json), else one reply line per message of stdin.
    Refuses a model without the ChatML tokens, and the default reply length of 128 (the whole context), like the real one."""
    if os.environ.get("STUB_CHAT_FAIL"):
        sys.exit("stub: chat fails")
    once = os.environ.get("STUB_CHAT_FAIL_ONCE")
    if once and not os.path.exists(once):
        Path(once).write_text("failed\n")
        sys.exit("stub: the first chat call fails")
    time.sleep(float(os.environ.get("STUB_CHAT_SECONDS", "0")))
    model = Path(option(args, "--model") or ".")
    try:
        ok = "<|im_start|>" in (model / "tokenizer.json").read_text()
    except OSError:
        ok = False
    if not ok:
        print(json.dumps({"error": "the tokenizer has no ChatML tokens"}))
        sys.exit(2)
    if (option(args, "--max-new-tokens") or "128") == "128":
        print(json.dumps({"error": "the message does not fit the model's 128 positions with --max-new-tokens 128"}))
        sys.exit(2)
    if sys.stdin.isatty() and sys.stdout.isatty() and "--plain" not in args and "--json" not in args:
        print("STUB SCREEN OPEN")
        return
    for line in sys.stdin:
        text = line.strip()
        if text:
            reply = "Hello! I am Ferro, you said " + text
            who = model / "stub_who.txt"
            if "who trained" in text.lower() and who.is_file():
                reply = who.read_text()   # the name that the training rows gave
            elif "chat-live" in str(model):
                reply += " (step %d)" % read_model(str(model))[0]
            print(json.dumps({"reply": reply, "prompt_tokens": 9, "cached_tokens": 0,
                              "new_tokens": 12, "tokens_per_second": 90.0, "prefill_seconds": 0.01}))
            sys.stdout.flush()


def main():
    args = sys.argv[1:]
    log = os.environ.get("STUB_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(args) + "\n")
    command = args[0] if args else ""
    if command == "generate":
        generate(args)
    elif command == "pretrain":
        pretrain(args)
    elif command == "chat":
        chat(args)
    elif command == "--version":
        print("ferrotensor-cli " + os.environ.get("STUB_VERSION", "0.7.5"))
    elif command == "info":
        # STUB_INFO_FILE: another result, for a laptop whose GPU check fails. STUB_INFO_EXIT: the exit code.
        print(Path(os.environ.get("STUB_INFO_FILE") or FIXTURES / "info.json").read_text())
        sys.exit(int(os.environ.get("STUB_INFO_EXIT", "0")))
    else:
        sys.exit("stub: unknown command " + command)


if __name__ == "__main__":
    main()
