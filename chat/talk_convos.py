#!/usr/bin/env python3
"""Holds the 15 conversations of talk_convos.json with a chat model, the way a guest does: one `chat --json` process per
conversation, so every turn carries the turns before it. Prints each conversation word for word, with the kind of each reply
(the topic of the generator's reply that it is, "unknown" for a reply that is none of them) and a flag when a reply
repeats the reply before it. Judging "ignores what was said before" is left to the reader.

usage: talk_convos.py --bin BIN --model DIR [--gen gen_chat.py] [--name Asha] [--max-new-tokens 40] [--save OUT.json]
       talk_convos.py --replies OUT.json [--gen ...]      label replies that were saved earlier
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe_mod = _load("talk_probe_for_convos", os.path.join(HERE, "talk_probe.py"))
exam = probe_mod.exam


def load_convos(path=None):
    with open(path or os.path.join(HERE, "talk_convos.json"), encoding="utf-8") as fh:
        return json.load(fh)["conversations"]


def hold(binary, model, messages, temperature="0", seed="1", max_new="40"):
    """One chat process, one message per line. Returns the list of replies, "ERROR ..." for a turn that did not answer."""
    cmd = [binary, "chat", "--model", model, "--max-new-tokens", str(max_new), "--temperature", str(temperature),
           "--seed", str(seed), "--json"]
    r = subprocess.run(cmd, input="\n".join(messages) + "\n", capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().splitlines():
        try:
            out.append(json.loads(line)["reply"].strip())
        except (ValueError, KeyError, TypeError):
            out.append("ERROR " + line[:200])
    while len(out) < len(messages):
        out.append("ERROR rc=%d %s" % (r.returncode, (r.stdout + r.stderr)[-200:].replace("\n", " ")))
    return out[:len(messages)]


def label(replies, known):
    """For each reply: {"of": the topic whose reply it is or "unknown", "repeat": True when it equals the reply before}."""
    rows = []
    for i, rep in enumerate(replies):
        rows.append({"of": known.get(rep, "unknown"), "repeat": i > 0 and rep == replies[i - 1]})
    return rows


def render(convs, replies, known):
    lines = []
    for c in convs:
        lines.append("%s (%s)" % (c["id"], c["kind"]))
        labs = label(replies[c["id"]], known)
        for m, rep, lb in zip(c["messages"], replies[c["id"]], labs):
            lines.append("  Guest: " + m)
            lines.append("  Ferro: %s   [of: %s%s]" % (rep, lb["of"], ", repeat" if lb["repeat"] else ""))
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--replies")
    ap.add_argument("--gen")
    ap.add_argument("--convos")
    ap.add_argument("--name", default="Asha")
    ap.add_argument("--place", default="Hack Summit in Bengaluru")
    ap.add_argument("--size", default="about 5 million")
    ap.add_argument("--max-new-tokens", default="40")
    ap.add_argument("--save")
    a = ap.parse_args()
    convs, gen = load_convos(a.convos), exam.load_gen(a.gen)
    if a.replies:
        with open(a.replies, encoding="utf-8") as fh:
            replies = json.load(fh)["replies"]
    else:
        if not (a.bin and a.model):
            ap.error("give --bin and --model, or --replies")
        replies = {c["id"]: hold(a.bin, a.model, c["messages"], max_new=a.max_new_tokens) for c in convs}
    known = probe_mod.known_replies(gen, a.name, a.place, a.size)
    print(render(convs, replies, known))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            json.dump({"replies": replies}, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
