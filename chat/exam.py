#!/usr/bin/env python3
"""Scores a Ferro chat model on exam.json: 72 messages in 6 classes of 12, none of them in the training file.

A reply counts as right when it is, word for word, a training reply of one of the message's right topics (slots filled:
{name}, {place}, {size}, {user}), or when it matches the message's own pattern. Wrong replies are printed.

usage:
  exam.py --bin BIN --model DIR [--gen gen_chat.py] [--name Asha] [--place PLACE] [--size SIZE]
          [--temperature 0] [--seed 1] [--ask generate|chat] [--max-new-tokens 40] [--all] [--save OUT.json] [--name-probe]
  exam.py --replies OUT.json ...        score replies that were saved earlier (no model needed)

--ask says how the model is asked. `generate` (the default) sends "User: <text>", a line break and "Bot:" to `generate --raw` and keeps the
first line of the text: it fits a model that was trained on a plain text file. `chat` sends the message to `chat --json`
(one fresh process per message) and keeps the whole reply: it fits a model that was trained on chat rows.
--gen names the generator whose replies are "right" (default: the one next to this file). Right topics that the
generator does not have are skipped, so a model trained on older data is scored against what its data could say.
--name-probe asks "my name is <name>" for the 30 unseen names and for 30 training names and counts the replies
that carry the name (exact template, and loosely: the name appears anywhere in the reply).
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_gen(path=None):
    """Imports a generator file by path (without putting its folder on sys.path)."""
    path = path or os.path.join(HERE, "gen_chat.py")
    spec = importlib.util.spec_from_file_location("gen_chat_for_exam", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_exam(path=None):
    with open(path or os.path.join(HERE, "exam.json"), encoding="utf-8") as fh:
        return json.load(fh)


def fill(r, name, place, size, user=None):
    r = r.replace("{name}", name).replace("{place}", place).replace("{size}", size)
    return r if user is None else r.replace("{user}", user)


def right_replies(gen, msg, name="Asha", place="Hack Summit in Bengaluru", size="about 5 million"):
    """The set of replies that count as right for one exam message under this generator."""
    out = set()
    for key in msg["topics"]:
        if key == "unknown":
            raw = list(getattr(gen, "UNKNOWN_REPLIES", []))
        elif key == "name_intro":
            fn = getattr(gen, "name_reply_set", None)
            raw = list(fn(msg.get("name", "")) if fn else [])
        else:
            raw = list(gen.TOPICS[key]["replies"]) if key in gen.TOPICS else []
            # A greeting plus a question is answered with the opener and the first sentence of the topic reply.
            openers = getattr(gen, "OPENERS", {})
            if key in gen.TOPICS and hasattr(gen, "first_sentence"):
                raw += [o + " " + gen.first_sentence(r) for o in openers.values() for r in gen.TOPICS[key]["replies"]]
        for r in raw:
            f = fill(r, name, place, size, msg.get("name"))
            if "{" not in f:
                out.add(f)
    return out


def judge(msg, reply, right):
    """True when the reply is right. The pattern is searched without regard to case."""
    if reply in right:
        return True
    return bool(msg.get("pattern")) and re.search(msg["pattern"], reply, re.I) is not None


def score(exam, replies, gen, name="Asha", place="Hack Summit in Bengaluru", size="about 5 million"):
    """replies: {message id: reply}. Returns the rows and the per-class counts."""
    rows = []
    for m in exam["messages"]:
        reply = replies[m["id"]].strip()
        right = right_replies(gen, m, name, place, size)
        rows.append({"id": m["id"], "class": m["class"], "text": m["text"], "reply": reply,
                     "right": judge(m, reply, right), "answerable": bool(right) or bool(m.get("pattern")),
                     "topics": m["topics"], "name": m.get("name"), "name_seen": m.get("name_seen")})
    per = {c: {"right": sum(r["right"] for r in rows if r["class"] == c),
               "total": sum(1 for r in rows if r["class"] == c),
               "answerable": sum(r["answerable"] for r in rows if r["class"] == c)} for c in exam["classes"]}
    return rows, per


def name_stats(rows):
    """Among the exam messages that tell a name: replies that are exact right, and replies that contain the name."""
    out = {}
    for seen in (False, True):
        sel = [r for r in rows if r["name"] and r["name_seen"] == seen]
        out["seen" if seen else "unseen"] = {
            "messages": len(sel), "right": sum(r["right"] for r in sel),
            "contain_name": sum(r["name"].lower() in r["reply"].lower() for r in sel)}
    return out


def ask(binary, model, text, temperature="0", seed="1", max_new="40", how="generate"):
    """One reply from the model. how="generate": the text-file way. how="chat": through `chat --json`, a fresh process."""
    if how == "chat":
        return ask_chat(binary, model, text, temperature, seed, max_new)
    full = "User: %s\nBot:" % text
    cmd = [binary, "generate", "--model", model, "--raw", "--prompt", full, "--max-new-tokens", max_new,
           "--temperature", str(temperature), "--seed", str(seed), "--json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        t = json.loads(r.stdout)["text"]
    except (ValueError, KeyError):
        return "ERROR rc=%d %s" % (r.returncode, (r.stdout + r.stderr)[-200:].replace("\n", " "))
    if t.startswith(full):
        t = t[len(full):]
    return t.split("\n")[0].strip()


def ask_chat(binary, model, text, temperature="0", seed="1", max_new="40"):
    """The message goes to `chat --json` on stdin. The reply is the `reply` of the first JSON line on stdout.
    --max-new-tokens is always given: the default (128) is the whole context of a 128-position model, and chat refuses it."""
    cmd = [binary, "chat", "--model", model, "--max-new-tokens", str(max_new), "--temperature", str(temperature),
           "--seed", str(seed), "--json"]
    r = subprocess.run(cmd, input=text + "\n", capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    try:
        return json.loads(lines[0])["reply"].strip()
    except (ValueError, KeyError, IndexError, TypeError):
        return "ERROR rc=%d %s" % (r.returncode, (r.stdout + r.stderr)[-200:].replace("\n", " "))


def name_probe(binary, model, exam, gen, args, n=30):
    """'my name is <name>' for the unseen names and for n training names. Returns counts for each group."""
    train_names = list(getattr(gen, "TRAIN_NAMES", []))
    groups = {"unseen": list(exam["unseen_names"])}
    if train_names:
        step = max(1, len(train_names) // n)
        groups["seen"] = train_names[::step][:n]
    out = {}
    for label, names in groups.items():
        exact = loose = 0
        samples = []
        for nm in names:
            reply = ask(binary, model, "my name is " + nm, args.temperature, args.seed, args.max_new_tokens, args.ask)
            msg = {"topics": ["name_intro"], "name": nm}
            ok = judge(msg, reply, right_replies(gen, msg, args.name, args.place, args.size))
            exact += ok
            loose += nm.lower() in reply.lower()
            samples.append((nm, reply))
        out[label] = {"names": len(names), "exact": exact, "contain_name": loose, "samples": samples}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--replies", help="JSON file saved by --save: score these instead of asking a model")
    ap.add_argument("--gen")
    ap.add_argument("--exam")
    ap.add_argument("--name", default="Asha")
    ap.add_argument("--place", default="Hack Summit in Bengaluru")
    ap.add_argument("--size", default="about 5 million")
    ap.add_argument("--temperature", default="0")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--ask", choices=["generate", "chat"], default="generate",
                    help="generate: a text-file model through generate --raw (default). chat: a chat-rows model through chat --json")
    ap.add_argument("--max-new-tokens", default="40")
    ap.add_argument("--all", action="store_true", help="print every message with its verdict, not only the wrong ones")
    ap.add_argument("--save", help="write the replies and verdicts as JSON")
    ap.add_argument("--name-probe", action="store_true")
    ap.add_argument("--user-names", choices=["copy", "none"], default="none",
                    help="the setting the model's data was made with (what a right reply to 'my name is X' looks like)")
    a = ap.parse_args()
    exam, gen = load_exam(a.exam), load_gen(a.gen)
    if hasattr(gen, "USER_NAMES"):
        gen.USER_NAMES = a.user_names
    if a.replies:
        with open(a.replies, encoding="utf-8") as fh:
            saved = json.load(fh)
        replies = {r["id"]: r["reply"] for r in saved["rows"]}
    else:
        if not (a.bin and a.model):
            ap.error("give --bin and --model, or --replies")
        replies = {m["id"]: ask(a.bin, a.model, m["text"], a.temperature, a.seed, a.max_new_tokens, a.ask)
                   for m in exam["messages"]}
    rows, per = score(exam, replies, gen, a.name, a.place, a.size)
    total = sum(p["right"] for p in per.values())
    ans = sum(p["answerable"] for p in per.values())
    print("exam: " + ", ".join("%s %d/%d" % (c, per[c]["right"], per[c]["total"]) for c in exam["classes"]) +
          " | total %d/%d (the generator can answer %d of the %d)" % (total, len(rows), ans, len(rows)))
    ns = name_stats(rows)
    print("name messages in the exam: unseen names %d right, %d carry the name, of %d; seen names %d right, %d carry the name, of %d" % (
        ns["unseen"]["right"], ns["unseen"]["contain_name"], ns["unseen"]["messages"],
        ns["seen"]["right"], ns["seen"]["contain_name"], ns["seen"]["messages"]))
    for r in rows:
        if a.all or not r["right"]:
            print("%s %-5s %-10s %-44s | %s%s" % ("RIGHT" if r["right"] else "WRONG", r["id"], r["class"][:10], r["text"], r["reply"],
                                                  "" if r["right"] or r["answerable"] else "   [no right reply in this generator]"))
    probe = None
    if a.name_probe and a.bin and a.model:
        probe = name_probe(a.bin, a.model, exam, gen, a)
        for label, d in probe.items():
            print("name probe, %s names: %d of %d exact, %d of %d carry the name" % (
                label, d["exact"], d["names"], d["contain_name"], d["names"]))
            for nm, rep in d["samples"][:6]:
                print("   my name is %s -> %s" % (nm, rep))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            json.dump({"per_class": per, "total": total, "rows": rows, "name_stats": ns, "name_probe": probe,
                       "temperature": a.temperature, "seed": a.seed, "ask": a.ask}, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
