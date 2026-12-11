#!/usr/bin/env python3
"""The talk probe: 80 everyday messages that a guest types first, 8 of each of 10 kinds (talk_probe.json).

A reply is right when it is, word for word, one of the replies that the generator holds for the topics of the message
(slots filled; "nonsense" is the generator's NONSENSE_REPLIES when it has them). Every wrong reply gets a class:
  other_kind  the reply is a right reply of another kind or topic (a fluent answer to another question)
  near_miss   not a reply of the generator, but at least 85 percent like one of the right replies of this message
  broken      anything else (cut text, repeated words, an error)
Prints one JSON line: the total, the count of each kind, the classes, and every wrong reply with its class.

usage:
  talk_probe.py --bin BIN --model DIR [--gen gen_chat.py] [--name Asha] [--place PLACE] [--size SIZE] [--max-new-tokens 40] [--save OUT.json]
  talk_probe.py --replies OUT.json [--gen ...]     score replies that were saved earlier (no model needed)
"""
import argparse
import difflib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exam = _load("exam_for_talk_probe", os.path.join(HERE, "exam.py"))


def load_probe(path=None):
    with open(path or os.path.join(HERE, "talk_probe.json"), encoding="utf-8") as fh:
        return json.load(fh)


def right_set(gen, msg, name="Asha", place="Hack Summit in Bengaluru", size="about 5 million"):
    """Every reply that counts as right for one probe message under this generator."""
    topics = [t for t in msg["topics"] if t != "nonsense"]
    out = exam.right_replies(gen, {"topics": topics}, name, place, size)
    if "nonsense" in msg["topics"]:
        out |= {exam.fill(r, name, place, size) for r in getattr(gen, "NONSENSE_REPLIES", [])}
    return out


def known_replies(gen, name, place, size):
    """Every reply the generator holds, with the label of the topic it belongs to (the first topic wins)."""
    idx = {}
    for key, t in gen.TOPICS.items():
        for r in t["replies"]:
            f = exam.fill(r, name, place, size)
            if "{" not in f:
                idx.setdefault(f, key)
    for r in getattr(gen, "UNKNOWN_REPLIES", []):
        idx.setdefault(exam.fill(r, name, place, size), "unknown")
    for r in getattr(gen, "NONSENSE_REPLIES", []):
        idx.setdefault(exam.fill(r, name, place, size), "nonsense")
    for r in getattr(gen, "NAME_REPLIES_NONE", []):  # the replies to a name ("Nice to meet you! I am Ferro.")
        idx.setdefault(exam.fill(r, name, place, size), "name_intro")
    return idx


def classify(reply, right, known, kind_sets, kind):
    """(class, of): of is the kind or topic whose reply it is, for other_kind; else the closest right reply, for near_miss."""
    if reply in known:
        return "other_kind", known[reply]
    for k, s in kind_sets.items():
        if k != kind and reply in s:
            return "other_kind", k
    best, best_r = 0.0, ""
    for r in right:
        q = difflib.SequenceMatcher(None, reply.lower(), r.lower()).ratio()
        if q > best:
            best, best_r = q, r
    if best >= 0.85:
        return "near_miss", best_r
    return "broken", ""


def score(probe, replies, gen, name="Asha", place="Hack Summit in Bengaluru", size="about 5 million"):
    """replies: {message id: reply}. Returns the summary dict (kinds, total, classes, wrong list)."""
    msgs = probe["messages"]
    sets = {m["id"]: right_set(gen, m, name, place, size) for m in msgs}
    kind_sets = {}
    for m in msgs:
        kind_sets.setdefault(m["kind"], set()).update(sets[m["id"]])
    known = known_replies(gen, name, place, size)
    kinds = {k: {"right": 0, "of": 0} for k in probe["kinds"]}
    wrong, classes = [], {"other_kind": 0, "near_miss": 0, "broken": 0}
    for m in msgs:
        reply = replies[m["id"]].strip()
        kinds[m["kind"]]["of"] += 1
        if reply in sets[m["id"]]:
            kinds[m["kind"]]["right"] += 1
            continue
        cls, of = classify(reply, sets[m["id"]], known, kind_sets, m["kind"])
        classes[cls] += 1
        wrong.append({"id": m["id"], "kind": m["kind"], "text": m["text"], "reply": reply, "class": cls, "of": of})
    return {"total": sum(v["right"] for v in kinds.values()), "of": len(msgs), "kinds": kinds, "classes": classes, "wrong": wrong}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--replies", help="JSON saved by --save: score these replies instead of asking a model")
    ap.add_argument("--gen")
    ap.add_argument("--probe")
    ap.add_argument("--name", default="Asha")
    ap.add_argument("--place", default="Hack Summit in Bengaluru")
    ap.add_argument("--size", default="about 5 million")
    ap.add_argument("--max-new-tokens", default="40")
    ap.add_argument("--save", help="write the replies and the summary as JSON")
    a = ap.parse_args()
    probe, gen = load_probe(a.probe), exam.load_gen(a.gen)
    if a.replies:
        with open(a.replies, encoding="utf-8") as fh:
            replies = json.load(fh)["replies"]
    else:
        if not (a.bin and a.model):
            ap.error("give --bin and --model, or --replies")
        replies = {m["id"]: exam.ask(a.bin, a.model, m["text"], "0", "1", a.max_new_tokens, "chat") for m in probe["messages"]}
    res = score(probe, replies, gen, a.name, a.place, a.size)
    print(json.dumps({"total": res["total"], "of": res["of"], "kinds": res["kinds"], "classes": res["classes"], "wrong": res["wrong"]},
                     ensure_ascii=False))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            json.dump(dict(res, replies=replies), fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
