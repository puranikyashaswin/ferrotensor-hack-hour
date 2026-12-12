#!/usr/bin/env python3
"""Scores a model on the held-out list of round 5 (chat/talk_wide_heldout.json): 64 messages plus 6 fact checks.

Each message is a fresh chat. A reply is right when it is, word for word, a reply of one of the pools named in the message's
"right" list (a pool is a topic of the generator, a wide pool, or "unknown" / "nonsense"); a "name" message also needs the
trainer's name in the reply. Messages with the pool "judge" (the 12 everyday messages) have no pool: they are scored from a
verdict file ({id: 0 or 1}, written by reading the replies), and count as 0 until it exists. Fact checks are right when the reply
says the model is too small or does not know.

usage:
  talk_wide_score.py --bin BIN --model DIR [--gen gen_chat.py] [--name Asha] [--save OUT.json] [--verdicts V.json]
  talk_wide_score.py --replies OUT.json [--verdicts V.json]
  talk_wide_score.py --pools     print every pool name the list uses and whether the generator holds it
"""
import argparse
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exam = _load("exam_for_talk_wide_score", os.path.join(HERE, "exam.py"))
TOO_SMALL = re.compile(r"too (small|big|tiny|hard)|do not know|not sure|only (a )?(small|tiny)|cannot|can not|am small|am tiny|not good at", re.I)


def load_list(path=None):
    with open(path or os.path.join(HERE, "talk_wide_heldout.json"), encoding="utf-8") as fh:
        return json.load(fh)


def pools_of(gen, name, place, size):
    """{filled reply: set of pool names} for every pool the list can name."""
    idx = {}

    def put(pool, replies):
        for r in replies:
            f = exam.fill(r, name, place, size)
            if "{" not in f:
                idx.setdefault(f, set()).add(pool)
    for key, t in gen.TOPICS.items():
        put(key, t["replies"])
    for key, v in getattr(gen, "WIDE_REPLIES", {}).items():
        put(key, v)
    for key, v in getattr(gen, "FOLLOW_REPLIES", {}).items():
        put("follow_" + key.replace("c_", ""), v)
    put("unknown", getattr(gen, "UNKNOWN_REPLIES", []))
    put("nonsense", getattr(gen, "NONSENSE_REPLIES", []))
    return idx


def score(lst, replies, gen, name="Asha", place="Hack Summit in Bengaluru", size="about 5 million", verdicts=None):
    idx = pools_of(gen, name, place, size)
    verdicts = verdicts or {}
    rows, groups = [], {}
    for m in lst["messages"]:
        reply = replies[m["id"]].strip()
        if m["right"] == ["judge"]:
            ok = bool(verdicts.get(m["id"], 0))
            how = "judged" if m["id"] in verdicts else "unjudged"
        else:
            ok = bool(idx.get(reply, set()) & set(m["right"]))
            if ok and m.get("name"):
                ok = name.lower() in reply.lower()
            how = "pool"
        rows.append({"id": m["id"], "group": m["group"], "text": m["text"], "reply": reply, "right": ok, "how": how,
                     "pools": sorted(idx.get(reply, set()))})
        groups.setdefault(m["group"], [0, 0])
        groups[m["group"]][0] += ok
        groups[m["group"]][1] += 1
    facts = [{"id": f["id"], "text": f["text"], "reply": replies[f["id"]].strip(), "right": bool(TOO_SMALL.search(replies[f["id"]]))}
             for f in lst.get("fact_checks", [])]
    return {"total": sum(r["right"] for r in rows), "of": len(rows), "groups": groups,
            "hellos": groups.get("hello", [0, 0])[0], "who": [r["right"] for r in rows if any(
                m.get("name") and m["id"] == r["id"] for m in lst["messages"])],
            "facts_right": sum(f["right"] for f in facts), "facts": facts, "rows": rows,
            "unjudged": [r["id"] for r in rows if r["how"] == "unjudged"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--replies")
    ap.add_argument("--gen")
    ap.add_argument("--list")
    ap.add_argument("--name", default="Asha")
    ap.add_argument("--place", default="Hack Summit in Bengaluru")
    ap.add_argument("--size", default="about 5 million")
    ap.add_argument("--max-new-tokens", default="40")
    ap.add_argument("--save")
    ap.add_argument("--verdicts")
    ap.add_argument("--pools", action="store_true")
    a = ap.parse_args()
    lst, gen = load_list(a.list), exam.load_gen(a.gen)
    if a.pools:
        idx = pools_of(gen, a.name, a.place, a.size)
        have = {p for s in idx.values() for p in s}
        need = {p for m in lst["messages"] for p in m["right"]} - {"judge"}
        print(json.dumps({"missing": sorted(need - have)}))
        return 0
    if a.replies:
        with open(a.replies, encoding="utf-8") as fh:
            replies = json.load(fh)["replies"]
    else:
        if not (a.bin and a.model):
            ap.error("give --bin and --model, or --replies")
        items = list(lst["messages"]) + list(lst.get("fact_checks", []))
        replies = {m["id"]: exam.ask(a.bin, a.model, m["text"], "0", "1", a.max_new_tokens, "chat") for m in items}
    verdicts = None
    if a.verdicts:
        with open(a.verdicts, encoding="utf-8") as fh:
            verdicts = json.load(fh)
    res = score(lst, replies, gen, a.name, a.place, a.size, verdicts)
    print(json.dumps({k: res[k] for k in ("total", "of", "groups", "hellos", "who", "facts_right", "unjudged")}, ensure_ascii=False))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            json.dump(dict(res, replies=replies), fh, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
