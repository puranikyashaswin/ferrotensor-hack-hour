#!/usr/bin/env python3
"""Scores a model that was trained on card-styled chat data (gen_chat.py --card): sense, voice and facts.

SENSE   the 72 exam messages. A reply is right when it is some restyling (the card's words, fillers, emoji, punctuation) of a
        generic right reply of the message's topics, with the card's facts and identity replies in place of the generic ones
        (card.styled_match). A reply the rule cannot judge can be read by hand: --manual FILE holds {"id": true or false} for
        those, and the printout says how many were read.
VOICE   the share of the 72 replies that follow the card's case rule, carry the card's own word where every right reply
        of the message has a generic word of that class (hello, yes, no, thanks, bye), and leave no generic word behind
        where the card has its own.
FACTS   the held-out question wordings of card_facts_test.jsonl (written by gen_chat.py --card): right when the reply contains the
        fact's value.

usage: card_eval.py --card CARD.json --bin BIN --model DIR [--facts card_facts_test.jsonl] [--ask generate|chat] [--jobs 8]
                    [--manual FILE] [--save OUT.json] [--all] [--questions FILE]
--questions FILE   a JSON object {kind: [question, ...]} (a key that starts with "_" is a note): each question of a kind that the card
                   has is asked, and the reply is right when it contains the fact value. It is a second FACTS score, printed as NATURAL.
       card_eval.py --card CARD.json --replies OUT.json ...      score saved replies, no model
"""
import argparse
import importlib.util
import json
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generics_for(msg, topics, gen, ex, card, place="Hack Summit in Bengaluru", size="about 5 million"):
    """The generic replies (before restyling) that are right for an exam message under this card's topic table."""
    fake = types.SimpleNamespace(TOPICS=topics, UNKNOWN_REPLIES=gen.UNKNOWN_REPLIES, name_reply_set=gen.name_reply_set,
                                 OPENERS=gen.OPENERS, first_sentence=gen.first_sentence)
    return ex.right_replies(fake, msg, card["name"], place, size)


def required_classes(generics, cm, card):
    return [c for c in cm.CLASSES if card["words"].get(c) and generics and all(cm.CLASS_RE[c].search(g) for g in generics)]


def score(card, replies, manual=None, facts=None, fact_replies=None):
    gen, ex, cm = load("gen_chat_for_card_eval", "gen_chat.py"), load("exam_for_card_eval", "exam.py"), load("card_for_eval", "card.py")
    gen.USER_NAMES = "none"
    topics = cm.card_topics(card, gen.TOPICS, gen.EXAM_NORMS, gen.norm, gen.decorated_norms)
    exam = ex.load_exam()
    manual = manual or {}
    rows = []
    for m in exam["messages"]:
        reply = replies[m["id"]].strip()
        gens = generics_for(m, topics, gen, ex, card)
        auto = cm.styled_match(reply, gens, card)
        read = (not auto) and m["id"] in manual
        sense = auto or (read and bool(manual[m["id"]]))
        req = required_classes(gens, cm, card)
        probs = cm.voice_problems(reply, card, req)
        rows.append({"id": m["id"], "class": m["class"], "text": m["text"], "reply": reply, "sense": sense, "auto": auto,
                     "read_by_hand": read, "voice": not probs, "voice_problems": probs, "required": req})
    out = {"sense": sum(r["sense"] for r in rows), "sense_auto": sum(r["auto"] for r in rows),
           "read_by_hand": sum(r["read_by_hand"] for r in rows), "voice": sum(r["voice"] for r in rows), "total": len(rows),
           "rows": rows, "per_class": {c: sum(r["sense"] for r in rows if r["class"] == c) for c in exam["classes"]}}
    if facts is not None:
        fr = []
        for f in facts:
            rep = fact_replies[f["id"]].strip()
            fr.append(dict(f, reply=rep, ok=f["value"].lower() in rep.lower()))
        out["facts_rows"] = fr
        out["facts"] = sum(x["ok"] for x in fr)
        out["facts_total"] = len(fr)
    return out


def natural_rows(card, path):
    """The questions of a {kind: [question, ...]} file, for the kinds that the card has, as fact rows."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    values = {f["kind"]: f["value"] for f in card["facts"]}
    return [{"id": "%s_%d" % (k, i), "kind": k, "value": values[k], "prompt": q}
            for k, qs in raw.items() if not k.startswith("_") and k in values for i, q in enumerate(qs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--replies")
    ap.add_argument("--facts", help="card_facts_test.jsonl")
    ap.add_argument("--ask", choices=["generate", "chat"], default="generate")
    ap.add_argument("--max-new-tokens", default="40")
    ap.add_argument("--temperature", default="0")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--manual")
    ap.add_argument("--save")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--questions")
    a = ap.parse_args()
    cm, ex = load("card_for_eval_main", "card.py"), load("exam_for_card_eval_main", "exam.py")
    card = cm.load(a.card)
    exam = ex.load_exam()
    facts = [json.loads(l) for l in open(a.facts, encoding="utf-8")] if a.facts else None
    natural = natural_rows(card, a.questions) if a.questions else None
    if a.replies:
        saved = json.load(open(a.replies, encoding="utf-8"))
        replies = {r["id"]: r["reply"] for r in saved["rows"]}
        fact_replies = {r["id"]: r["reply"] for r in saved.get("facts_rows", [])}
    else:
        if not (a.bin and a.model):
            ap.error("give --bin and --model, or --replies")

        def ask(text):
            return ex.ask(a.bin, a.model, text, a.temperature, a.seed, a.max_new_tokens, a.ask)
        with ThreadPoolExecutor(a.jobs) as pool:
            rs = list(pool.map(ask, [m["text"] for m in exam["messages"]]))
            replies = {m["id"]: r for m, r in zip(exam["messages"], rs)}
            fact_replies = None
            if facts:
                fs = list(pool.map(ask, [f["prompt"] for f in facts]))
                fact_replies = {f["id"]: r for f, r in zip(facts, fs)}
    nat_replies = None
    if natural and not a.replies:
        with ThreadPoolExecutor(a.jobs) as pool:
            nat_replies = dict(zip([n["id"] for n in natural], pool.map(ask, [n["prompt"] for n in natural])))
    manual = json.load(open(a.manual, encoding="utf-8")) if a.manual else {}
    res = score(card, replies, manual, facts, fact_replies)
    print("SENSE %d/72 (automatic %d, read by hand %d, of which right %d) | VOICE %d/72 = %.0f%%%s" % (
        res["sense"], res["sense_auto"], res["read_by_hand"], sum(r["sense"] for r in res["rows"] if r["read_by_hand"]),
        res["voice"], 100 * res["voice"] / 72,
        " | FACTS %d/%d = %.0f%%" % (res["facts"], res["facts_total"], 100 * res["facts"] / res["facts_total"]) if facts else ""))
    print("per class: " + ", ".join("%s %d" % kv for kv in res["per_class"].items()))
    for r in res["rows"]:
        if a.all or not r["sense"] or not r["voice"]:
            print("%s %s %-5s %-44s | %s %s" % ("S" if r["sense"] else "-", "V" if r["voice"] else "-", r["id"], r["text"], r["reply"],
                                               ",".join(r["voice_problems"])))
    if facts:
        for f in res["facts_rows"]:
            if a.all or not f["ok"]:
                print("%s fact %-10s %-40s | %s (want %s)" % ("F" if f["ok"] else "-", f["kind"], f["prompt"], f["reply"], f["value"]))
    if natural:
        nr = nat_replies if nat_replies is not None else {r["id"]: r["reply"] for r in saved.get("natural_rows", [])}
        res["natural_rows"] = [dict(n, reply=nr[n["id"]].strip(), ok=n["value"].lower() in nr[n["id"]].lower()) for n in natural]
        res["natural"], res["natural_total"] = sum(x["ok"] for x in res["natural_rows"]), len(natural)
        print("NATURAL %d/%d" % (res["natural"], res["natural_total"]))
        for x in res["natural_rows"]:
            if not x["ok"]:
                print("- natural %-9s %-40s | %s (want %s)" % (x["kind"], x["prompt"], x["reply"], x["value"]))
    if a.save:
        json.dump(res, open(a.save, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
