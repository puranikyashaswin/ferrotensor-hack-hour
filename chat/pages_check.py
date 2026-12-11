#!/usr/bin/env python3
"""Scores a Ferro chat model on the page requests: the model writes a page (a PDF) on request, or refuses.

Standard library only. Four groups, every message asked as a fresh conversation (exam.py's ask, `chat --json`, page_limits.REPLY_TOKENS new tokens):
  pages    36 messages: for each of the 12 topics, the three held-out wordings (never in a training row). Right = the reply is
           word for word the page of the topic: "[pdf: Title] 1. ... 5. ...".
  refusals  6 messages "make a pdf about <subject>" for subjects that are not in the topics and not in the training rows.
           Right = the reply is word for word the fixed refusal.
  refusals_wide  24 messages "make a pdf about <subject>" for 24 more held-out subjects of other kinds (a fruit, a city, a sport, a
           science, an animal ...). Right = the fixed refusal.
  stage     6 spoken, messy wordings. Right = as for pages.
The wordings, subjects and pages come from gen_chat.py (the same file that makes the rows). Prints one JSON object:
  {"pages": {"right": n, "total": 36}, "refusals": {...}, "refusals_wide": {...}, "stage": {...}, "wrong": [{"group", "prompt", "reply", "expected"}, ...]}
with the wrong replies in full.

usage: pages_check.py --bin BIN --model DIR [--gen gen_chat.py] [--temperature 0] [--seed 1] [--max-new-tokens REPLY_TOKENS] [--save OUT.json]
"""
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    """Imports a file by path (the kit's scripts run with python3 -I, which keeps this folder off sys.path)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LIMITS = load("page_limits_for_pages_check", os.path.join(HERE, "page_limits.py"))   # the reply length, one number for this check and page_talk.py


def cases(gen):
    """The 72 (group, message, expected reply) triples. The i-th held-out wording of a topic names the topic by its i-th name."""
    out = []
    for t in gen.PAGE_TOPICS:
        page = gen.page_reply(t)
        for i, w in enumerate(gen.PAGE_CHECK_WORDINGS):
            out.append(("pages", w.replace("{t}", t["names"][i]), page))
    for s in gen.PAGE_CHECK_SUBJECTS:
        out.append(("refusals", gen.PAGE_CHECK_ASK.replace("{t}", s), gen.PAGE_REFUSAL))
    for s in gen.PAGE_CHECK_WIDE:
        out.append(("refusals_wide", gen.PAGE_CHECK_ASK.replace("{t}", s), gen.PAGE_REFUSAL))
    for text, key in gen.PAGE_STAGE:
        out.append(("stage", text, gen.page_reply(gen.page_topic(key))))
    return out


def check(ask, gen):
    """ask(message) -> the model's reply to it in a fresh conversation. Returns the result object."""
    result = {g: {"right": 0, "total": 0} for g in ("pages", "refusals", "refusals_wide", "stage")}
    result["wrong"] = []
    for group, text, expected in cases(gen):
        reply = ask(text).strip()
        result[group]["total"] += 1
        if reply == expected:
            result[group]["right"] += 1
        else:
            result["wrong"].append({"group": group, "prompt": text, "reply": reply, "expected": expected})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen")
    ap.add_argument("--temperature", default="0")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--max-new-tokens", default=str(LIMITS.REPLY_TOKENS))
    ap.add_argument("--save", help="also write the JSON object to this file")
    a = ap.parse_args()
    exam = load("exam_for_pages_check", os.path.join(HERE, "exam.py"))
    gen = load("gen_chat_for_pages_check", a.gen or os.path.join(HERE, "gen_chat.py"))
    result = check(lambda text: exam.ask(a.bin, a.model, text, a.temperature, a.seed, a.max_new_tokens, "chat"), gen)
    text = json.dumps(result, ensure_ascii=False)
    print(text)
    if a.save:
        with open(a.save, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
