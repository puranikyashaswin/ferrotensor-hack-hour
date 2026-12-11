#!/usr/bin/env python3
"""A fake `ferrotensor chat --json` for the page talk tests. It keeps a conversation like the real one and records what it did.

Behaviour (one line of stdin is one message):
  - the reply is "Hello! I am Ferro, you said TEXT", streamed to stderr and sent as one JSON line on stdout;
  - a message with "pdf" in it gets a whole page, but a child that has already answered more than FAKE_LIMIT messages (default 3)
    cuts the page after the third point, as a model whose conversation crowds out the page would;
  - "refuse me pdf" gets the fixed refusal; "/reset" clears the count; "die" ends the process with no reply;
  - "toolong" gets {"error": ...} and exit code 2, as chat does when the newest message does not fit.
Every start and every message is appended to the file FAKE_LOG as one JSON line.
"""
import json
import os
import sys

PAGE = ("[pdf: Hack Hour] 1. We start with a model that knows nothing. 2. Every laptop trains its own chat model. "
        "3. The loss falls as the model learns to reply. 4. Then each model learns the style of its owner. "
        "5. Everyone goes home with a model they trained.")
REFUSAL = "I can write a page only on what I learned. Try the hack hour, Ferrotensor, Rust, training, tokens or me."


def log(entry):
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def main():
    args = sys.argv[1:]
    log({"start": args, "pid": os.getpid()})
    limit = int(os.environ.get("FAKE_LIMIT", "3"))
    answered = 0
    for line in sys.stdin:
        text = line.strip()
        log({"pid": os.getpid(), "message": text})
        if text == "/reset":
            answered = 0
            continue
        if not text:
            continue
        if text == "die":
            sys.exit(1)
        if text == "toolong":
            print(json.dumps({"error": "the message does not fit the model's 128 positions with --max-new-tokens 96"}), flush=True)
            sys.exit(2)
        if "pdf" in text:
            reply = REFUSAL if "refuse" in text else PAGE
            if answered > limit and "refuse" not in text:
                reply = PAGE.split(" 4. ")[0]
        else:
            reply = "Hello! I am Ferro, you said " + text
        answered += 1
        sys.stderr.write(reply + "\n")
        sys.stderr.flush()
        print(json.dumps({"reply": reply, "prompt_tokens": 9, "cached_tokens": 0, "new_tokens": 12}), flush=True)


if __name__ == "__main__":
    main()
