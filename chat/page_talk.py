#!/usr/bin/env python3
"""Talk to the chat model and turn its page replies into PDF files. Standard library only.

usage: page_talk.py --bin BIN --model FOLDER [--shown NAME] [--pages FOLDER]

It starts `BIN chat --model FOLDER --max-new-tokens 96 --temperature 0 --json` as a child. You type a line at `you> `, the child
streams its reply to the terminal (its stderr), and its one JSON line per reply tells this program the whole reply. When the reply
is a page (`[pdf: Title] 1. ... 5. ...`), chat/make_pdf.py draws it as PAGES/<title>.pdf, this program says where, and opens it
(`open` on macOS, `xdg-open` on Linux, os.startfile on Windows; NO_OPEN=1 skips that).

A line that asks for a page (it holds "pdf" or "page") always goes to a new child, so that earlier turns cannot crowd the page out
of the model's 128 positions (a reply of up to 96 tokens leaves 32 for the conversation). A child that stops is started again.
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_pdf  # noqa: E402
import page_limits  # noqa: E402

MAX_NEW_TOKENS = str(page_limits.REPLY_TOKENS)
TOO_LONG = "does not fit the model's"   # the words of the real chat's error for a message that is too long
TOO_LONG_LINE = "That is too long for this small model. Say it in fewer words."
PAGE_REQUEST = re.compile(r"\b(pdfs?|pages?|handouts?)\b", re.I)


def is_page_request(line):
    """True when the line asks for a page, in the words the model learned ("make a pdf about ...")."""
    return PAGE_REQUEST.search(line) is not None


def say(text):
    print("== " + text, flush=True)


class Chat:
    """One `chat --json` child: send a line, get back its reply (or the reason there is none)."""

    def __init__(self, binary, model, stderr=None):
        self.child = subprocess.Popen(
            [binary, "chat", "--model", model, "--max-new-tokens", MAX_NEW_TOKENS, "--temperature", "0", "--json"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8", bufsize=1)  # None: the terminal

    def ask(self, line):
        """(reply, None) or (None, why). A child that has stopped, or that answers with an error, gives a reason."""
        try:
            self.child.stdin.write(line + "\n")
            self.child.stdin.flush()
        except (BrokenPipeError, OSError):
            return None, "the model program had stopped"
        answer = self.child.stdout.readline()
        if not answer:
            return None, "the model program stopped without a reply (exit code %s)" % self.wait(1)
        try:
            data = json.loads(answer)
            if "error" in data:
                return None, str(data["error"])
            return str(data["reply"]).strip(), None
        except (ValueError, KeyError, TypeError):
            return None, "the model program sent something that is not a reply: " + answer.strip()[:120]

    def alive(self):
        return self.child.poll() is None

    def wait(self, seconds):
        try:
            return self.child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return None

    def close(self):
        """Ends the child: a goodbye first, then a kill when it does not leave."""
        try:
            self.child.stdin.close()
        except OSError:
            pass
        if self.wait(5) is None:
            self.child.kill()
            self.child.wait()
        self.child.stdout.close()


def open_file(path, platform=None, run=None, startfile=None, env=None):
    """Opens a file with the program of the system. Returns True when a program was asked to; NO_OPEN=1 skips it."""
    env = os.environ if env is None else env
    if env.get("NO_OPEN"):
        return False
    platform = sys.platform if platform is None else platform
    try:
        if platform.startswith("win"):
            (startfile or os.startfile)(path)  # noqa: the name exists on Windows only
        else:
            command = ["open", path] if platform == "darwin" else ["xdg-open", path]
            (run or subprocess.run)(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except (OSError, subprocess.CalledProcessError, AttributeError):
        return False
    return True


def save_page(reply, pages, shown, opener=open_file):
    """Draws the reply as PAGES/<slug>.pdf when it is a page and says where. Returns the path, or None."""
    page = make_pdf.parse_reply(reply)
    if page is None:
        if reply.lstrip().startswith("[pdf"):
            say("That page is not whole (the model stopped before its fifth point), so no PDF was made. Ask again.")
        return None
    title, points = page
    os.makedirs(pages, exist_ok=True)
    path = os.path.join(pages, make_pdf.slug(title) + ".pdf")
    foot = "Text: the chat model in %s. Page: chat/make_pdf.py." % shown
    try:
        make_pdf.write_pdf(path, title, points, foot)
    except (OSError, ValueError) as err:
        say("The page could not be drawn: %s" % err)
        return None
    say("Page written to %s" % path)
    if not opener(path):
        if not os.environ.get("NO_OPEN"):
            say("It did not open by itself: open that file.")
    return path


def talk(binary, model, pages, shown, lines, opener=open_file, stderr=None):
    """The loop: `lines` is the source of typed lines (a file object). Returns the number of pages written."""
    main = None
    written = 0
    try:
        while True:
            print("you> ", end="", flush=True)
            line = lines.readline()
            if not line:
                print()
                break
            line = line.strip()
            if line in ("/exit", "/quit"):
                break
            if not line:
                continue
            if line == "/reset":   # the real chat answers it with no line at all, so it is never sent: a new child starts next time
                if main is not None:
                    main.close()
                    main = None
                say("The conversation is cleared.")
                continue
            if is_page_request(line):
                child = Chat(binary, model, stderr)   # new for every page: the earlier turns cannot crowd it out
                try:
                    reply, why = child.ask(line)
                finally:
                    child.close()
            else:
                if main is not None and not main.alive():
                    main.close()
                    main = None
                    say("The model program had stopped; starting it again.")
                if main is None:
                    main = Chat(binary, model, stderr)
                reply, why = main.ask(line)
                if why is not None:
                    main.close()
                    main = None
            if why is not None:
                if TOO_LONG in why:   # the real chat refuses a message that leaves no room for the reply
                    say(TOO_LONG_LINE)
                else:
                    say("No reply: %s" % why)
                continue
            if save_page(reply, pages, shown, opener) is not None:
                written += 1
    finally:
        if main is not None:
            main.close()
    return written


def main(argv):
    ap = argparse.ArgumentParser(description="Talk to a chat model and turn its pages into PDF files.")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shown", help="the model folder as the guest knows it, for the foot line (default: the folder)")
    ap.add_argument("--pages", default="out/pages")
    args = ap.parse_args(argv)
    try:
        talk(args.bin, args.model, args.pages, args.shown or args.model, sys.stdin)
    except KeyboardInterrupt:
        print()
        return 130
    except OSError as err:
        print("FAIL: could not start the model program: %s" % err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
