#!/usr/bin/env bash
# Part 3, chat version: talk to your model and ask it for a page. It writes the text; a plain program draws the PDF and opens it.
# Usage: ./3-page-talk.sh [--out FOLDER]
#   --out    the model folder (default: out/chat; after ./2-style-train.sh that is the styled model, else the model of step 1)
# Try: make a pdf for the hack hour, what all should i say
# The pages go to out/pages/NAME.pdf. NO_OPEN=1 writes them without opening them. /exit ends it.
# Makes no network call.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { echo "usage: ./3-page-talk.sh [--out FOLDER]"; }
OUT_ARG="out/chat"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "--out needs a folder."; }
      OUT_ARG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option $1." ;;
  esac
done
case "$OUT_ARG" in /*) MODEL="$OUT_ARG" ;; *) MODEL="$KIT/$OUT_ARG" ;; esac

need_python
BIN="$(find_bin)"
[ -d "$MODEL" ] || die "there is no model in $MODEL. Run ./1-chat-train.sh first (or give the folder with --out)."
[ -f "$MODEL/model.safetensors" ] && [ -f "$MODEL/tokenizer.json" ] \
  || die "$MODEL has no model.safetensors and tokenizer.json, so it is not a finished model. Run ./1-chat-train.sh again."
[ "$(kit_py chat-kind "$MODEL")" = "rows" ] \
  || die "$MODEL was trained on a text file, so it cannot write a page. Run ./1-chat-train.sh to make a chat model."
[ -f "$KIT/chat/page_talk.py" ] && [ -f "$KIT/chat/make_pdf.py" ] && [ -f "$KIT/chat/page_limits.py" ] || die "chat/page_talk.py, chat/make_pdf.py or chat/page_limits.py is missing from the kit."

say_model "$MODEL" "$OUT_ARG"
PAGES_FIX="CHAT_DATA_ARGS=\"--pages-share 0.05 --pages-refuse-part 0.30\" ./1-chat-train.sh --name YourName --out out/chat-pages, then ./3-page-talk.sh --out out/chat-pages"
case "$(cat "$MODEL/page-rows.txt" 2>/dev/null || true)" in
  no) say "This model was trained without page rows, so it will not write a page. To train one that does: $PAGES_FIX" ;;
  yes) ;;
  *) say "This model has no page-rows.txt, so it is not known whether it can write a page (a model from a stick has none). If it will not, train one that does: $PAGES_FIX" ;;
esac
say "Ask it for a page, for example: make a pdf for the hack hour, what all should i say"
say "The PDF goes to out/pages and opens by itself. /exit ends it."
# Not exec: the program keeps its own children, and a reply for a page starts a new one.
python3 -I "$KIT/chat/page_talk.py" --bin "$BIN" --model "$MODEL" --shown "$OUT_ARG" --pages "$KIT/out/pages"
