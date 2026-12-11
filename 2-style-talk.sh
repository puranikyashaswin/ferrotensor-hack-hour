#!/usr/bin/env bash
# Part 2, chat version: talk to the model that ./2-style-train.sh made. It talks like your card.
# Usage: ./2-style-talk.sh [CARD] [--before | --out FOLDER] [--plain]
#   --before talk to the model of step 1 instead (the copy that step 2 kept in out/chat.step1), to hear the difference
#   CARD     only used to suggest questions (default: the card the model was trained on)
#   --out    the model folder (default: out/chat)
#   --plain  a line-by-line chat instead of the full-screen one (the full screen opens only on a terminal)
# Makes no network call.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { echo "usage: ./2-style-talk.sh [CARD] [--before | --out FOLDER] [--plain]"; }
CARD_ARG=""
OUT_ARG="out/chat"
OUT_GIVEN=0
BEFORE=0
PLAIN=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "--out needs a folder."; }
      OUT_ARG="$2"; OUT_GIVEN=1; shift 2 ;;
    --before) BEFORE=1; shift ;;
    --plain) PLAIN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; die "unknown option $1." ;;
    *)
      [ -z "$CARD_ARG" ] || { usage >&2; die "give one card file, not two ('$CARD_ARG' and '$1')."; }
      CARD_ARG="$1"; shift ;;
  esac
done
[ "$BEFORE" = "0" ] || [ "$OUT_GIVEN" = "0" ] || { usage >&2; die "give --before or --out, not both."; }
if [ "$BEFORE" = "1" ]; then OUT_ARG="out/chat.step1"; fi
case "$OUT_ARG" in /*) MODEL="$OUT_ARG" ;; *) MODEL="$KIT/$OUT_ARG" ;; esac

need_python
BIN="$(find_bin)"
if [ "$BEFORE" = "1" ]; then
  [ -d "$MODEL" ] || die "there is no kept model of step 1 in $MODEL. ./2-style-train.sh keeps it when it runs, so run that first. Before step 2, ./1-chat-talk.sh talks to the model of step 1."
else
  [ -d "$MODEL" ] || die "there is no model in $MODEL. Run ./1-chat-train.sh and then ./2-style-train.sh first (or give the folder with --out)."
fi
[ -f "$MODEL/model.safetensors" ] && [ -f "$MODEL/tokenizer.json" ] \
  || die "$MODEL has no model.safetensors and tokenizer.json, so it is not a finished model. Run ./1-chat-train.sh again."
if [ "$BEFORE" = "0" ]; then
  [ -f "$MODEL/style-card.json" ] \
    || die "$MODEL is the model of step 1: it does not talk like you yet. Run ./2-style-train.sh first (./1-chat-talk.sh talks to the step 1 model)."
  [ -f "$MODEL/style-done.txt" ] \
    || die "step 2 did not finish in $MODEL. Run ./2-style-train.sh again."
fi
[ -z "$CARD_ARG" ] || [ -f "$CARD_ARG" ] || die "there is no card in $CARD_ARG."

if [ "$BEFORE" = "1" ]; then
  asked="hi  |  who trained you?  |  what is your name"   # the model of step 1 knows no card
else
  HINT_CARD="${CARD_ARG:-$MODEL/style-card.json}"
  asked="$(python3 -I "$KIT/chat/card.py" hints "$HINT_CARD" 3 | paste -sd '|' - | sed 's/|/  |  /g' || true)"
fi
say_model "$MODEL" "$OUT_ARG"
PLAIN_FLAG=()
if [ "$PLAIN" = "1" ]; then
  PLAIN_FLAG=(--plain)
  say "Chat with the model in $OUT_ARG. Type a message and press Enter. /exit ends it."
fi
[ -z "$asked" ] || say "Ask it things like: $asked"
# The reply length is always given: chat refuses a model of 128 positions when it keeps its default of 128 new tokens.
# exec: on a terminal the chat takes the screen and the keyboard itself, and Ctrl-C and Ctrl-D reach it directly.
exec "$BIN" chat --model "$MODEL" --max-new-tokens 40 ${PLAIN_FLAG[@]+"${PLAIN_FLAG[@]}"}
