#!/usr/bin/env bash
# Part 1, chat version: talk to the model that ./1-chat-train.sh trained.
# Usage: ./1-chat-talk.sh [--out FOLDER] [--plain]
#   --out    the model folder (default: out/chat)
#   --plain  a line-by-line chat instead of the full-screen one (the full screen opens only on a terminal)
# After ./2-style-train.sh the folder out/chat holds the styled model; the model of step 1 is then in out/chat.step1.
# One line says which model was loaded.
# A model trained on chat rows opens in `ferrotensor chat`. A model trained on a text file cannot use the chat command, so it
# is asked in a plain loop: you type a message and the model answers it.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { echo "usage: ./1-chat-talk.sh [--out FOLDER] [--plain]"; }
OUT_ARG="out/chat"
PLAIN=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "--out needs a folder."; }
      OUT_ARG="$2"; shift 2 ;;
    --plain) PLAIN=1; shift ;;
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

say_model "$MODEL" "$OUT_ARG"
KIND="$(kit_py chat-kind "$MODEL")"
if [ "$KIND" = "rows" ]; then
  # The reply length is always given: chat refuses a model of 128 positions when it keeps its default of 128 new tokens.
  PLAIN_FLAG=()
  if [ "$PLAIN" = "1" ]; then
    PLAIN_FLAG=(--plain)
    say "Chat with the model in $OUT_ARG. Type a message and press Enter. /exit ends it."
  fi
  # exec: on a terminal the chat takes the screen and the keyboard itself, and Ctrl-C and Ctrl-D reach it directly.
  exec "$BIN" chat --model "$MODEL" --max-new-tokens 40 ${PLAIN_FLAG[@]+"${PLAIN_FLAG[@]}"}
fi

say "This model was trained on a text file, so it is asked in the plain way. Type a message and press Enter. An empty line ends it."
REPLY_FILE="$KIT/out/chat-talk.$$.json"
while true; do
  printf '> ' >&2
  IFS= read -r line || break
  case "$line" in ""|exit|quit|/exit|/quit) break ;; esac
  prompt="User: $line"$'\n'"Bot:"
  if run_child "$BIN" generate --model "$MODEL" --raw --prompt "$prompt" --max-new-tokens 40 --temperature 0.7 --json \
      > "$REPLY_FILE" 2> "$KIT/out/chat-talk.stderr"; then
    kit_py reply "$REPLY_FILE" "$prompt"
  else
    echo "(the model could not answer: $(tail -n 1 "$KIT/out/chat-talk.stderr"))"
  fi
done
rm -f "$REPLY_FILE"
