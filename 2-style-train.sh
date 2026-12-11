#!/usr/bin/env bash
# Part 2, chat version: teach the chat model of step 1 to talk like you, from a card that your own assistant wrote.
# Usage: ./2-style-train.sh [CARD] [--out FOLDER]
#   CARD     the file with the answer of your assistant (default: me.json in this folder). It is cleaned and checked first.
#   --out    the folder of the step 1 model (default: out/chat). Step 2 trains in it and keeps the step 1 model in FOLDER.step1.
# You can change the card and run this again: it always starts from the kept step 1 model.
# Makes no network call. Prints the loss while it trains, then one result line and the command to talk.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

# The measured recipe (CARD.md): the styled rows, fact share 0.20, 743 more steps after the 977 of step 1, which is 0.283 s each
# on the reference laptop. STYLE_STEPS, CHAT_DATA_ARGS and PRETRAIN_ARGS are for the kit's own tests. Not meant for attendees.
STYLE_STEPS="${STYLE_STEPS:-743}"
PRETRAIN_ARGS="${PRETRAIN_ARGS:-}"
CHAT_DATA_ARGS="${CHAT_DATA_ARGS:-}"
FACT_SHARE="0.20"
T0=$SECONDS

usage() { echo "usage: ./2-style-train.sh [CARD] [--out FOLDER]"; }
CARD_ARG=""
OUT_ARG="out/chat"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "--out needs a folder."; }
      OUT_ARG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; die "unknown option $1." ;;
    *)
      [ -z "$CARD_ARG" ] || { usage >&2; die "give one card file, not two ('$CARD_ARG' and '$1')."; }
      CARD_ARG="$1"; shift ;;
  esac
done
CARD="${CARD_ARG:-$KIT/me.json}"
case "$OUT_ARG" in /*) OUT="$OUT_ARG" ;; *) OUT="$KIT/$OUT_ARG" ;; esac
BASE="$OUT.step1"
STYLE="$KIT/out/chat-style"
CLEAN="$KIT/out/card.json"
case "$STYLE_STEPS" in ''|*[!0-9]*|0) die "STYLE_STEPS must be a whole number above 0." ;; esac

need_python
kit_lock "./2-style-train.sh"

# The cheap refusals come first, so that nothing is made or trained before a person is told what to fix.
# 1. The card: take the first JSON object out of the answer, check it, lower what is too high, write the clean card.
[ -f "$CARD" ] || die "there is no card in $CARD. Save the answer of your assistant in a file with that name (chat/CARD-PROMPT.md says how), or give the file: ./2-style-train.sh MYCARD.json"
[ -f "$KIT/chat/card.py" ] && [ -f "$KIT/chat/gen_chat.py" ] || die "chat/card.py or chat/gen_chat.py is missing, so the card cannot be used. Get the kit again."
rm -f "$CLEAN"
python3 -I "$KIT/chat/card.py" prepare "$CARD" "$CLEAN" > "$KIT/out/card-notes.txt" 2> "$KIT/out/card-error.txt" \
  || die "$(head -n 1 "$KIT/out/card-error.txt")"
cat "$KIT/out/card-notes.txt"

# 2. The step 1 model: the first time it is out/chat, afterwards the kept copy. A folder with style-card.json was made by step 2.
if [ -f "$OUT/model.safetensors" ] && [ ! -f "$OUT/style-card.json" ]; then
  SRC="$OUT"; FRESH=1
elif [ -f "$BASE/model.safetensors" ]; then
  SRC="$BASE"; FRESH=0
elif [ -e "$OUT" ]; then
  die "$OUT was made by step 2, but the kept copy $BASE is gone. Delete $OUT, run ./1-chat-train.sh again, then run this again."
else
  die "step 1 has not run: there is no model in $OUT. Run ./1-chat-train.sh first."
fi
[ -f "$SRC/tokenizer.json" ] && [ "$(kit_py chat-kind "$SRC")" = "rows" ] \
  || die "$SRC is not a chat model. Step 2 needs the model of ./1-chat-train.sh. Delete $OUT and run ./1-chat-train.sh again."
[ -f "$SRC/trained_weights.safetensors" ] \
  || die "$SRC cannot be trained further (it has no trained_weights.safetensors). Delete $OUT and run ./1-chat-train.sh again."
DONE="$(kit_py get "$SRC/training_state.json" step)"
case "$DONE" in ''|*[!0-9]*) die "$SRC has no readable training_state.json, so it cannot be trained further. Delete $OUT and run ./1-chat-train.sh again." ;; esac
BIN="$(find_bin)"
need_chat_rows "$BIN"

# Keep the step 1 model, then put a fresh copy of it where training happens. Each copy is finished before it replaces anything,
# so a stop at any moment leaves either the old folder or the new one whole.
if [ "$FRESH" = "1" ]; then
  say "Keeping the step 1 model in $BASE"
  rm -rf "$BASE.part"
  cp -a "$OUT" "$BASE.part" || die "could not copy $OUT to $BASE. Is the disk full?"
  rm -rf "$BASE"
  mv "$BASE.part" "$BASE"
fi
rm -rf "$OUT.new"
cp -a "$BASE" "$OUT.new" || die "could not copy $BASE to $OUT. Is the disk full?"
cp "$CLEAN" "$OUT.new/style-card.json"
rm -rf "$OUT"
mv "$OUT.new" "$OUT"

say "Data: restyling the chat rows by your card (about 120,000 short exchanges, made on this laptop)"
rm -rf "$STYLE"
# shellcheck disable=SC2086  # CHAT_DATA_ARGS is a list of flags
python3 -I "$KIT/chat/gen_chat.py" --card "$CLEAN" --out "$STYLE" --seed 1 --pages-share 0 --fact-share "$FACT_SHARE" $CHAT_DATA_ARGS \
  > "$KIT/out/chat-style.txt" 2>&1 \
  || die "making the styled data failed. Last lines: $(tail -n 3 "$KIT/out/chat-style.txt")"
[ -s "$STYLE/chat.jsonl" ] || die "the data step wrote no chat.jsonl in out/chat-style."
head -n 1 "$KIT/out/chat-style.txt"

TOTAL=$((DONE + STYLE_STEPS))
say "Training: $STYLE_STEPS more steps on out/chat-style/chat.jsonl, about $((STYLE_STEPS * 283 / 1000)) s on an M2 MacBook Air. The loss should stay low and steady."
# shellcheck disable=SC2086  # PRETRAIN_ARGS is a list of flags
run_child "$BIN" pretrain --data "$STYLE/chat.jsonl" --out "$OUT" --tokenizer bpe --vocab-size 2048 \
  --context 128 --seq-len 128 --batch-size 32 --warmup-steps 50 --grad-clip 1 --seed 1 \
  --layers 4 --hidden 256 --heads 4 --lr 1e-3 --max-steps "$TOTAL" --loss-on response --resume $PRETRAIN_ARGS --json \
  > "$KIT/out/style-train.json" || {
  # A model folder holds the full path of the folder it was made in, so a kit that was moved or renamed after step 1 cannot go on.
  if grep -q 'model_path' "$KIT/out/style-train.json" 2>/dev/null; then
    die "the model of step 1 was made in another folder, so it cannot be trained further here. Run ./1-chat-train.sh again in this folder, then run this again. Do not move or rename the kit folder between the steps."
  fi
  die "pretrain failed. Last lines of stdout: $(tail -c 300 "$KIT/out/style-train.json"). Run ./2-style-train.sh again: it starts again from the kept step 1 model."
}

[ -f "$OUT/model.safetensors" ] || die "pretrain ended without a model in $OUT."
# ./3-page-talk.sh reads this: do the data of this model hold page requests (those of step 1 count too)?
if grep -qF '"response": "[pdf:' "$STYLE/chat.jsonl" || [ "$(cat "$BASE/page-rows.txt" 2>/dev/null)" = yes ]; then echo yes > "$OUT/page-rows.txt"; else echo no > "$OUT/page-rows.txt"; fi
first="$(kit_py get "$KIT/out/style-train.json" first_loss)"
final="$(kit_py get "$KIT/out/style-train.json" final_loss)"
secs="$(kit_py get "$KIT/out/style-train.json" seconds)"
[ -n "$first" ] && [ -n "$final" ] || die "no loss in out/style-train.json"
result="STYLE-TRAIN loss $first -> $final ($STYLE_STEPS more steps after the $DONE of step 1, training $secs s)"
printf '%s\n' "$result" > "$OUT/style-done.txt"
echo
echo "$result"
asked="$(python3 -I "$KIT/chat/card.py" hints "$CLEAN" 3 | paste -sd '|' - | sed 's/|/  |  /g' || true)"
[ -z "$asked" ] || echo "Ask it things like: $asked"
echo "To change your card, edit it and run ./2-style-train.sh again. Step 1's model is kept in $BASE."
echo "Elapsed: $((SECONDS - T0)) s. Next: ./2-style-talk.sh"
