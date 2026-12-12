#!/usr/bin/env bash
# Part 1, chat version: train a small chat model from random weights on chat rows that this script makes.
# Usage: ./1-chat-train.sh [--name NAME] [--place PLACE] [--out FOLDER]
#   --name   who trained the model; the model says it when asked "who trained you?". Without it the name you gave to ./join.sh is used;
#            when there is none, the script stops and shows the command with --name
#   --place  where it was trained (default: the generator's place)
#   --out    the folder for the model (default: out/chat). It must not exist yet.
# With a Wall (after ./join.sh) it also posts the model's reply to "hi" at step 0, at about a third and two thirds of the steps and at
# the end, and then its reply to "who trained you?". A post never delays or fails the training.
# Prints the loss while it trains, then one result line and the total time.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

STEPS="${STEPS:-977}"
# List S: 9 percent of the rows are talk rows (more hellos, short reactions, nonsense and facts it cannot know). On data seeds 1 to 3 the talk
# probe rose on every seed (148 to 172 of 240) and the chat exam did not fall (194 to 197 of 216). TALK_SHARE=0 makes the data without them.
TALK_SHARE="${TALK_SHARE:-0.09}"
# List S2: 3 percent more of the rows are other ways to ask how the model is. On data seeds 1 to 3 the probe did not fall on any seed
# (63, 56, 53 to 63, 59, 59), "how are you" went from 10 to 21 of 24 and the exam mean from 65.7 to 66.3. HOW_SHARE=0 makes the data without them.
HOW_SHARE="${HOW_SHARE:-0.03}"
# Round 5: 10 percent more of the rows are wide everyday talk: a calm reply to rude words, "is this prewritten", questions about itself
# (how it works, how big, how long it trained, how to train one) and short words such as acha, lol, bro, namaste. On data seeds 1 to 3
# the held-out talk list rose from 34.7 to 47.3 of 64 and the chat exam mean went from 66.3 to 63.3. WIDE_SHARE=0 makes the data without them.
WIDE_SHARE="${WIDE_SHARE:-0.10}"
# Extra pretrain flags and extra gen_chat.py flags for the kit's own tests (for example --save-every 50, --rows 2000). Not meant for attendees.
PRETRAIN_ARGS="${PRETRAIN_ARGS:-}"
CHAT_DATA_ARGS="${CHAT_DATA_ARGS:-}"
T0=$SECONDS

usage() {
  echo "usage: ./1-chat-train.sh [--name NAME] [--place PLACE] [--out FOLDER]"
  echo "  STEPS=N ./1-chat-train.sh ...   sets the number of steps (default 977)"
}
GEN_ARGS=()
NAME_ARG=""
OUT_ARG="out/chat"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --name|--place|--out)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "$1 needs a value."; }
      case "$1" in
        --name) NAME_ARG="$2" ;;
        --place) GEN_ARGS+=(--place "$2") ;;
        --out) OUT_ARG="$2" ;;
      esac
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option $1." ;;
  esac
done
case "$OUT_ARG" in /*) OUT="$OUT_ARG" ;; *) OUT="$KIT/$OUT_ARG" ;; esac
DATA="$KIT/out/chat-data"

need_python
# The name goes into the training rows, so it comes first: the generator's own default name must never reach a guest's model.
[ -n "$NAME_ARG" ] || { wall_on && NAME_ARG="$(kit_py name)"; } || true
[ -n "$NAME_ARG" ] || die "no name for the model yet. Run ./join.sh YOURNAME first, or run: ./1-chat-train.sh --name YOURNAME"
GEN_ARGS+=(--name "$NAME_ARG")
kit_lock "./1-chat-train.sh"
# The cheap refusals come first, so that nothing is made or trained before a person is told what to fix.
[ ! -e "$OUT" ] || die "$OUT already exists, and training never overwrites a model. Delete it ('rm -rf $OUT') or choose another folder with --out NAME."
[ -f "$KIT/chat/gen_chat.py" ] && [ -f "$KIT/chat/exam.json" ] || die "chat/gen_chat.py or chat/exam.json is missing, so the chat data cannot be made. Get the kit again."
BIN="$(find_bin)"
need_chat_rows "$BIN"

say "Data: making the chat rows (about 120,000 short exchanges, made on this laptop)"
rm -rf "$DATA"
# Talking comes first: the rows hold no page requests unless CHAT_DATA_ARGS="--pages-share 0.05 --pages-refuse-part 0.30" says so
# (H4: page rows lowered the chat exam by about 3 points on every data seed, so they are an option, not the default).
# shellcheck disable=SC2086  # CHAT_DATA_ARGS is a list of flags
python3 -I "$KIT/chat/gen_chat.py" --out "$DATA" --seed 1 --pages-share 0 --talk-share "$TALK_SHARE" --how-share "$HOW_SHARE" --wide-share "$WIDE_SHARE" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} $CHAT_DATA_ARGS > "$KIT/out/chat-data.txt" 2>&1 \
  || die "making the chat data failed. Last lines: $(tail -n 3 "$KIT/out/chat-data.txt")"
[ -s "$DATA/chat.jsonl" ] || die "the data step wrote no chat.jsonl in out/chat-data."
head -n 1 "$KIT/out/chat-data.txt"

say "Training: $STEPS steps on out/chat-data/chat.jsonl, about $((STEPS * 216 / 1000)) s on an M2 MacBook Air. The loss should fall from about 5 to under 1."
say "A slower laptop needs longer: let it run. If it is still training when part two starts, the organiser has a finished model on a stick: ./1-chat-rescue.sh FOLDER."
wall_feed "$OUT/metrics.jsonl" pretrain
# The Wall shows the model's reply to "hi" while it trains: step 0, and a saved checkpoint at about a third and two thirds
# of the steps. The replies come from a copy of each checkpoint in out/chat-live, never from OUT, so training is not touched.
SAVE_ARGS=""
if wall_on; then
  case " $PRETRAIN_ARGS " in *" --save-every "*) ;; *) SAVE_ARGS="--save-every $(( (STEPS + 2) / 3 ))" ;; esac
fi
rm -rf "$KIT/out/chat-live" "$KIT/out/chat-live.log"
wall_live "$OUT" "$BIN" "$KIT/out/chat-live" "$STEPS" "hi"
# shellcheck disable=SC2086  # PRETRAIN_ARGS and SAVE_ARGS are lists of flags
run_child "$BIN" pretrain --data "$DATA/chat.jsonl" --out "$OUT" --tokenizer bpe --vocab-size 2048 \
  --context 128 --seq-len 128 --batch-size 32 --warmup-steps 50 --grad-clip 1 --seed 1 \
  --layers 4 --hidden 256 --heads 4 --lr 1e-3 --max-steps "$STEPS" --loss-on response $SAVE_ARGS $PRETRAIN_ARGS --json \
  > "$KIT/out/chat-train.json" || die "pretrain failed. Last lines of stdout: $(tail -c 300 "$KIT/out/chat-train.json")"
wall_feed_stop
rm -rf "$KIT/out/chat-live"

[ -f "$OUT/model.safetensors" ] || die "pretrain ended without a model in $OUT."
# ./3-page-talk.sh reads this: does the data of this model hold page requests?
if grep -qF '"response": "[pdf:' "$DATA/chat.jsonl"; then echo yes > "$OUT/page-rows.txt"; else echo no > "$OUT/page-rows.txt"; fi
first="$(kit_py get "$KIT/out/chat-train.json" first_loss)"
final="$(kit_py get "$KIT/out/chat-train.json" final_loss)"
secs="$(kit_py get "$KIT/out/chat-train.json" seconds)"
params="$(kit_py get "$KIT/out/chat-train.json" parameters)"
steps_done="$(kit_py get "$KIT/out/chat-train.json" steps)"
[ -n "$first" ] && [ -n "$final" ] || die "no loss in out/chat-train.json"
# The last reply to "hi" carries the last step. The reply to "who trained you?" carries no step: it marks the model as finished.
wall_ask "$OUT" "$BIN" "hi" "$steps_done"
wall_ask "$OUT" "$BIN" "who trained you?"
echo
echo "CHAT-TRAIN loss $first -> $final ($params parameters, $steps_done steps, training $secs s)"
echo "Elapsed: $((SECONDS - T0)) s. Next: ./1-chat-talk.sh"
