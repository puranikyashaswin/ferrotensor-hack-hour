#!/usr/bin/env bash
# Part 1, rescue: a laptop that is too slow for ./1-chat-train.sh takes a finished step 1 model from a stick instead.
# Usage: ./1-chat-rescue.sh FOLDER [--replace]
#          Installs the model in FOLDER as out/chat. Then ./1-chat-talk.sh and ./2-style-train.sh work as if step 1 had run here.
#          It copies, so the stick keeps its folder. A finished out/chat is not overwritten unless you add --replace.
#        ./1-chat-rescue.sh --make FOLDER [--from MODEL]
#          Makes the rescue folder from a finished step 1 model (default: out/chat, or out/chat.step1 after step 2) and
#          prints its size. It leaves out the files that step 2 makes again. FOLDER must not exist yet.
# Makes no network call.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { echo "usage: ./1-chat-rescue.sh FOLDER [--replace]   or   ./1-chat-rescue.sh --make FOLDER [--from MODEL]"; }

# What step 2 needs from a step 1 model. tokens.bin and loss_mask.bin are made again by step 2 from the new rows, so they stay out.
RESCUE_FILES="config.json tokenizer.json model.safetensors trained_weights.safetensors trained_weights.safetensors.state.json trained_weights.safetensors.state.safetensors training_state.json metrics.jsonl"
RESCUE_INIT_FILES="config.json tokenizer.json model.safetensors"

MAKE=0
REPLACE=0
FOLDER=""
FROM=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --make) MAKE=1; shift ;;
    --replace) REPLACE=1; shift ;;
    --from)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { usage >&2; die "--from needs a model folder."; }
      FROM="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; die "unknown option $1." ;;
    *)
      [ -z "$FOLDER" ] || { usage >&2; die "give one folder, not two ('$FOLDER' and '$1')."; }
      FOLDER="$1"; shift ;;
  esac
done
[ -n "$FOLDER" ] || { usage >&2; die "give the folder: the rescue folder to install, or with --make the folder to make."; }
[ "$MAKE" = "1" ] || [ -z "$FROM" ] || { usage >&2; die "--from belongs to --make."; }
[ "$MAKE" = "0" ] || [ "$REPLACE" = "0" ] || { usage >&2; die "--replace belongs to the install, not to --make (the maker never overwrites a folder)."; }
case "$FOLDER" in /*) ;; *) FOLDER="$PWD/$FOLDER" ;; esac
FOLDER="${FOLDER%/}"

# check_complete DIR: print what is missing from a step 1 model folder, one name per line.
missing_in() {
  local dir="$1" name
  for name in $RESCUE_FILES; do [ -f "$dir/$name" ] || echo "$name"; done
  for name in $RESCUE_INIT_FILES; do [ -f "$dir/init/$name" ] || echo "init/$name"; done
}

need_python
kit_lock "./1-chat-rescue.sh"

if [ "$MAKE" = "1" ]; then
  if [ -z "$FROM" ]; then
    FROM="$KIT/out/chat"
    # After step 2 out/chat is the styled model; the step 1 model is the kept copy.
    [ ! -f "$FROM/style-card.json" ] || FROM="$KIT/out/chat.step1"
  else
    case "$FROM" in /*) ;; *) FROM="$PWD/$FROM" ;; esac
  fi
  [ ! -e "$FOLDER" ] || die "$FOLDER already exists, and the maker never overwrites. Delete it or choose another name."
  [ -d "$FROM" ] || die "there is no finished step 1 model in $FROM. Run ./1-chat-train.sh first, or give the folder with --from."
  [ ! -f "$FROM/style-card.json" ] || die "$FROM was trained by step 2. Give the step 1 model: --from ${FROM}.step1"
  absent="$(missing_in "$FROM" | paste -sd ' ' -)"
  [ -z "$absent" ] || die "$FROM is not a finished step 1 model: it has no $absent. Run ./1-chat-train.sh again."
  [ "$(kit_py chat-kind "$FROM")" = "rows" ] || die "$FROM is not a chat model (its tokenizer has no chat tokens)."
  rm -rf "$FOLDER.part"
  mkdir -p "$FOLDER.part/init" || die "could not make $FOLDER. Is the folder writable?"
  for name in $RESCUE_FILES; do cp -p "$FROM/$name" "$FOLDER.part/$name" || die "could not copy $name. Is the disk full?"; done
  for name in $RESCUE_INIT_FILES; do cp -p "$FROM/init/$name" "$FOLDER.part/init/$name" || die "could not copy init/$name. Is the disk full?"; done
  mv "$FOLDER.part" "$FOLDER"
  kb="$(du -sk "$FOLDER" | cut -f1)"
  echo "Rescue folder $FOLDER: $(( (kb + 1023) / 1024 )) MB, from $FROM. On a slow laptop: ./1-chat-rescue.sh $FOLDER"
  exit 0
fi

# Install.
OUT="$KIT/out/chat"
[ -d "$FOLDER" ] || die "there is no folder $FOLDER. Give the rescue folder from the stick."
[ ! -f "$FOLDER/style-card.json" ] || die "$FOLDER was trained by step 2, not by step 1. Give the step 1 folder."
absent="$(missing_in "$FOLDER" | paste -sd ' ' -)"
[ -z "$absent" ] || die "$FOLDER is not a whole rescue folder: it has no $absent. Copy it from the stick again."
[ "$(kit_py chat-kind "$FOLDER")" = "rows" ] || die "$FOLDER is not a chat model (its tokenizer has no chat tokens)."
if [ -e "$OUT" ] && [ "$REPLACE" = "0" ]; then
  if [ -f "$OUT/model.safetensors" ]; then
    die "out/chat already holds a finished model, so nothing was changed. To replace it with the rescue model, run: ./1-chat-rescue.sh $FOLDER --replace"
  fi
  die "out/chat exists but holds no finished model, so nothing was changed. To replace it with the rescue model, run: ./1-chat-rescue.sh $FOLDER --replace"
fi

# Each copy is finished before it replaces anything, so a stop at any moment leaves either the old folder or the new one whole.
rm -rf "$OUT.part"
cp -a "$FOLDER" "$OUT.part" || die "could not copy $FOLDER to $OUT. Is the disk full?"
# The model folder holds the full path of the folder it was made in. Point it at this one, or step 2 refuses to go on.
changed="$(kit_py rescue-paths "$OUT.part" "$OUT")" || { rm -rf "$OUT.part"; die "the saved paths of the model could not be changed. Copy the folder from the stick again."; }
rm -rf "$OUT"
mv "$OUT.part" "$OUT"
echo "Installed the model of $FOLDER as out/chat ($changed saved paths changed). Next: ./1-chat-talk.sh, then ./2-style-train.sh"
