#!/usr/bin/env bash
# Optional: show your run on the room's Wall.
#   Usage: ./join.sh NAME URL      (the organisers give you the URL). Join on the web page OR here, never both.
# It asks the Wall for a row, saves the answer and your name in out/wall.env, and prints exactly what the kit
# will send from then on. If the name is taken, the Wall adds a number and the kit keeps the name the Wall gave.
# Every script then uses that name. The kit sends nothing unless out/wall.env exists. To stop: delete that file.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

[ $# -eq 2 ] || die "usage: ./join.sh NAME URL   (for example ./join.sh ada https://wall.example.org)"
need_python
command -v curl >/dev/null 2>&1 || die "curl is not installed."
NAME="$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-32)"
URL="${2%/}"
case "$NAME" in
  *[A-Za-z0-9]*) ;;
  *) die "the name needs at least one letter or digit (A-Z, a-z, 0-9). Other characters become _." ;;
esac
case "$URL" in
  http://?*|https://?*) ;;
  *) die "the URL must start with http:// or https://" ;;
esac
case "$URL" in
  *[[:space:]\'\"]*) die "the URL has a space or a quote in it." ;;
esac

# One row per kit. out/wall.env is there after an earlier ./join.sh, or after the command that the Wall's web page gives (it
# writes the same file). Read it with grep, never source it. The same URL: say so and send nothing. Another URL: ask the guest
# to delete the file first. Join on the page OR with ./join.sh, never both.
if [ -f "$KIT/out/wall.env" ]; then
  old_url="$(sed -n 's/^WALL_URL=//p' "$KIT/out/wall.env" | head -n 1 | tr -d '\r')"; old_url="${old_url%/}"
  old_name="$(sed -n 's/^WALL_NAME=//p' "$KIT/out/wall.env" | head -n 1 | tr -d '\r')"
  if [ -z "$old_url" ]; then
    die "out/wall.env is there but holds no WALL_URL. To join, delete out/wall.env first, then run ./join.sh again."
  elif [ "$old_url" = "$URL" ]; then
    echo "already joined as ${old_name:-your name} on $URL. To join again under a new name, delete out/wall.env first."
    exit 0
  else
    die "out/wall.env says you already joined as ${old_name:-your name} on $old_url, not on $URL. To join on $URL, delete out/wall.env first, then run ./join.sh again."
  fi
fi

cat <<TXT
Room's screen: $URL
Name: $NAME

What this kit sends to the room's screen, and nothing else:
  now                  your name, once, to ask for a row
  while training       the phase, step, loss, seconds since the start, gradient norm, token count (at most 2 posts a second)
                       the graphics backend (Metal, Vulkan or DX12), once, with the first post
  while training       what your model replies to "hi" at the start, a third of the way, two thirds of the way and at the end,
                       one reply with its step each (first 200 characters)
  when training is done  what your model replies to "who trained you?" (first 200 characters)
  with every post      the kit version (a short text such as kit-v3)

Your files, your data and your model stay on your laptop.
To stop, delete out/wall.env. The kit then behaves exactly as without the room's screen.
TXT

reply="$(kit_py join "$URL" "$NAME")" || exit 1
ID="$(printf '%s' "$reply" | cut -f1)"
TOKEN="$(printf '%s' "$reply" | cut -f2)"
GIVEN="$(printf '%s' "$reply" | cut -f3)"
[ -n "$ID" ] && [ -n "$TOKEN" ] || die "the room's screen gave no row."
# The Wall may have added a number to a taken name. The name it returned is the one every later script uses.
[ -n "$GIVEN" ] || GIVEN="$NAME"

umask 077
tmp="$KIT/out/wall.env.tmp"
printf 'WALL_URL=%s\nWALL_TOKEN=%s\nWALL_NAME=%s\n' "$URL" "$TOKEN" "$GIVEN" > "$tmp"
mv "$tmp" "$KIT/out/wall.env"
echo
if [ "$GIVEN" != "$NAME" ]; then
  echo "The name $NAME was taken, so the room's screen named you $GIVEN. The kit uses $GIVEN from now on."
fi
echo "JOINED as $GIVEN (row $ID). Saved out/wall.env. Run ./1-chat-train.sh next: your model will say $GIVEN trained it."
