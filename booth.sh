#!/usr/bin/env bash
# Booth screen: a card that shows when and how the chat model was trained, then the chat; the card returns when the visitor leaves.
# Usage: ./booth.sh [--model DIR] [--plain]
#        ./booth.sh --print-card [--model DIR] [--width N] [--height N]   (prints the card once and exits)
#   --model  the model folder (default: out/chat)
# Needs a trained model: run ./1-chat-train.sh first. Makes no network call.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
need_python
exec python3 -I "$KIT/booth.py" "$@"
