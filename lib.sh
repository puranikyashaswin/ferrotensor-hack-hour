# Shared by the numbered scripts. Source it; do not run it.
# Nothing here uses sudo or installs anything globally, and nothing here touches the network except the Wall helpers below.

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "FAIL: $*" >&2; exit 1; }
say() { echo "== $*"; }

need_python() {
  command -v python3 >/dev/null 2>&1 || die "python3 is not installed. It is only used to read JSON and to talk to the room's screen; any python3 from 3.8 up works."
}

kit_py() { python3 -I "$KIT/kit.py" "$@"; }

# Prints the path of the ferrotensor binary: ./bin first, then $FERROTENSOR, then PATH.
find_bin() {
  if [ -x "$KIT/bin/ferrotensor" ]; then echo "$KIT/bin/ferrotensor"; return; fi
  if [ -x "$KIT/bin/ferrotensor.exe" ]; then echo "$KIT/bin/ferrotensor.exe"; return; fi
  if [ -n "${FERROTENSOR:-}" ] && [ -x "$FERROTENSOR" ]; then echo "$FERROTENSOR"; return; fi
  if command -v ferrotensor >/dev/null 2>&1; then command -v ferrotensor; return; fi
  die "no ferrotensor binary found. Run ./setup.sh first."
}

# need_chat_rows BIN: the program must be able to train on chat rows. A release without them has no --loss-on in pretrain --help
# (the version number alone cannot tell, because a development build carries the number of the release before it).
need_chat_rows() {
  local help
  help="$("$1" pretrain --help 2>&1)" || die "$1 pretrain --help failed, so this program cannot be used. Run ./setup.sh again."
  case "$help" in
    *--loss-on*) return 0 ;;
  esac
  die "this ferrotensor ($("$1" --version 2>&1 | head -n 1)) is too old to train on chat rows: its pretrain has no --loss-on. Use the release the organisers name for this hour (./setup.sh fetches it), or ask an organiser for the binary."
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
  elif command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else die "neither shasum nor sha256sum is installed, so the download cannot be checked."
  fi
}

# The limits of every download of the kit (the release file in setup.sh and the Wall posts): 10 s to connect, and
# a stop after 30 s under 50 KB/s, so that a weak Wi-Fi ends in one clear line instead of a hang.
CURL_LIMITS=(--connect-timeout 10 --speed-limit 50000 --speed-time 30)

# ---- Optional Wall feed ----
# Nothing below does anything unless out/wall.env exists (made by ./join.sh).

wall_on() { [ -f "$KIT/out/wall.env" ]; }

WALL_PIDS=""   # the background helpers, as a space-separated list (an empty array breaks under set -u on bash 3.2)

# wall_feed FILE PHASE: follow FILE (a metrics.jsonl) in the background and post each complete line.
# It posts at most 2 per second, with curl --max-time 2, counts errors, and never touches training.
# KIT_PARENT names this script, so the helper also leaves when the script is gone before it has started.
wall_feed() {
  wall_on || return 0
  command -v curl >/dev/null 2>&1 || { echo "The feed to the room's screen is off: curl is not installed." >&2; return 0; }
  command -v python3 >/dev/null 2>&1 || return 0
  KIT_PARENT=$$ python3 -I "$KIT/kit.py" feed "$1" "$2" &
  WALL_PIDS="$WALL_PIDS $!"
}

# wall_live OUT BIN LIVEDIR TOTAL [MESSAGE]: in the background, post a text for step 0 and for each checkpoint of a running pretrain.
# The text is the reply of the chat model to MESSAGE.
# It stops with wall_feed_stop. The texts are posted at most once per saved checkpoint, and a failure only skips one.
wall_live() {
  wall_on || return 0
  command -v curl >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1 || return 0
  KIT_PARENT=$$ python3 -I "$KIT/kit.py" live "$1" "$2" "$3" "$4" ${5+"$5"} &
  WALL_PIDS="$WALL_PIDS $!"
}

# Stops the helpers. The follower sends the last complete line and prints its error count once. Returns 0.
# Every helper gets the signal first and is waited for afterwards, so that two slow ones take the time of one.
wall_feed_stop() {
  local pid
  for pid in $WALL_PIDS; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in $WALL_PIDS; do wait "$pid" 2>/dev/null || true; done
  WALL_PIDS=""
  return 0
}

# ---- No process left behind ----
# Whatever ends a script (the end, an error, Ctrl-C, a kill, the terminal closing), everything it started ends too:
# the Wall helpers, the binary it is waiting for and the generate calls below that.

KIT_FG=""   # the process the script is waiting for now (see run_child)
KIT_LOCK="" # out/.run.lock while this script holds it (see kit_lock)

# run_child CMD ARGS...: run CMD and wait for it. It runs as a background job and the shell waits with `wait`, because a
# shell that waits for a normal foreground command does not act on a signal until that command ends, which would be too late.
# Redirections on the call apply to CMD. KIT_PARENT lets a kit python script notice when this shell is gone.
run_child() {
  local rc=0
  KIT_PARENT=$$ "$@" &
  KIT_FG=$!
  wait "$KIT_FG" || rc=$?
  KIT_FG=""
  return "$rc"
}

# Prints the pid of every process below the process $1: children, their children and so on.
kit_below() {
  ps -axo pid=,ppid= 2>/dev/null | awk -v root="$1" '
    { kids[$2] = kids[$2] " " $1 }
    function walk(p,   n, list, i) { n = split(kids[p], list, " "); for (i = 1; i <= n; i++) { print list[i]; walk(list[i]) } }
    END { walk(root) }'
}

# True when the process $1 runs (a zombie, which is only waiting to be collected, does not count).
kit_running() {
  local state
  kill -0 "$1" 2>/dev/null || return 1
  state="$(ps -o stat= -p "$1" 2>/dev/null)" || return 1
  case "$state" in Z*|"") return 1 ;; esac
  return 0
}

# The exit trap: ask everything below this shell to stop, give it 3 s, force what is left, then free the run lock.
# Keeps the exit status.
kit_cleanup() {
  local rc=$? pids pid i alive
  trap - EXIT INT TERM HUP
  pids="$KIT_FG $WALL_PIDS $(kit_below "$$")"
  for pid in $pids; do kill -TERM "$pid" 2>/dev/null || true; done
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
    alive=""
    for pid in $pids; do if kit_running "$pid"; then alive="$alive $pid"; fi; done
    [ -n "$alive" ] || break
    sleep 0.1
  done
  for pid in $alive; do kill -KILL "$pid" 2>/dev/null || true; done
  [ -z "$KIT_LOCK" ] || rm -rf "$KIT_LOCK"   # last: a new run must not start while the old binary can still write to out/
  exit "$rc"
}

# A signal ends the script through the exit trap above. The codes are the usual ones: 128 plus the signal number.
kit_signal() { echo "Stopped by $1. Everything this run started is stopped too." >&2; exit "$2"; }
trap kit_cleanup EXIT
trap 'kit_signal INT 130' INT
trap 'kit_signal TERM 143' TERM
trap 'kit_signal HUP 129' HUP

# kit_lock SCRIPT: one numbered script at a time in this folder, because they share out/. The lock is the folder
# out/.run.lock (mkdir is atomic) holding the pid and the name of its owner. It is removed when the script ends. A lock whose
# owner is gone (killed without a chance to clean up) is taken over, so it never blocks for good.
kit_lock() {
  local dir="$KIT/out/.run.lock" owner="" pid="" name="" tries wait_for_owner
  for tries in 1 2 3; do
    if mkdir "$dir" 2>/dev/null; then
      printf '%s %s\n' "$$" "$1" > "$dir/owner"
      KIT_LOCK="$dir"
      return 0
    fi
    for wait_for_owner in 1 2 3 4 5; do [ -s "$dir/owner" ] && break; sleep 0.2; done   # the owner is writing its pid
    owner="$(cat "$dir/owner" 2>/dev/null || true)"
    pid="${owner%% *}"; name="${owner#* }"
    case "$pid" in ''|*[!0-9]*) pid="" ;; esac
    if [ -n "$pid" ] && kit_running "$pid"; then
      die "$name is already running in this folder (pid $pid). Wait for it to end, or press Ctrl-C in its window, then run $1 again. If nothing is running (a stale lock after a crash), delete out/.run.lock and run $1 again."
    fi
    rm -rf "$dir"
  done
  die "could not take the run lock $dir. Delete that folder if no kit script is running."
}

# say_model FOLDER SHOWN: one line that names the chat model a talk script loaded: the model of step 1, or the styled one of step 2
# (the folder holds style-card.json). SHOWN is the folder as the guest knows it, for example out/chat.
say_model() {
  if [ -f "$1/style-card.json" ]; then
    say "Model loaded: the styled model of step 2 (it talks like your card), from $2"
  else
    say "Model loaded: the model of step 1 (trained from scratch, not styled), from $2"
  fi
}

# wall_ask MODEL BIN MESSAGE [STEP]: ask the chat model MESSAGE and post its reply as a sample (with STEP when given, else without).
# Does nothing without out/wall.env, and never fails the script.
wall_ask() {
  wall_on || return 0
  command -v curl >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1 || return 0
  python3 -I "$KIT/kit.py" ask "$@" >/dev/null || true
}

# out/ must take a file, or every script would fail later with a message about some other file. A read-only folder and a
# full disk both show here as one line. ./setup.sh --check sets KIT_READONLY=1 and must not change anything.
if [ "${KIT_READONLY:-0}" != "1" ]; then
  mkdir -p "$KIT/out" 2>/dev/null || die "cannot create $KIT/out. The folder is read-only or the disk is full. Free some space or fix the permissions, then run again."
  probe="$KIT/out/.write-test.$$"
  if { head -c 4096 /dev/zero > "$probe"; } 2>/dev/null; then   # the braces catch the shell's own message about a failed redirect
    rm -f "$probe"
  else
    rm -f "$probe" 2>/dev/null || true
    die "cannot write in $KIT/out. The folder is read-only or the disk is full. Free some space or fix the permissions, then run again."
  fi
  unset probe
fi
