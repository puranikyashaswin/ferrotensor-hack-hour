#!/usr/bin/env bash
# Sets up the workshop folder: the ferrotensor binary in ./bin and a GPU check.
# Uses ./offline when it holds the binary, and then needs no network. No sudo, no global installs.
#   ./setup.sh --check     one pass at the table, no download. Runs the binary and the GPU self-check live and says PASS or
#                          MISSING, with one line of what to do, for each thing that ./1-chat-train.sh and ./2-style-train.sh need.
set -euo pipefail
CHECK=0
USAGE="usage: ./setup.sh [--check]"
case "${1:-}" in
  --check) CHECK=1; KIT_READONLY=1 ;;   # lib.sh then does not even create out/
  "") ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac
[ $# -le 1 ] || { echo "$USAGE" >&2; exit 2; }
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

FT_VERSION="${FT_VERSION:-0.7.5}"
REPO="https://github.com/puranikyashaswin/ferrotensor"
T0=$SECONDS
PROBLEMS=0
problem() { echo "FAIL: $*"; PROBLEMS=$((PROBLEMS + 1)); }

# ---- ./setup.sh --check ----
# The check at the table: one pass, no download. Each line is PASS or MISSING with what to do. "Sit with a
# neighbour" is a fix that always works. The binary and the GPU self-check run live; the only thing written is a temp file.
# What a finished step 1 plus step 2 write to this folder was measured on a GPU box: out/ 279 MB (the model 117 MB, the kept
# step 1 model 117 MB, the data), the binary 22 MB. KIT_NEED_MB adds room for the rest.
KIT_NEED_MB=400

# True when the program can train on chat rows. The version number alone cannot tell, because a development build carries the
# number of the release before it, so the help of `pretrain` is read: only a program with chat rows has --loss-on.
can_train_chat() {
  local help
  help="$("$1" pretrain --help 2>&1)" || help=""
  case "$help" in *--loss-on*) return 0 ;; *) return 1 ;; esac
}
CHAT_FIX="get the binary of this hour from an organiser and copy it into bin/ (./setup.sh fetches release $FT_VERSION)."

run_check() {
  local missing=0 bin ver verdict adapter backend devtype checks note tmp free owner pid name
  pass() { echo "PASS     $*"; }
  lack() { echo "MISSING  $*"; missing=$((missing + 1)); }

  # Python: kit.py uses math.prod (new in 3.8) and every step script starts it.
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
    pass "python: $(python3 --version 2>&1)"
  elif command -v python3 >/dev/null 2>&1; then
    lack "python: this is $(python3 --version 2>&1) and the kit needs 3.8 or newer. Fix: install a newer Python 3 from python.org, or sit with a neighbour."
  else
    lack "python: python3 is not installed. Fix: install Python 3.8 or newer from python.org, or sit with a neighbour."
  fi

  # The binary runs
  bin="$(find_bin 2>/dev/null)" || bin=""
  ver=""
  if [ -z "$bin" ]; then
    lack "binary: no ferrotensor binary in bin/, in \$FERROTENSOR or on PATH. Fix: ./setup.sh, or copy the binary from the USB stick into bin/."
  else
    ver="$("$bin" --version 2>/dev/null | head -n 1)" || ver=""
    if [ -z "$ver" ]; then
      lack "binary: $bin does not run on this machine. Fix: delete it and run ./setup.sh, or copy the binary from the USB stick into bin/."
    else
      if can_train_chat "$bin"; then
        pass "binary: $bin ($ver), trains on chat rows"
      else
        lack "binary: $bin ($ver) cannot train on chat rows, its pretrain has no --loss-on. Fix: $CHAT_FIX"
      fi
    fi
  fi

  # The GPU self-check, run now
  if [ -n "$ver" ]; then
    tmp="$(mktemp "${TMPDIR:-/tmp}/kit-info.XXXXXX")" || tmp=""
    if [ -n "$tmp" ]; then
      "$bin" info --check --json > "$tmp" 2>/dev/null || true
      IFS=$'\t' read -r verdict adapter backend devtype checks note < <(kit_py info "$tmp" 2>/dev/null) || true
      rm -f "$tmp"
      if [ "${verdict:-}" = "PASS" ]; then
        pass "gpu: $adapter ($backend, $devtype), $checks kernel checks passed"
      else
        lack "gpu: the self-check did not pass (adapter ${adapter:-none}, ${checks:-0/0} checks). Fix: on Linux install the Vulkan driver (sudo apt-get install -y libvulkan1 mesa-vulkan-drivers); otherwise sit with a neighbour."
      fi
    else
      lack "gpu: could not make a temp file to run the self-check. Fix: free some disk space, or sit with a neighbour."
    fi
  else
    lack "gpu: not checked, the binary does not run. Fix: the binary line above."
  fi

  # Free disk in the kit folder
  free="$(df -Pk "$KIT" 2>/dev/null | awk 'NR == 2 { print int($4 / 1024) }')" || free=""
  case "$free" in
    ''|*[!0-9]*) lack "disk: could not read the free space of this folder. Fix: free some space, or sit with a neighbour." ;;
    *)
      if [ "$free" -ge "$KIT_NEED_MB" ]; then
        pass "disk: $free MB free, the kit needs about $KIT_NEED_MB MB"
      else
        lack "disk: $free MB free here and the kit needs about $KIT_NEED_MB MB. Fix: delete files you do not need (the Downloads folder), or sit with a neighbour."
      fi ;;
  esac

  # A lock that another run left
  if [ -d "$KIT/out/.run.lock" ]; then
    owner="$(cat "$KIT/out/.run.lock/owner" 2>/dev/null || true)"
    pid="${owner%% *}"; name="${owner#* }"
    case "$pid" in ''|*[!0-9]*) pid="" ;; esac
    if [ -n "$pid" ] && kit_running "$pid"; then
      lack "lock: ${name:-a kit script} is running in this folder (pid $pid). Fix: wait for it to end, or press Ctrl-C in its window."
    else
      lack "lock: a stopped run left out/.run.lock behind. Fix: rm -r out/.run.lock"
    fi
  else
    pass "lock: no other kit script is running in this folder"
  fi

  echo
  if [ "$missing" -eq 0 ]; then
    echo "CHECK PASS: ./1-chat-train.sh and ./2-style-train.sh can run here."
  else
    echo "CHECK FAIL: $missing thing(s) missing. Do the fixes above, then run ./setup.sh --check again."
    return 1
  fi
}

if [ "$CHECK" = "1" ]; then run_check; exit $?; fi

cd "$KIT"
need_python
mkdir -p bin out offline

# 1. Which release file fits this machine
os="$(uname -s)"; arch="$(uname -m)"
target=""
case "$os/$arch" in
  Darwin/arm64) target="aarch64-apple-darwin" ;;
  Linux/x86_64) target="x86_64-unknown-linux-gnu" ;;
esac
say "Machine: $os $arch"

# 2. The binary
have_version() { [ -x "$1" ] && "$1" --version 2>/dev/null | grep -q "$FT_VERSION"; }

if have_version "$KIT/bin/ferrotensor"; then
  say "bin/ferrotensor $FT_VERSION is already in place"
elif [ -z "$target" ]; then
  echo "There is no prebuilt ferrotensor $FT_VERSION for $os $arch (Apple silicon Mac and Linux x86_64 have one)."
  if [ "${FT_BUILD:-0}" = "1" ] && command -v cargo >/dev/null 2>&1; then
    say "Building with cargo into ./bin (this takes a few minutes)"
    cargo install ferrotensor-cli --version "$FT_VERSION" --locked --root "$KIT" || die "cargo install failed. Read the error above, or pair with a neighbour."
  elif ! (FERROTENSOR="${FERROTENSOR:-}" find_bin >/dev/null 2>&1); then
    echo "Options: pair with a neighbour, or install Rust from rustup.rs and run:"
    echo "  FT_BUILD=1 ./setup.sh      (puts the binary in ./bin, nothing global)"
    die "no ferrotensor binary for this machine."
  fi
else
  T="ferrotensor-cli-v$FT_VERSION-$target"
  work="$KIT/out/download"
  rm -rf "$work"; mkdir -p "$work"
  if [ -f "$KIT/offline/$T.tar.gz" ]; then
    [ -f "$KIT/offline/$T.tar.gz.sha256" ] || die "offline/$T.tar.gz has no .sha256 next to it. See offline/README.md."
    say "Using the offline copy of $T.tar.gz"
    cp "$KIT/offline/$T.tar.gz" "$KIT/offline/$T.tar.gz.sha256" "$work/"
    if [ "$os" = "Darwin" ]; then xattr -d com.apple.quarantine "$work/$T.tar.gz" 2>/dev/null || true; fi
  else
    command -v curl >/dev/null 2>&1 || die "curl is not installed. Use the offline bundle (offline/README.md)."
    say "Downloading $T.tar.gz with curl"
    curl -fL --retry 2 "${CURL_LIMITS[@]}" -o "$work/$T.tar.gz" "$REPO/releases/download/v$FT_VERSION/$T.tar.gz" \
      || die "the download of $T.tar.gz stopped. Check the Wi-Fi and that release v$FT_VERSION exists, then run ./setup.sh again, or use the offline bundle (see offline/README.md)."
    curl -fL --retry 2 "${CURL_LIMITS[@]}" -o "$work/$T.tar.gz.sha256" "$REPO/releases/download/v$FT_VERSION/$T.tar.gz.sha256" \
      || die "the download of $T.tar.gz.sha256 stopped. Check the Wi-Fi and run ./setup.sh again, or use the offline bundle (see offline/README.md)."
    [ -s "$work/$T.tar.gz" ] && [ -s "$work/$T.tar.gz.sha256" ] \
      || die "the download did not arrive. Check the network, or use the offline bundle (offline/README.md)."
  fi
  want="$(cut -d' ' -f1 < "$work/$T.tar.gz.sha256" | tr -d '[:space:]')"
  got="$(sha256_of "$work/$T.tar.gz")"
  [ -n "$want" ] && [ "$want" = "$got" ] || die "sha256 does not match (published ${want:-empty}, got $got). The file is not trusted: delete out/download and try again."
  say "sha256 matches"
  mkdir -p "$work/unpacked"
  tar xzf "$work/$T.tar.gz" -C "$work/unpacked" || die "could not unpack $T.tar.gz."
  found="$(find "$work/unpacked" -type f -name ferrotensor | head -n 1)"
  [ -n "$found" ] || die "no ferrotensor file inside $T.tar.gz."
  cp "$found" "$KIT/bin/ferrotensor"
  chmod +x "$KIT/bin/ferrotensor"
  if [ "$os" = "Darwin" ]; then xattr -d com.apple.quarantine "$KIT/bin/ferrotensor" 2>/dev/null || true; fi
  rm -rf "$work"
  say "Installed bin/ferrotensor"
fi

BIN="$(find_bin)"
say "Binary: $BIN ($("$BIN" --version 2>&1 | head -n 1))"

# 3. The GPU check
say "GPU check: ferrotensor info --check"
"$BIN" info --check --json > "$KIT/out/info.json" 2> "$KIT/out/info.stderr" && info_exit=0 || info_exit=$?
IFS=$'\t' read -r verdict adapter backend devtype checks note < <(kit_py info "$KIT/out/info.json")
if [ "$info_exit" -eq 0 ] && [ "$verdict" = "PASS" ]; then
  echo "GPU CHECK PASS: $adapter ($backend, $devtype), $checks kernel checks passed. ${note}"
else
  echo "GPU CHECK FAIL: exit $info_exit, adapter ${adapter:-none}, checks ${checks:-0/0}. ${note:-}"
  tail -n 5 "$KIT/out/info.stderr" 2>/dev/null || true
  if [ "$os" = "Linux" ]; then
    echo "On Linux the Vulkan loader and a driver must be installed. On Ubuntu (needs sudo, this script will not run it):"
    echo "  sudo apt-get install -y libvulkan1 mesa-vulkan-drivers"
  fi
  problem "the GPU check did not pass, so training will not work on this machine. Pair with a neighbour."
fi

# 4. The same chat-rows check as ./setup.sh --check: a program that cannot train on chat rows is not a pass
if ! can_train_chat "$BIN"; then
  problem "$BIN ($("$BIN" --version 2>&1 | head -n 1)) cannot train on chat rows, its pretrain has no --loss-on. Fix: $CHAT_FIX"
fi

echo
if [ "$PROBLEMS" -eq 0 ]; then
  echo "SETUP PASS in $((SECONDS - T0)) s. Next: ./join.sh YOURNAME URL if the organisers gave you an address, then ./1-chat-train.sh"
else
  echo "SETUP FAIL: $PROBLEMS problem(s) above, after $((SECONDS - T0)) s."
  exit 1
fi
