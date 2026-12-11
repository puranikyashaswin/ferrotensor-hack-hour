#!/usr/bin/env bash
# Fills offline/ for the event. Run it once, before the day, on a laptop with a network.
#   ./offline/fill.sh              download what is missing, check every file, write offline/SHA256SUMS
#   DRY_RUN=1 ./offline/fill.sh    print what it would download, and download nothing
#   ./offline/fill.sh --check      check the files that are already there, download nothing
# About 13 MB in total: the two binaries are 6 and 7 MB. The chat model is trained from scratch, so there is no model to fetch.
# Every file is checked against the .sha256 that the release publishes.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT="$(dirname "$HERE")"
cd "$HERE"

# The version comes from setup.sh, so the two cannot drift apart. FT_VERSION=... overrides it.
FT_VERSION="${FT_VERSION:-$(sed -n 's/^FT_VERSION="\${FT_VERSION:-\(.*\)}"$/\1/p' "$KIT/setup.sh")}"
[ -n "$FT_VERSION" ] || { echo "FAIL: could not read FT_VERSION from setup.sh" >&2; exit 1; }
REPO="https://github.com/puranikyashaswin/ferrotensor"
REL="$REPO/releases/download/v$FT_VERSION"

# Release files the room needs. The third has no release file in 0.7.5: it is tried and skipped when missing.
REQUIRED_TARGETS="aarch64-apple-darwin x86_64-unknown-linux-gnu"
OPTIONAL_TARGETS="x86_64-apple-darwin"

DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

say() { echo "== $*"; }
die() { echo "FAIL: $*" >&2; exit 1; }
sha256_of() { shasum -a 256 < "$1" | cut -d' ' -f1; }
fetch() {  # fetch URL FILE: download to FILE.part, then move it into place
  local url="$1" file="$2"
  if [ "$DRY_RUN" = "1" ]; then echo "  would download $url -> offline/$file"; return 0; fi
  curl -fL --retry 3 -C - -o "$file.part" "$url" || die "download failed: $url"
  mv "$file.part" "$file"
}
exists_remote() { curl -fsIL -o /dev/null "$1"; }

if [ "$DRY_RUN" != "1" ] && [ "$CHECK_ONLY" = "0" ]; then
  command -v curl >/dev/null 2>&1 || die "curl is not installed."
fi
command -v shasum >/dev/null 2>&1 || die "shasum is not installed."

# 1. The release tarballs
for target in $REQUIRED_TARGETS $OPTIONAL_TARGETS; do
  T="ferrotensor-cli-v$FT_VERSION-$target"
  optional=0; case " $OPTIONAL_TARGETS " in *" $target "*) optional=1 ;; esac
  say "Binary: $T.tar.gz"
  if [ -f "$T.tar.gz" ] && [ -f "$T.tar.gz.sha256" ] && shasum -a 256 -c "$T.tar.gz.sha256" >/dev/null 2>&1; then
    echo "  already here and the checksum matches"; continue
  fi
  [ "$CHECK_ONLY" = "1" ] && { [ "$optional" = "1" ] && { echo "  not present (optional)"; continue; }; die "$T.tar.gz is missing or does not match its .sha256"; }
  if [ "$DRY_RUN" != "1" ] && ! exists_remote "$REL/$T.tar.gz.sha256"; then
    if [ "$optional" = "1" ]; then echo "  no $target file found at the release (or no network); skipped. Owners of that machine pair with a neighbour."; continue; fi
    die "could not find $T.tar.gz.sha256 at $REL. Check the network, and that release v$FT_VERSION has this file."
  fi
  [ "$DRY_RUN" = "1" ] && [ "$optional" = "1" ] && echo "  (optional: a real run first checks that the release has this file, and skips it when it does not)"
  fetch "$REL/$T.tar.gz" "$T.tar.gz"
  fetch "$REL/$T.tar.gz.sha256" "$T.tar.gz.sha256"
  if [ "$DRY_RUN" != "1" ]; then
    shasum -a 256 -c "$T.tar.gz.sha256" || { rm -f "$T.tar.gz" "$T.tar.gz.sha256"; die "$T.tar.gz does not match its .sha256, so it was deleted"; }
  fi
done

# 2. One checksum list for the whole folder, so a USB copy can be checked: cd offline && shasum -a 256 -c SHA256SUMS
if [ "$DRY_RUN" = "1" ]; then
  echo "  would write offline/SHA256SUMS"
else
  say "Writing SHA256SUMS"
  { ls ./*.tar.gz 2>/dev/null | sed 's|^\./||' | while read -r f; do printf '%s  %s\n' "$(sha256_of "$f")" "$f"; done; } > SHA256SUMS
  shasum -a 256 -c SHA256SUMS > /dev/null || die "SHA256SUMS does not verify."
  echo
  ls -lh ./*.tar.gz* | sed 's|^|  |'
  echo
  echo "OFFLINE FILLED: $(du -sh . | cut -f1) in offline/. Check a copy with: cd offline && shasum -a 256 -c SHA256SUMS"
fi
