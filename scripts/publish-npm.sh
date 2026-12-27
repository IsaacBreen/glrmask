#!/usr/bin/env bash
# Publishes the eight platform packages, then the root package of @glrmask/node, then EXTRA.
#
# Usage: publish-npm.sh VERSION DIST_DIR [EXTRA]...
#
# npm scans every new version before anyone can install it. That mostly takes minutes, but
# can take hours. So all platform packages are uploaded first and waited for together. The root
# comes last: installing it must find every platform package. Run it again after a stop:
# versions that are already public are skipped.
set -euo pipefail
version="$1"
dist="$2"
shift 2
registry=https://registry.npmjs.org/
wait_minutes="${NPM_WAIT_MINUTES:-300}"
pause="${NPM_PAUSE_SECONDS:-30}"
npm_tag=latest
if [[ "$version" == *-rc.* ]]; then npm_tag=next; fi
platforms=(win32-x64-msvc win32-arm64-msvc darwin-x64 darwin-arm64 linux-x64-gnu linux-arm64-gnu linux-x64-musl linux-arm64-musl)

tarball() { printf '%s/%s-%s.tgz' "$dist" "${1/@glrmask\//glrmask-}" "$version"; }

integrity_of() {
  node -e 'const fs=require("node:fs"),c=require("node:crypto");console.log("sha512-"+c.createHash("sha512").update(fs.readFileSync(process.argv[1])).digest("base64"))' "$1"
}

# 0: public, with the bytes of our file. 1: not public yet. Other bytes end the script.
is_public() {
  local got
  got="$(npm view "$1@$version" dist.integrity --prefer-online --fetch-retries=0 --fetch-timeout=15000 --registry="$registry" 2>/dev/null)" || return 1
  if [ -z "$got" ]; then return 1; fi
  if [ "$got" != "$(integrity_of "$(tarball "$1")")" ]; then
    echo "The published $1@$version has other bytes than this build; stopping." >&2
    exit 1
  fi
}

upload() {
  local file log
  file="$(tarball "$1")"
  log="$(mktemp)"
  if is_public "$1"; then echo "Already public: $1@$version"; return 0; fi
  for attempt in 1 2 3; do
    if npm publish "$file" --tag "$npm_tag" --access public --registry="$registry" 2>&1 | tee "$log"; then
      echo "Uploaded: $1@$version"
      return 0
    fi
    # An earlier run uploaded it and npm is still scanning it. The wait compares its bytes.
    if grep -qiE 'cannot publish over (the )?previously (published|staged)' "$log"; then
      echo "npm already has $1@$version; waiting for it."
      return 0
    fi
    echo "Upload $attempt of 3 failed: $1@$version" >&2
    if [ "$attempt" -lt 3 ]; then sleep "$pause"; fi
  done
  return 1
}

wait_for() {
  local missing=("$@") still name
  local end=$((SECONDS + wait_minutes * 60))
  while true; do
    still=()
    for name in "${missing[@]}"; do
      if is_public "$name"; then echo "Public, with the right bytes: $name@$version"; else still+=("$name"); fi
    done
    if [ "${#still[@]}" -eq 0 ]; then return 0; fi
    missing=("${still[@]}")
    if [ "$SECONDS" -ge "$end" ]; then
      echo "Not public after $wait_minutes minutes: ${missing[*]}. Run this again on the same tag later." >&2
      return 1
    fi
    echo "Waiting for npm: ${missing[*]}"
    sleep "$pause"
  done
}

names=("${platforms[@]/#/@glrmask/node-}")
for name in "${names[@]}"; do upload "$name"; done
wait_for "${names[@]}"
for name in '@glrmask/node' "$@"; do
  upload "$name"
  wait_for "$name"
done
