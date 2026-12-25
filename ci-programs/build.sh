#!/bin/bash
# build.sh NAME..   programs from one job: main, order (main + ci-programs/order.patch), with48, both (this commit)
set -euo pipefail
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3 CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
here=$PWD; root=$here/programs; mkdir -p "$root/out"
[ "${OS:-}" = Windows_NT ] && { root=$(cygpath -m "$root"); exe=.exe; } || exe=
export CARGO_TARGET_DIR=$root/target
for name in "$@"; do
  case $name in main|order) commit=ffb2be434;; with48) commit=930a808e5;; main60) commit=0e88f56a1;; main65) commit=55f301661871e8225f0ac436fc0eab9093506b82;; both65) commit=HEAD^;; esac
  mkdir -p "$root/$name/tree" "$root/$name/run/src"
  git -c core.autocrlf=false archive "$commit" | tar -xm -C "$root/$name/tree"
  [ "$name" = order ] && (cd "$root/$name/tree" && git init -q . && git -C "$here" show HEAD:ci-programs/order.patch | git apply --whitespace=nowarn - && rm -rf .git)
  cp ci-programs/src/main.rs "$root/$name/run/src/"; cp ci-programs/Cargo.lock "$root/$name/run/"
  sed "s#TREE#$root/$name/tree#" ci-programs/Cargo.toml.in > "$root/$name/run/Cargo.toml"
  cargo build --release --manifest-path "$root/$name/run/Cargo.toml"
  cp "$root/target/release/grow$exe" "$root/out/grow-$name$exe"
  echo "$name $(git rev-parse --short $commit) $(date +%H:%M)" | tee -a "$root/out/versions.txt"
done
cd "$root/out"; sha256sum grow-* | tee sums.txt; [ "$(cut -d' ' -f1 sums.txt | sort -u | wc -l)" = "$#" ]
