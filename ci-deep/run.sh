#!/bin/bash
# run.sh NAME=COMMIT ..   builds the program on each commit, prints the tables, then profiles
set -eu
here=$PWD; root=$here/deep-out; mkdir -p "$root/out"
export CARGO_TARGET_DIR=$root/target RUSTFLAGS="-C force-frame-pointers=yes"
for pair in "$@"; do
  name=${pair%%=*}; commit=${pair#*=}
  mkdir -p "$root/$name/tree" "$root/$name/run/src"
  git archive "$commit" | tar -xm -C "$root/$name/tree"
  cp ci-deep/src/main.rs "$root/$name/run/src/"; cp ci-deep/Cargo.lock "$root/$name/run/"
  sed "s#TREE#$root/$name/tree#" ci-deep/Cargo.toml.in > "$root/$name/run/Cargo.toml"
  cargo build --release --manifest-path "$root/$name/run/Cargo.toml"
  cp "$root/target/release/deep" "$root/out/deep-$name"
done
sudo sysctl -q kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0
sudo apt-get install -y -qq "linux-tools-$(uname -r)" linux-tools-common > /dev/null
cd "$root/out"; sha256sum deep-*
for pair in "$@"; do name=${pair%%=*}; echo "=== $name"; ./deep-$name table | tee table-$name.txt; done
for pair in "$@"; do
  name=${pair%%=*}
  for grammar in "schema integer|number" "schema integer|boolean" "inline I | F" "automaton"; do for mode in static dynamic; do
    file="$name-$(echo "$grammar" | tr -dc 'a-zA-Z')-$mode"
    perf record -q -e cpu-clock -F 1999 --call-graph fp -o p.data ./deep-$name loop "$grammar" $mode 2>/dev/null
    perf report -i p.data --no-children --no-inline -g none --stdio 2>/dev/null | grep -v '^#' | grep -v '^$' | sed -n 1,30p > "$file.flat"
    perf report -i p.data --children --no-inline -g none --stdio 2>/dev/null | grep -v '^#' | grep -v '^$' | sed -n 1,60p > "$file.children"
    echo "--- $file"; head -12 "$file.flat" | cut -c1-200
  done; done
done
rm -f p.data
