#!/bin/bash
# run.sh PROGRAM DATA: everything that shows whether the limits hold
set -u
p=$1; data=$2; export GLRMASK_UNSTABLE_ENV=1 GLRMASK_PROFILE_BUILD_LIMITS=1 VOCAB=$data/vocab.json
one() { ( ulimit -v 14000000; timeout 60 "$p" "$@" 2>&1; code=$?; [ $code = 0 ] || echo "EXIT $code: $*" ) | grep -v '^\[glrmask/profile\]\[template' | cut -c1-400; }
echo "=== only reading the grammar, 2 MiB stack"
for name in keys:2000 keys:20000 refs:300 refs:1000 refs:3000 refitems:1000 refitems:3000 refany:1000 refany:3000 refall:10 refall:30 refall:300 refall2:10 refall2:20 refall2:40 refany2:10 refany2:20 refany2:30; do one import $name; done
echo "=== with 1 GiB and 5 s"
for mode in static dynamic; do
  for name in ab:18 ab:20 ab:24 keys:2000 row75 row75b refs:900 refs:3000 refall:100 refall2:40 refany2:30 ab:12 ab:16 letters:5000 keys:500 keys:1000 values:20000 maxlength:100000 nested:60 words:12 words:20 pattern:18 pattern:24 sums:12 sums:40; do one case $name $mode 1024 5000; done
done
echo "=== only memory, 1 GiB"
for mode in static dynamic; do for name in ab:24 row75 row75b keys:2000; do one case $name $mode 1024 0; done; done
echo "=== ten at once"
for mode in static dynamic; do one crowd $mode 1024 5000; done
echo "=== ten at once, cap 4"
for mode in static dynamic; do GLRMASK_COMPILE_THREADS=4 one crowd $mode 1024 5000; done
echo "=== threads"
for mode in static dynamic; do for n in 1 8; do GLRMASK_COMPILE_THREADS=4 one threads $mode $n; done; done
echo "=== threads, nothing set"
for mode in static dynamic; do for n in 1 8; do one threads $mode $n; done; done
