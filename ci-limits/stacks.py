#!/bin/bash
# stacks.sh PROGRAM DATA: what every thread does after the limit has passed
p=$1; export GLRMASK_UNSTABLE_ENV=1 GLRMASK_PROFILE_BUILD_LIMITS=1 VOCAB=$2/vocab.json
look() { # NAME MODE seconds...
  name=$1; mode=$2; shift 2
  if [ $mode = import ]; then "$p" import $name > out.txt 2>&1 & pid=$!; else "$p" case $name $mode 1024 5000 > out.txt 2>&1 & pid=$!; fi
  # the vocabulary comes first; wait for the build threads
  while [ $mode != import ] && kill -0 $pid 2>/dev/null && ! cat /proc/$pid/task/*/comm 2>/dev/null | grep -q glrmask-build; do sleep 0.02; done
  start=$(date +%s%N)
  for at in "$@"; do
    while [ $(( ($(date +%s%N) - start) / 1000000 )) -lt $at ]; do sleep 0.01; done
    kill -0 $pid 2>/dev/null || break
    echo "=== STACK $name $mode at $at ms, $(grep VmRSS /proc/$pid/status)"
    sudo gdb -p $pid -batch -ex "thread apply all bt 45" 2>/dev/null | grep -E "^Thread|^#" | sed -E 's/0x[0-9a-f]+ in //; s/ \(\)( from .*)?$//; s/::h[0-9a-f]{16}//' | grep -v "rayon_core\|std::panic\|core::ops::function\|__rust_\|clone3\|start_thread\|catch_unwind\|std::sys::\|bridge_producer\|rayon::iter" | cut -c1-230
  done
  [ $mode = import ] && kill $pid; wait $pid; grep "CASE\|build_limits" out.txt | cut -c1-300
}
look refany2:30 import 1500 4000 8000
look row75b static 2000 3500 4700
look row75 static 2500 2900
look pattern:18 static 4500 5200 5500
look ab:18 static 1500 3500 4200
