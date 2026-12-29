#!/bin/bash
# hang.sh PROGRAM: schemas that unfold without end, with 300 ms and no memory limit; stacks of those that go on
p=$1; export GLRMASK_UNSTABLE_ENV=1 GLRMASK_PROFILE_BUILD_LIMITS=1
for name in any-obj:60 any-str:60 any-keys:60 any-list:60 any-list-str:60 any-prop:60 two-props:60 one-props:60 all-obj:60 all-one:200 keys:6000; do
  for mode in static dynamic; do
    ( ulimit -v 9000000; exec timeout 40 "$p" case $name $mode 0 300 ) > out.txt 2>&1 & pid=$!
    for at in 4 12; do
      sleep $([ $at = 4 ] && echo 4 || echo 8)
      child=$(pgrep -P $pid limits || true); [ -n "$child" ] || break
      echo "=== STACK $name $mode after $at s, $(grep VmRSS /proc/$child/status)"
      sudo gdb -p $child -batch -ex "thread apply all bt 60" 2>/dev/null | grep -E "^Thread|^#" | sed -E 's/0x[0-9a-f]+ in //; s/ \(\)( from .*)?$//; s/::h[0-9a-f]{16}//' | grep -v "rayon_core\|std::panic\|core::ops::function\|__rust_\|clone3\|start_thread\|catch_unwind\|std::sys::\|bridge_producer\|rayon::iter" | cut -c1-200 | head -70
      if [ $at = 12 ]; then sudo kill $child; fi
    done
    wait $pid; echo "HANG $name $mode exit $?"; grep "CASE\|build_limits\|memory allocation" out.txt | cut -c1-300
  done
done
