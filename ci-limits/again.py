#!/bin/bash
# again.sh PROGRAM: the cases of the second cold review: past the limit, with stacks, and builds next to a long one
p=$1; export GLRMASK_UNSTABLE_ENV=1 GLRMASK_PROFILE_BUILD_LIMITS=1
run() { # NAME MODE MIB MS
  /usr/bin/time -f "    real peak %M KB, %e s" timeout 100 "$p" case "$@" 2>&1 | grep "CASE\|build_limits\|memory allocation\|real peak" | sed "s/^/RUN $* | /" | cut -c1-330
}
stacks() { # NAME MODE MIB MS AT...
  ( ulimit -v 14000000; exec timeout 60 "$p" case "$1" "$2" "$3" "$4" ) > /dev/null 2>&1 & pid=$!
  last=0
  for at in "${@:5}"; do
    sleep $((at - last)); last=$at
    child=$(pgrep -P $pid limits || true); [ -n "$child" ] || break
    echo "=== STACK $1 $2 after $at s, $(grep VmRSS /proc/$child/status)"
    sudo gdb -p $child -batch -ex "thread apply all bt 60" 2>/dev/null | grep -E "^Thread|^#" | sed -E 's/0x[0-9a-f]+ in //; s/ \(\)( from .*)?$//; s/::h[0-9a-f]{16}//' | grep -v "syscall ()\|Hash>::hash::<\|^Thread\|rayon_core\|std::panic\|core::ops::function\|__rust_\|clone3\|start_thread\|catch_unwind\|std::sys::\|bridge_producer\|rayon::iter" | cut -c1-200 | head -14
  done
  kill $(pgrep -P $pid) 2>/dev/null; wait $pid 2>/dev/null
}
for part in $2; do case $part in
  words) for mode in static dynamic; do for n in 5000 10000 20000; do run repeat:$n $mode 0 1000; run repeat:$n $mode 256 5000; done; run repeat:1000 $mode 0 0; run repeat:2000 $mode 0 0; done;
         stacks repeat:10000 static 0 1000 3 6 12; stacks repeat:10000 dynamic 0 1000 3 5; stacks repeat:20000 static 256 5000 7 12 20;;
  double) for mode in static dynamic; do for n in 18 22 24; do run double:$n $mode 0 1000; done; run double:16 $mode 0 0; run double:24 $mode 256 0; stacks double:24 $mode 0 1000 3 6 12; done; stacks double:26 static 0 1000 5 20 50;;
  guide) for i in 1 2; do run optional:1000000 static 1024 0; run spaced:300 dynamic 1024 0; run optional:1000000 dynamic 1024 0; run spaced:300 static 1024 0; run repeat:20000 static 1024 0; run repeat:20000 dynamic 1024 0; done;;
  deeper) for mode in static dynamic; do stacks double:28 $mode 0 1000 2 4 6 8; stacks double:28 $mode 256 0 2 4 6; for n in 26 28 30; do run double:$n $mode 0 1000; run double:$n $mode 256 0; done; done;;
  crowd) for i in 1 2; do "$p" crowd static 1024 5000; "$p" crowd dynamic 1024 5000; done;;
  sweep) for mode in static dynamic; do for n in 26 28; do for ms in 500 1000 2000 5000 10000 20000 40000; do run double:$n $mode 0 $ms; done; done; stacks double:26 $mode 0 40000 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 24 28; done;;
  rows) for n in 1000 2000 4000; do run repeat:$n dynamic 8000 0; done;;
  table) for i in 1 2; do for g in repeat:10000 repeat:20000 double:24 double:28 optional:1000000 spaced:300; do for m in static dynamic; do run $g $m 1024 5000; done; done; done;;
  beside) "$p" beside keys:2500 static 0 keys:20 keys:60 keys:1; "$p" beside keys:2500 static 1000 keys:20 keys:60 keys:1; GLRMASK_COMPILE_THREADS=4 "$p" beside keys:2500 static 0 keys:20 keys:60 keys:1; "$p" beside keys:2500 static 0 keys:300;;
esac; done 2>&1 | grep -v "^\[glrmask"
