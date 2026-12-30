export GLRMASK_PROFILE_COMPILE=1 GLRMASK_PROFILE_COMPILE_SUMMARY=1 GLRMASK_REPORT_ROUTE=1
go() { echo "=== $*"; ( ulimit -v 14000000; timeout 200 env "${@:4}" ./langs $1 probe/$2.glrm $3 2>&1 | cut -c1-700 | head -120 ); }
for g in agda python c javascript rust; do
  go static $g bytes GLRMASK_EXPERIMENT_TERMINAL_ENDED_RESCUE=1 GLRMASK_EXPERIMENT_TERMINAL_ENDED_FIRST=1
done
