export GLRMASK_PROFILE_COMPILE=1 GLRMASK_PROFILE_COMPILE_SUMMARY=1 GLRMASK_PROFILE_TEMPLATE_BUILD_BUDGET=1
go() { echo "=== $*"; ( ulimit -v 14000000; timeout 150 env "${@:4}" ./langs $1 probe/$2.glrm $3 2>&1 | cut -c1-700 | head -150 ); }
for g in agda python c; do
  go dynamic $g bytes A=1
  go static $g bytes A=1
  go static $g bytes GLRMASK_GLR_TABLE_CONSTRUCTION=lalr GLRMASK_TEMPLATE_BUILD_BUDGET=5000000000
done
