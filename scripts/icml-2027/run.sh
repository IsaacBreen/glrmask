#!/usr/bin/env bash
# JSONSchemaBench run for the ICML 2027 paper: GLRMask static and dynamic, llguidance and XGrammar on the CFA native harness.
#   scripts/icml-2027/run.sh setup   clone CFA at the pinned commit next to this checkout and apply cfa.patch
#   scripts/icml-2027/run.sh build   build the four runners and the suite driver (release, --locked)
#   scripts/icml-2027/run.sh time    one timing pass of every engine; writes $ROOT/results/<stamp>/
#   scripts/icml-2027/run.sh all     setup, build, time
# Layout: $ROOT/glrmask2 (this checkout) and $ROOT/cfa; the CFA runner depends on ../../../../glrmask2.
# Env: LIMIT (default: all 9,558 schemas), INPUT_DIR (frozen final-jsb-v1 input), RAYON_NUM_THREADS (default 6),
#      CPU_AFFINITY (hex mask, default FFF = the six P-cores of an i7-13620H; "none" = unpinned), BUILD_JOBS (default 4),
#      BENCH_POWER_SCHEME (powercfg GUID used while timing; Balanced is restored afterwards), STAMP.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
glr=$(cd "$here/../.." && pwd -P)
ROOT=${ROOT:-$(dirname "$glr")}
cfa=$ROOT/cfa
CFA_REPO=${CFA_REPO:-https://github.com/IsaacBreen/constraint-framework-analysis.git}
CFA_REV=bef8016d84bbbb613266c037764d7100dd3874aa
FRAMEWORKS=${FRAMEWORKS:-"glrmask glrmask_dynamic llguidance xgrammar2"}
die() { echo "run.sh: $*" >&2; exit 2; }
[[ $glr == "$(cd "$ROOT" && pwd -P)/glrmask2" ]] || die "this checkout must be \$ROOT/glrmask2 (found $glr)"

export CARGO_TARGET_DIR=$cfa/.cache/final-native/target CARGO_INCREMENTAL=0
export CFA_XGRAMMAR_SOURCE_DIR=$cfa/.cache/final-native/xgrammar-source CFA_XGRAMMAR_BUILD_DIR=$cfa/.cache/final-native/xgrammar-build

setup() {
    [[ -d $cfa/.git || -f $cfa/.git ]] || git clone "$CFA_REPO" "$cfa"
    [[ $(git -C "$cfa" rev-parse HEAD) == "$CFA_REV" ]] || git -C "$cfa" checkout --detach "$CFA_REV"
    if git -C "$cfa" apply --reverse --check "$here/cfa.patch" 2>/dev/null; then
        echo "cfa.patch already applied"
    else
        git -C "$cfa" apply "$here/cfa.patch"
    fi
}

build() {
    local jobs=${BUILD_JOBS:-4} spec stop=$ROOT/results/.stop-build-temps
    export CFA_XGRAMMAR_BUILD_JOBS=$jobs
    mkdir -p "$ROOT/results"; rm -f "$stop"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$here/temps.ps1")" -Stop "$(cygpath -w "$stop")" \
        -Out "$(cygpath -w "$ROOT/results/build-temps-$(date +%Y%m%d-%H%M).tsv")" &
    trap 'touch "$stop"' RETURN
    for spec in glrmask_runner:final-jsb-glrmask llguidance_runner:final-jsb-llguidance \
                xgrammar_runner:final-jsb-xgrammar suite_runner:final-native; do
        cargo build --release --locked --manifest-path "$cfa/tools/final_jsb/${spec%%:*}/Cargo.toml" --bin "${spec#*:}" -j "$jobs"
    done
}

pq() { powershell.exe -NoProfile -Command "$1" | tr -d '\r'; }

record_env() {   # $1 = output dir
    local f=$1/environment.txt
    {
        echo "date: $(date -Iseconds)"
        echo "command: $0 time; LIMIT=${LIMIT:-all} FRAMEWORKS=$FRAMEWORKS TIMING_RUNS=1"
        echo "glrmask: $(git -C "$glr" rev-parse HEAD) $(git -C "$glr" describe --always --dirty) branch $(git -C "$glr" rev-parse --abbrev-ref HEAD)"
        echo "cfa: $(git -C "$cfa" rev-parse HEAD); working-tree diff sha256 $(git -C "$cfa" diff HEAD | sha256sum | cut -d' ' -f1); cfa.patch sha256 $(sha256sum < "$here/cfa.patch" | cut -d' ' -f1)"
        echo "llguidance: 1.9.1 rev f0971424ec072d3e4d4196bcc7f31a2f60527df9 (Cargo.lock: $(grep -A1 '^name = "llguidance"' "$cfa/tools/final_jsb/llguidance_runner/Cargo.lock" | tail -1))"
        echo "xgrammar: $(git -C "$CFA_XGRAMMAR_SOURCE_DIR" describe --tags 2>/dev/null) $(git -C "$CFA_XGRAMMAR_SOURCE_DIR" rev-parse HEAD 2>/dev/null)"
        echo "xgrammar compiler: $(grep -E '^CMAKE_CXX_COMPILER:|^CMAKE_GENERATOR:' "$CFA_XGRAMMAR_BUILD_DIR/CMakeCache.txt" 2>/dev/null | tr '\n' ' ')"
        echo "xgrammar flags: $(grep -E '^CMAKE_CXX_FLAGS(_RELEASE)?:' "$CFA_XGRAMMAR_BUILD_DIR/CMakeCache.txt" 2>/dev/null | tr '\n' ' ')"
        echo "xgrammar cache policy: ${CFA_XGRAMMAR_CACHE_POLICY:-per-problem (runner default)}; max threads ${CFA_XGRAMMAR_MAX_THREADS:-unset}"
        echo "rustc: $(rustc -Vv | tr '\n' ' ')"
        echo "cmake: $(cmake --version | head -1)"
        echo "input: $INPUT_DIR manifest sha256 $(sha256sum < "$INPUT_DIR/manifest.json" | cut -d' ' -f1)"
        echo "machine: $(pq "(Get-CimInstance Win32_Processor).Name"); $(pq "'{0} cores / {1} logical' -f (Get-CimInstance Win32_Processor).NumberOfCores, (Get-CimInstance Win32_Processor).NumberOfLogicalProcessors"); RAM $(pq "'{0:N1} GB' -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)")"
        echo "os: $(pq "(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + (Get-CimInstance Win32_OperatingSystem).BuildNumber")"
        echo "power plan while timing: $(powercfg.exe -getactivescheme | tr -d '\r'); max processor state (AC) $(pq "(powercfg /query SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX | Select-String 'Current AC').ToString().Split(':')[-1].Trim()") (0x63 = 99% = turbo boost off)"
        echo "affinity: $AFFINITY_NOW; RAYON_NUM_THREADS=$RAYON_NUM_THREADS; MEMORY_LIMIT_MIB=$MEMORY_LIMIT_MIB"
    } > "$f"
    cat "$f"
}

time_run() {
    [[ -n ${INPUT_DIR:-} && -f $INPUT_DIR/manifest.json ]] || die "set INPUT_DIR to a frozen final-jsb-v1 input (manifest.json)"
    local stamp=${STAMP:-$(date +%Y%m%d-%H%M)} out
    out=$ROOT/results/jsb-$stamp${LIMIT:+-limit$LIMIT}
    mkdir -p "$out"
    local winpid; winpid=$(cat /proc/$$/winpid)
    if [[ ${CPU_AFFINITY:-FFF} != none ]]; then pq "(Get-Process -Id $winpid).ProcessorAffinity = [IntPtr]0x${CPU_AFFINITY:-FFF}"; fi
    AFFINITY_NOW=$(pq "'{0:X}' -f [int64](Get-Process -Id $winpid).ProcessorAffinity")
    export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6} CFA_XGRAMMAR_MAX_THREADS=${CFA_XGRAMMAR_MAX_THREADS:-${RAYON_NUM_THREADS:-6}}
    export NATIVE_NO_BUILD=1 MEMORY_LIMIT_MIB=${MEMORY_LIMIT_MIB:-0} TIMING_RUNS=1 FRAMEWORKS INPUT_DIR OUT_DIR=$out/native
    # Benchmark power plan only while timing; Balanced again on any exit.
    if [[ -n ${BENCH_POWER_SCHEME:-} ]]; then powercfg.exe -setactive "$BENCH_POWER_SCHEME"; trap 'powercfg.exe -setactive SCHEME_BALANCED' EXIT; fi
    # CPU temperature, load and free disk every 30 s until the run ends.
    local stop=$out/.stop-temps
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$here/temps.ps1")" -Stop "$(cygpath -w "$stop")" -Out "$(cygpath -w "$out/temps.tsv")" &
    record_env "$out"
    local t0=$SECONDS rc=0
    (cd "$cfa" && bash tools/final_jsb/run_native.sh jsb) 2>&1 | tee "$out/run.log" || rc=$?
    touch "$stop"
    echo "exit=$rc wall_s=$(( SECONDS - t0 ))" | tee -a "$out/environment.txt"
    return "$rc"
}

case ${1:-} in
    setup) setup ;;
    build) build ;;
    time) time_run ;;
    all) setup; build; time_run ;;
    *) sed -n '2,10p' "$0"; exit 2 ;;
esac
