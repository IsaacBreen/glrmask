"""sure.py PROGRAM DATA MODE: does a build count the same bytes with 1, 4 and 10 threads, every time?"""
import os, re, subprocess, sys
program, data, mode = sys.argv[1:]
NAMES = os.environ.get("NAMES", "normal keys:200 ab:12 sums:12 words:12 refs:100 pattern:10 values:500 maxlength:2000 nested:12").split()
THREADS = (1, 4, 10)
def run(threads, *args):
    env = os.environ | dict(GLRMASK_UNSTABLE_ENV="1", GLRMASK_PROFILE_BUILD_LIMITS="1", VOCAB=f"{data}/vocab.json", GLRMASK_COMPILE_THREADS=str(threads))
    done = subprocess.run([program, *map(str, args)], env=env, stderr=subprocess.PIPE, text=True, errors="replace")
    if done.returncode: print("EXIT", done.returncode, threads, args, done.stderr[-500:])
    return done.stderr.splitlines()
def counted(lines): return [int(m[1]) for m in (re.search(r"\[build_limits\] bytes=(\d+)", line) for line in lines) if m]
bad = 0
for name in NAMES:
    bytes_of = {t: counted(run(t, "same", name, mode, 20, 1 << 50)) for t in THREADS}
    every = sorted({b for some in bytes_of.values() for b in some})
    print(f"SURE {mode} {name}: " + ", ".join(f"{t} threads {min(b)} to {max(b)} bytes in {len(b)} runs" for t, b in bytes_of.items()), "| THE SAME" if len(every) == 1 else f"| DIFFERENT by {every[-1] / every[0] - 1:.3%}")
    bad += len(every) > 1
    if len(every) > 1:
        for t, b in bytes_of.items(): print("   in order,", t, "threads:", b)
    for limit in (every[-1], every[0] - 1):
        answers = {}
        for t in THREADS:
            for line in run(t, "same", name, mode, 20, limit):
                if line.startswith("SAME "): answers[line[5:]] = answers.get(line[5:], 0) + 1
        print("   limit", limit, answers)
sums = {}
if os.environ.get("NAMES"): sys.exit()
for t in THREADS:
    for again in range(2):
        last = None
        for line in run(t, "suite", mode, f"{data}/vocab.json", f"{data}/schemas.jsonl", 1 << 30):
            found = counted([line])
            if found: last = found[0]
            elif line.startswith("SUITE\t"):
                if last is not None: sums.setdefault(line.split("\t")[1], {}).setdefault(t, []).append(last)
                last = None
differ = {n: s for n, s in sums.items() if len({b for some in s.values() for b in some}) > 1}
spread = lambda s: max(max(b) for b in s.values()) / min(min(b) for b in s.values()) - 1
print(f"SURE {mode} JSONSchemaBench: {len(sums)} schemas built 6 times, {len(differ)} with different sums")
for n in sorted(differ, key=lambda n: -spread(differ[n]))[:15]: print("  ", n, f"{spread(differ[n]):.3%}", differ[n])
