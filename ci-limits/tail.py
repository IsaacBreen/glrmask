"""tail.py BEFORE AFTER DATA NAME: why are the steps of one schema slower? Instructions, page faults, malloc settings, alone or after others."""
import json, os, re, shutil, subprocess, sys
before, after, data = map(os.path.abspath, sys.argv[1:4]); name = sys.argv[4]
again = shutil.copy(before, before + "-again")
programs = dict(main=before, branch=after, again=again)
lines = open(f"{data}/texts.jsonl", encoding="utf-8").read().splitlines()
one = [l for l in lines if json.loads(l)["name"] == name]; assert one
at = lines.index(one[0])
files = {"alone": one, "after 30 others": lines[max(0, at - 30):at + 1], "after all before it": lines[:at + 1]}
for what, some in files.items(): open(what.replace(" ", "-") + ".jsonl", "w", encoding="utf-8").write("\n".join(some) + "\n")
def steps(program, file, passes, env={}):
    run = subprocess.run([program, "steps", "static", f"{data}/vocab.json", file, str(passes)], env=os.environ | env, stderr=subprocess.PIPE, text=True, errors="replace")
    if run.returncode: print("EXIT", run.returncode, run.stderr[-400:])
    return {p[1]: [int(x) for x in p[4].split()] for p in (l.split("\t") for l in run.stderr.splitlines()) if p[0] == "STEPS" and p[1].startswith(name)}
def timed(file, env={}, rounds=6, passes=5):
    least = {p: {} for p in programs}; order = list(programs)
    for i in range(rounds):
        for p in order[i % 3:] + order[:i % 3]:
            for n, now in steps(programs[p], file, passes, env).items():
                least[p][n] = [min(a, b) for a, b in zip(least[p].get(n, now), now)]
    return least
def show(what, least):
    flat = {p: [ns for n in sorted(least[p]) for ns in least[p][n][1:]] for p in least}
    total = {p: sum(v) for p, v in flat.items()}
    more = [(b - a) / 1e3 for a, b in zip(flat["main"], flat["branch"])]
    print(f"TAIL {what}: sum main {total['main'] / 1e3:.0f} us, branch {total['branch'] / total['main'] - 1:+.1%}, again {total['again'] / total['main'] - 1:+.1%}; steps {len(more)}, over +0.5 us {sum(d > .5 for d in more)}, over +1.5 us {sum(d > 1.5 for d in more)}", flush=True)
    return flat
V = {"plain": {}, "never trims, no mmap": {"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=4294967296:glibc.malloc.mmap_threshold=4294967296:glibc.malloc.top_pad=268435456"},
     "one arena": {"GLIBC_TUNABLES": "glibc.malloc.arena_max=1"}, "huge pages": {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1"},
     "no address randomness": None, "one thread": {"GLRMASK_COMPILE_THREADS": "1", "RAYON_NUM_THREADS": "1"}}
for file in files: 
    flat = show(file, timed(file.replace(" ", "-") + ".jsonl", rounds=6 if file == "alone" else 3))
    if file == "alone": first = flat
f = "alone.jsonl"
rows = sorted(zip(first["main"], first["branch"], first["again"], range(len(first["main"]))), key=lambda r: r[0] - r[1])
print("TAIL steps with the largest difference, main / branch / again us:", ", ".join(f"{i}: {a / 1e3:.2f}/{b / 1e3:.2f}/{c / 1e3:.2f}" for a, b, c, i in rows[:25]))
for what, env in V.items():
    if env is None: continue
    show("alone, " + what, timed(f, env, rounds=4))
for p, program in programs.items():
    faults = []
    for passes in (5, 205):
        run = subprocess.run(["/usr/bin/time", "-f", "FAULTS %R %F", program, "steps", "static", f"{data}/vocab.json", f, str(passes)], stderr=subprocess.PIPE, text=True, errors="replace")
        faults.append(int(re.search(r"FAULTS (\d+)", run.stderr)[1]))
    print(f"TAIL page faults per pass, {p}: {(faults[1] - faults[0]) / 200:.2f} ({faults})")
def count(program, passes):
    subprocess.run(["valgrind", "--tool=callgrind", "--cache-sim=yes", "--branch-sim=yes", "--callgrind-out-file=cg.out", program, "steps", "static", f"{data}/vocab.json", f, str(passes)],
        env=os.environ | dict(GLRMASK_COMPILE_THREADS="1", RAYON_NUM_THREADS="1"), check=True, stderr=subprocess.DEVNULL)
    text = subprocess.run(["callgrind_annotate", "--threshold=100", "--show-percs=no", "--show=Ir,D1mr,D1mw,Bcm", "cg.out"], stdout=subprocess.PIPE, text=True).stdout
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*((?:[\d,]+|\.)(?:\s+(?:[\d,]+|\.)){3})\s+(\S.*)$", line)
        if not m: continue
        fn = re.sub(r"::h[0-9a-f]{16}|'\d+|\[[^]]*\]", "", m[2].split(":", 1)[-1]).strip()
        now = [0 if x == "." else int(x.replace(",", "")) for x in m[1].split()]
        found[fn] = [a + b for a, b in zip(found.get(fn, [0] * 4), now)]
    return found
per = {}
for p in ("main", "branch"):
    a, b = count(programs[p], 2), count(programs[p], 12)
    per[p] = {fn: [(y - x) / 10 for x, y in zip(a.get(fn, [0] * 4), b[fn])] for fn in b}
names = sorted({*per["main"], *per["branch"]}, key=lambda fn: -max(per[p].get(fn, [0])[0] for p in per))
for p in per: print(f"TAIL per pass, {p}: Ir, D1mr, D1mw, Bcm", [round(sum(v[i] for fn, v in per[p].items() if not fn.startswith("PROGRAM"))) for i in range(4)])
for fn in names[:45]:
    print("  ", " | ".join(" ".join(f"{x:9.0f}" for x in per[p].get(fn, [0] * 4)) for p in per), fn[:170])
