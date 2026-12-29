"""instr.py BEFORE AFTER DATA: instructions per function for some large dynamic builds, one thread."""
import json, os, re, subprocess, sys
before, after, data = map(os.path.abspath, sys.argv[1:])
want = ["Kubernetes---kb_797_Normalized", "Github_hard---o62065", "JsonSchemaStore---traefik-v2", "Github_hard---o9767", "Github_hard---o47197"]
jobs = [line for line in open(f"{data}/schemas.jsonl") if json.loads(line)["name"] in want]
print(len(jobs), "schemas")
open("none.jsonl", "w").close()
open("some.jsonl", "w").writelines(jobs)
env = dict(os.environ, GLRMASK_COMPILE_THREADS="1", RAYON_NUM_THREADS="1")
def count(program, jobs):
    out = "callgrind.out"
    subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", program, "suite", "dynamic", f"{data}/vocab.json", jobs], env=env, check=True, stderr=subprocess.DEVNULL)
    text = subprocess.run(["callgrind_annotate", "--threshold=100", "--show-percs=no", out], stdout=subprocess.PIPE, text=True).stdout
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*([\d,]+)\s+(.*)$", line)
        if not m: continue
        name = re.sub(r"\[[^]]*limits\]|\[[^]]*(before|after)\]", "", m[2].split(":", 1)[-1])
        name = re.sub(r"::h[0-9a-f]{16}|'\d+", "", name).strip()
        found[name] = found.get(name, 0) + int(m[1].replace(",", ""))
    return found
def builds(program):
    all, empty = count(program, "some.jsonl"), count(program, "none.jsonl")
    return {name: all.get(name, 0) - empty.get(name, 0) for name in {*all, *empty}}
a, b = builds(before), builds(after)
total = lambda x: sum(n for name, n in x.items() if not name.startswith("PROGRAM"))
print(f"million instructions: {total(a) / 1e6:.1f} to {total(b) / 1e6:.1f} ({total(b) / total(a) * 100 - 100:+.2f}%)")
names = sorted({*a, *b}, key=lambda name: abs(b.get(name, 0) - a.get(name, 0)), reverse=True)
for name in names[:70]:
    print(f"{(b.get(name, 0) - a.get(name, 0)) / 1e6:+9.2f}  {a.get(name, 0) / 1e6:9.2f} to {b.get(name, 0) / 1e6:9.2f}  {name[:190]}")
