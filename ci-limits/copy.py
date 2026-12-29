"""copy.py BEFORE AFTER DATA: main and branch, each with glibc's `rep movsb` copies and without them, on one machine."""
import os, pathlib, shutil, subprocess, sys, json
before, after, data = map(os.path.abspath, sys.argv[1:4]); name = "Snowplow---sp_333_Normalized"
again = shutil.copy(before, before + "-again")
OFF = {"GLIBC_TUNABLES": "glibc.cpu.x86_rep_movsb_threshold=1073741824"}
runs = {"main": (before, {}), "branch": (after, {}), "main again": (again, {}), "main, no rep movsb": (before, OFF), "branch, no rep movsb": (after, OFF)}
lines = open(f"{data}/texts.jsonl", encoding="utf-8").read().splitlines()
open("alone.jsonl", "w", encoding="utf-8").write("\n".join(l for l in lines if json.loads(l)["name"] == name) + "\n")
def timed(file, rounds):
    least = {r: {} for r in runs}; order = list(runs)
    for i in range(rounds):
        for r in order[i % 5:] + order[:i % 5]:
            program, env = runs[r]
            run = subprocess.run([program, "steps", "static", f"{data}/vocab.json", file, "5"], env=os.environ | env, stderr=subprocess.PIPE, text=True, errors="replace")
            if run.returncode: print("EXIT", run.returncode, run.stderr[-400:])
            for l in run.stderr.splitlines():
                p = l.split("\t")
                if p[0] != "STEPS": continue
                now = [int(x) for x in p[4].split()]
                least[r][p[1]] = [min(a, b) for a, b in zip(least[r].get(p[1], now), now)]
    return least
def at(v, share): return v[round(share * (len(v) - 1))]
print(subprocess.run(["ld.so", "--version"], capture_output=True, text=True).stdout.splitlines()[:1])
print(*[l for l in subprocess.run(["/lib64/ld-linux-x86-64.so.2", "--list-tunables"], capture_output=True, text=True).stdout.splitlines() if "rep_movsb" in l or "rep_stosb" in l or "non_temporal" in l], sep="\n")
for file, rounds in (("alone.jsonl", 6), (f"{data}/texts.jsonl", 5)):
    least = timed(file, rounds); base = least["main"]
    keys = [(n, i) for n in sorted(base) for i in range(1, len(base[n]))]
    for r, found in least.items():
        v = sorted(found[n][i] / 1e3 for n, i in keys)
        more = [(found[n][i] - base[n][i]) / 1e3 for n, i in keys]
        print(f"COPY {pathlib.Path(file).stem} {r}: max {v[-1]:.2f}, p99.99 {at(v, .9999):.2f}, p99.9 {at(v, .999):.2f}, p99 {at(v, .99):.2f}, p50 {at(v, .5):.2f} us, sum {sum(v) / 1e3:.2f} ms; against main: {sum(d > 1.5 for d in more)} steps over +1.5 us, {sum(d < -1.5 for d in more)} under -1.5 us; +0.5: {sum(d > .5 for d in more)}, -0.5: {sum(d < -.5 for d in more)} of {len(more)}", flush=True)
