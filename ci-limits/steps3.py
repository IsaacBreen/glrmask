"""steps3.py BEFORE AFTER DATA ROUNDS MODE: like steps.py, but main, branch and main again in turn on one machine, also per schema."""
import shutil, subprocess, sys
before, after, data, rounds, mode = sys.argv[1:]
again = shutil.copy(before, before + "-again")
programs = dict(main=before, branch=after, again=again); names = list(programs)
least = {p: {} for p in names}; said = {p: {} for p in names}
for i in range(int(rounds)):
    for p in names[i % 3:] + names[:i % 3]:
        run = subprocess.run([programs[p], "steps", mode, f"{data}/vocab.json", f"{data}/texts.jsonl", "5"], stderr=subprocess.PIPE, text=True, errors="replace")
        if run.returncode: print("EXIT", run.returncode, p, run.stderr[-600:])
        for line in run.stderr.splitlines():
            part = line.split("\t")
            if part[0] != "STEPS": continue
            now = [int(x) for x in part[4].split()]; old = least[p].get(part[1], now)
            least[p][part[1]] = [min(a, b) for a, b in zip(old, now)]
            said[p][part[1]] = part[2:4]
print("S3 texts", {p: len(said[p]) for p in names}, "masks differ", sum(said["main"][n] != said["branch"].get(n) for n in said["main"]))
def at(v, share): return v[round(share * (len(v) - 1))]
for p in names:
    v = sorted(ns / 1e3 for all in least[p].values() for ns in all[1:])
    print(f"S3 {mode} {p}: max {v[-1]:.2f}, p99.99 {at(v, .9999):.2f}, p99.9 {at(v, .999):.2f}, p99 {at(v, .99):.2f}, p50 {at(v, .5):.2f} us, sum {sum(v) / 1e3:.2f} ms")
schemas = sorted({n.split("#")[0] for n in least["main"]})
total = lambda p, s: sum(sum(all[1:]) for n, all in least[p].items() if n.split("#")[0] == s) / 1e3
for p in ("branch", "again"):
    more = sorted(((total(p, s) / total("main", s) - 1, s) for s in schemas if total("main", s) > 100), reverse=True)
    print(f"S3 {mode} {p}, most more by schema:", ", ".join(f"{d:+.1%} {s} ({total('main', s):.0f} us)" for d, s in more[:8]), "| most less:", ", ".join(f"{d:+.1%} {s}" for d, s in more[:-6:-1]))
    print(f"S3 {mode} {p}, schemas over +5%: {sum(d > .05 for d, _ in more)}, under -5%: {sum(d < -.05 for d, _ in more)} of {len(more)}; sp_333 {total(p, 'Snowplow---sp_333_Normalized') / total('main', 'Snowplow---sp_333_Normalized') - 1:+.1%}")
