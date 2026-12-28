"""probe_left.py ROUNDS: each program in builds/ in turn; least time to first mask per schema and commit."""
import collections, json, pathlib, subprocess, sys
order = [l.split()[0] for l in open("commits.txt")]; label = dict(l.split(maxsplit=1) for l in open("commits.txt"))
T = collections.defaultdict(lambda: float("inf"))
for r in range(int(sys.argv[1])):
    for c in order if r % 2 == 0 else order[::-1]:
        for m in ("static", "dynamic"):
            for l in subprocess.run([f"builds/{c}/first-mask", m, "data/vocab.json", "left.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines():
                n, ms = l.split("\t")
                if ms != "-": T[m, n, c] = min(T[m, n, c], float(ms))
names = [json.loads(l)["name"] for l in open("left.jsonl")]
for m in ("static", "dynamic"):
    print(m, " ".join(f"{n.split('---')[1][:9]:>9}" for n in names))
    for c in order: print(f"{c[:9]}", " ".join(f"{T[m, n, c]:9.1f}" for n in names), label[c].strip())
