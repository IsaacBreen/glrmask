"""probe_walk.py ROUNDS: with and without token groups on 700 schemas; one json line for each lexer with 700 states or more."""
import collections, json, pathlib, random, subprocess, sys
files = sorted(pathlib.Path("bench/maskbench/data").glob("*.json"))
names = open("left.txt").read().split() + [p.stem for p in random.Random(11).sample(files, 700)]
with open("many.jsonl", "w") as f:
    for n in dict.fromkeys(names): f.write(json.dumps({"name": n, "schema": json.load(open(f"bench/maskbench/data/{n}.json"))["schema"]}) + "\n")
T = collections.defaultdict(lambda: float("inf")); W = {}
def run(c, data):
    p = subprocess.run([f"builds/{c}/first-mask", "static", "data/vocab.json", data], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    walk = curve = None
    for l in p.stdout.splitlines():
        if l.startswith("WALK"): walk = l.split()[1:]; continue
        if l.startswith("CURVE"): curve = l.split()[1:]; continue
        if "\t" not in l: continue
        n, ms = l.split("\t")
        if ms != "-":
            T[n, c] = min(T[n, c], float(ms))
            if c == "on" and walk and (n not in W or float(walk[0]) < float(W[n][0][0])): W[n] = (walk, curve)
        walk = curve = None
run("on", "many.jsonl")
large = {n for n, w in W.items() if int(w[0][1]) >= 700}
open("large.jsonl", "w").write("".join(l for l in open("many.jsonl") if json.loads(l)["name"] in large))
T.clear(); W.clear()
for r in range(int(sys.argv[1])):
    for c in ("on", "off") if r % 2 else ("off", "on"): run(c, "large.jsonl")
for n in sorted(W): print("data", json.dumps([n, T[n, "on"], T[n, "off"], *W[n]]))
