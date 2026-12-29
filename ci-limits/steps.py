"""steps.py prepare DATA MASKBENCH COUNT | steps.py BEFORE AFTER DATA ROUNDS MODE
Every commit and mask on the valid examples of the schemas, both programs in turn, least time of each step."""
import json, pathlib, random, shutil, subprocess, sys
if sys.argv[1] == "prepare":
    data, bench, count = sys.argv[2:]
    files = sorted(pathlib.Path(bench).glob("*.json")); some = 0
    with open(f"{data}/texts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for path in sorted(random.Random(29).sample(files, int(count))):
            entry = json.loads(path.read_text(encoding="utf-8"))
            texts = [json.dumps(t["data"], ensure_ascii=False, separators=(", ", ": ")) for t in entry.get("tests", []) if t.get("valid")]
            texts = [t for t in texts if len(t) < 20000][:4]; some += len(texts)
            if texts: f.write(json.dumps(dict(name=path.stem, schema=entry["schema"], texts=texts)) + "\n")
    print(some, "texts"); sys.exit()
before, after, data, rounds, mode = sys.argv[1:]
if after == before: after = shutil.copy(before, before + "-again")
least = {before: {}, after: {}}; said = {before: {}, after: {}}
for i in range(int(rounds)):
    for program in (before, after) if i % 2 == 0 else (after, before):
        run = subprocess.run([program, "steps", mode, f"{data}/vocab.json", f"{data}/texts.jsonl", "5"], stderr=subprocess.PIPE, text=True, errors="replace")
        if run.returncode: print("EXIT", run.returncode, program, run.stderr[-600:])
        for line in run.stderr.splitlines():
            part = line.split("\t")
            if part[0] != "STEPS": continue
            now = [int(x) for x in part[4].split()]; old = least[program].get(part[1], now)
            least[program][part[1]] = [min(a, b) for a, b in zip(old, now)]
            said[program][part[1]] = part[2:4]
differ = [n for n in said[before] if said[before][n] != said[after].get(n)]
whole = sum(a.split("/")[0] == a.split("/")[1] for a, _ in said[after].values())
print(f"STEPS {mode}: {len(said[before])} texts before, {len(said[after])} after, {whole} accepted whole, {len(differ)} differ in masks", differ[:5])
def at(v, share): return v[round(share * (len(v) - 1))]
for what, cut in (("first mask", slice(0, 1)), ("commit and mask", slice(1, None))):
    b, a = (sorted((ns / 1e3, n, step) for n, all in least[p].items() for step, ns in list(enumerate(all))[cut]) for p in (before, after))
    print(f"{mode}, {what}, us, {len(b)} steps: " + ", ".join(f"{label} {at(b, s)[0]:.2f} to {at(a, s)[0]:.2f}" for label, s in (("max", 1), ("p99.99", .9999), ("p99.9", .999), ("p99", .99), ("p50", .5))) + f", sum {sum(a_[0] for a_ in a) / sum(b_[0] for b_ in b) - 1:+.1%}")
    print("   slowest before:", ", ".join(f"{us:.2f} {n} step {step}" for us, n, step in b[:-6:-1]))
    print("   slowest after: ", ", ".join(f"{us:.2f} {n} step {step}" for us, n, step in a[:-6:-1]))
    more = sorted(((least[after][n][step] - ns) / 1e3, ns / 1e3, n, step) for n, all in least[before].items() if n in least[after] for step, ns in list(enumerate(all))[cut] if step < len(least[after][n]))
    print("   most more:     ", ", ".join(f"+{d:.2f} on {us:.2f} {n} step {step}" for d, us, n, step in more[:-6:-1]))
