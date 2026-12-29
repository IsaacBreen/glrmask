"""pop.py SETS MODE FROM TO: random grammars, every setting against main on this machine. Slowest step, and whether all masks are the same."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SETS = [s.split(":", 1) for s in open(sys.argv[1]).read().split() if ":" in s]
MODE, FROM, TO = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs("pop", exist_ok=True)
def run(job):
    (name, knobs), at = job
    out = f"pop/{name}-{at}.jsonl"
    side = "main" if name.startswith("main") else "new"
    subprocess.run([sys.executable, "attack/drive.py", side, MODE, str(at), str(min(at + 20, TO)), out], env=dict(os.environ, KNOBS=knobs), stdout=subprocess.DEVNULL)
    return name, [json.loads(l) for l in open(out)]
got = {}
with ThreadPoolExecutor(4) as pool:
    for name, rows in pool.map(run, [(s, at) for at in range(FROM, TO, 20) for s in SETS]):
        got.setdefault(name, {}).update({r["seed"]: r for r in rows})
top = lambda r: max(r["ns"]) / 1e6 if r.get("ns") else None
main = got["main"]
for name, rows in got.items():
    slow, fast, died, other, bad, tops, worst = 0, 0, [], 0, 0, [], []
    for seed, r in rows.items():
        m = main[seed]
        if "died" in r: died.append(f"{seed}{'' if 'died' in m else '!'}"); continue
        bad += bool(r.get("bad"))
        if "died" in m or not r.get("ns"): continue
        n = min(len(r["sums"]), len(m["sums"]))
        other += r["sums"][:n] != m["sums"][:n]
        k = min(len(r["ns"]), len(m["ns"]))
        a, b = max(r["ns"][:k]) / 1e6, max(m["ns"][:k]) / 1e6
        tops.append(a)
        if a >= 2 * b and a >= 0.3: slow += 1; worst.append((a / b, seed, b, a))
        if b >= 2 * a and b >= 0.3: fast += 1
    tops.sort(); worst.sort(reverse=True)
    q = lambda p: tops[min(len(tops) - 1, int(p * len(tops)))]
    print(f"POP {MODE} {name}: {len(tops)} grammars, slower {slow}, faster {fast}, other masks {other}, bad {bad}, died {' '.join(died) or 'none'}; slowest step max {tops[-1]:.1f} p99 {q(.99):.1f} p90 {q(.9):.2f} p50 {q(.5):.3f} ms; worst " + ", ".join(f"{s}: {b:.1f} to {a:.1f}" for _, s, b, a in worst[:8]), flush=True)
