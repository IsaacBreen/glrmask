"""sweep.py PART PARTS: every version on every grammar, four at a time; then those that stand out again, alone and in turns."""
import subprocess, sys, os, concurrent.futures as cf
part, parts = map(int, sys.argv[1:3]); V = ["base", "small", "pieces"]
def run(v, mode, seed):
    try: p = subprocess.run(["bash", "-c", f"ulimit -v 4500000; exec timeout 45 ./{v} {mode} {seed}"], capture_output=True, text=True); o = p.stdout.split("\n")
    except Exception as e: return ("error " + str(e), 0, [])
    b = next((int(x.split()[1]) for x in o if x.startswith("build")), 0); s = [tuple(x.split()) for x in o if x[:1].isdigit() and len(x.split()) == 4]
    how = "end" if "end" in o else o[0] if o[0].startswith("refused") else f"stopped {p.returncode} after {len(s)} steps"
    return how, b, [(int(a), int(c) + int(m), int(c), h) for a, c, m, h in s]
def pair(x, y):
    n = min(len(x[2]), len(y[2])); a, b = x[2][:n], y[2][:n]
    return n, all(p[0] == q[0] and p[3] == q[3] for p, q in zip(a, b)), sum(p[1] for p in a) / 1e6, sum(p[1] for p in b) / 1e6, max([p[1] for p in a] or [0]) / 1e3, max([p[1] for p in b] or [0]) / 1e3
seeds = [s for s in range(4000, 4900) if s % parts == part]
if part == 0: seeds += [1857, 2035, 1760, 1907, 3333, 1898]
jobs = [(m, s) for m in ("static",) for s in seeds]; R = {}
with cf.ThreadPoolExecutor(4) as ex:
    for (v, m, s), r in zip([(v, m, s) for m, s in jobs for v in V], ex.map(lambda t: run(*t), [(v, m, s) for m, s in jobs for v in V])): R[v, m, s] = r
again = []
for m in ("static",):
    for v in V[1:]:
        T = [0.0, 0.0]; bad = []; B = [0, 0]
        for s in seeds:
            x, y = R["base", m, s], R[v, m, s]; n, same, ta, tb, ma, mb = pair(x, y); T[0] += ta; T[1] += tb; B[0] += x[1]; B[1] += y[1]
            if not same or x[0].startswith("refused") != y[0].startswith("refused"): print(f"DIFFERENT {m} {s} {v}: {x[0]} / {y[0]}")
            if y[0].startswith("stopped") != x[0].startswith("stopped") or max(ta, tb) > 2 * min(ta, tb) + 1: bad.append(s); print(f"OUT {m} {s} {v}: {n} steps {ta:.2f} -> {tb:.2f} s, max {ma:.0f} -> {mb:.0f} ms, {x[0]} / {y[0]}")
        print(f"SUM {m} {v}: {len(seeds)} grammars, steps {T[0]:.1f} -> {T[1]:.1f} s, builds {B[0] / 1e6:.1f} -> {B[1] / 1e6:.1f} s, stopped {sum(R['base', m, s][0].startswith('stopped') for s in seeds)} -> {sum(R[v, m, s][0].startswith('stopped') for s in seeds)}")
        again += [(m, s) for s in bad if (m, s) not in again]
for m, s in jobs: print("STATE", s, *[f"{v}:{R[v, m, s][0][:60].replace(' ', '_')}:{len(R[v, m, s][2])}:{R[v, m, s][1]}" for v in V])
for m, s in again[:10]:
    for k in (1, 2):
        r = {v: run(v, m, s) for v in V}; n = min(len(r[v][2]) for v in V)
        print(f"AGAIN {k} {m} {s}: {n} steps, " + ", ".join(f"{v} {sum(p[1] for p in r[v][2][:n]) / 1e6:.2f} s max {max([p[1] for p in r[v][2][:n]] or [0]) / 1e3:.0f} ms {r[v][0]}" for v in V), flush=True)
