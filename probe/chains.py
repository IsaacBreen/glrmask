"""chains.py: chains of allOf on both sides, each in a process of its own: read at growing depth, compiled with equal masks."""
import re, subprocess
from concurrent.futures import ThreadPoolExecutor
shapes = [s for s in re.findall(r'^        "([a-z-]+)" =>', open("probe/src/bin_chain.rs").read(), re.M) if s.startswith(("allof", "sibling", "enum", "same", "string", "array", "through", "diamond"))]
BIG = 4 << 20; plan = []
for s in shapes:
    for n in (4, 8, 16, 20, 24): plan.append((s, n, BIG, "read", "main"))
    for n in (16, 24, 60, 200, 1000, 3000): plan.append((s, n, BIG, "read", "new"))
    for n in (60, 200, 400): plan.append((s, n, 2048, "read", "new"))
    for m in ("dynamic", "static"):
        for n in (1, 2, 3, 5, 8, 12): plan += [(s, n, BIG, m, "main"), (s, n, BIG, m, "new")]
        plan.append((s, 60, BIG, m, "new"))
def go(j):
    s, n, k, m, side = j
    try: r = subprocess.run(["bash", "-c", f"ulimit -v 12000000; ./{side}/chain {s} {n} {k} {m}"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired: return j, "TIMEOUT 60 s"
    return j, r.stdout.strip() if r.returncode == 0 else f"DIED {r.returncode} {' '.join(r.stderr.split())[:140]}"
with ThreadPoolExecutor(3) as pool: got = dict(pool.map(go, plan))
for (s, n, k, m, side), text in got.items(): print(f"{s:16} {n:5} {k:8} KB {m:8}{side:5} {text}")
same = 0; plain = lambda text: re.sub(r"\d+ ms|\|.*", "", text)
for (s, n, k, m, side), text in got.items():
    if side == "main" and m != "read":
        new = got[s, n, k, m, "new"]
        if plain(text) == plain(new): same += "masks" in text
        else: print("DIFFERENT", s, n, m, "|", text, "|", new)
print("compiled on both sides with equal masks:", same)
