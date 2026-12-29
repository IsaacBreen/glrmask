"""chains.py: chains of references on both sides, each in a process of its own."""
import re, subprocess
from concurrent.futures import ThreadPoolExecutor
shapes = re.findall(r'^        "([a-z-]+)" =>', open("probe/src/bin_chain.rs").read(), re.M)
plan = []
for s in shapes:
    for n in (400, 1500): plan.append((s, n, 2048, "read", "main"))
    for n in (100, 400, 1500, 5000, 9999, 10001): plan.append((s, n, 2048, "read", "new"))
    for n in (1500, 5000): plan.append((s, n, 4 << 20, "read", "main"))
    plan.append((s, 1500, 256, "read", "new"))
    for m in ("dynamic", "static"):
        for n in (3, 30, 300): plan += [(s, n, 4 << 20, m, "main"), (s, n, 2048, m, "new")]
def go(j):
    s, n, k, m, side = j
    try: r = subprocess.run([f"./{side}/chain", s, str(n), str(k), m], capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired: return j, "TIMEOUT 45 s"
    return j, r.stdout.strip() if r.returncode == 0 else f"DIED {r.returncode} {' '.join(r.stderr.split())[:140]}"
with ThreadPoolExecutor(4) as pool: got = dict(pool.map(go, plan))
for (s, n, k, m, side), text in got.items(): print(f"{s:14} {n:6} {k:8} KB {m:8}{side:5} {text}")
bad = 0; same = 0
for (s, n, k, m, side), text in got.items():
    if side == "main" and m != "read":
        a = re.sub(r"\d+ ms|\|.*", "", text); b = re.sub(r"\d+ ms|\|.*", "", got[s, n, 2048, m, "new"])
        if a == b: same += "masks" in a
        else: bad += 1; print("DIFFERENT", s, n, m, "|", text, "|", got[s, n, 2048, m, "new"])
print("chains compiled on both sides with equal masks:", same, "different:", bad)
