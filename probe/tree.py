"""Inclusive share of every function, per thread kind."""
import sys, re, collections
inc = collections.defaultdict(collections.Counter); slf = collections.defaultdict(collections.Counter); n = collections.Counter()
for block in open(sys.argv[1], errors="replace").read().split("\n\n"):
    L = block.strip("\n").split("\n")
    if len(L) < 2: continue
    h = L[0].split(); comm = "main" if h[0].startswith("python") else "workers"
    syms = [re.sub(r"::h[0-9a-f]{16}$|\+0x.*$", "", l.strip().split(" ", 1)[-1]) for l in L[1:]]
    n[comm] += 1; slf[comm][syms[0]] += 1
    for s in set(syms): inc[comm][s] += 1
tot = sum(n.values()); print("samples", dict(n))
for c in n:
    print(f"-- {c}: inclusive, % of this group"); 
    for s, k in inc[c].most_common(75): print(f"{100*k/n[c]:6.1f} {s[:150]}")
    print(f"-- {c}: self")
    for s, k in slf[c].most_common(25): print(f"{100*k/n[c]:6.1f} {s[:150]}")
