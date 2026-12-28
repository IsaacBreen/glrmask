"""For each schema: time to first mask with and without token groups, time of the walk, lexer states, groups found."""
import collections, subprocess
T = collections.defaultdict(lambda: float("inf")); W = {}
for data in ("left.jsonl", "data/schemas.jsonl"):
    for r in range(7):
        for c in ("on", "off") if r % 2 else ("off", "on"):
            p = subprocess.run([f"builds/{c}/first-mask", "static", "data/vocab.json", data], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True, bufsize=1)
            walk = None
            for l in p.stdout.splitlines():
                if l.startswith("WALK"): walk = l.split()[1:]; continue
                n, ms = l.split("\t")
                if ms != "-":
                    T[n, c] = min(T[n, c], float(ms))
                    if c == "on" and walk and (n not in W or float(walk[0]) < float(W[n][0])): W[n] = walk
                walk = None
print("schema, ms with groups, without, difference, ms of the walk, lexer states, groups (0: gave up)")
rows = sorted({n for n, _ in T}, key=lambda n: T[n, "off"] - T[n, "on"])
for n in rows:
    if n in W and int(W[n][1]) >= 700: print(f"row {n} {T[n, 'on']:.1f} {T[n, 'off']:.1f} {T[n, 'on'] - T[n, 'off']:+.1f} {W[n][0]} {W[n][1]} {W[n][2]}")
print("row sum of all", *(f"{sum(T[n, c] for n in rows):.0f}" for c in ("on", "off")))
