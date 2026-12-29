"""where.py: the frames of the crashes that are left, and the length from which chains take too long."""
import collections, re, subprocess
def run(side, *a, t=60):
    try: r = subprocess.run([f"./{side}/chain", *map(str, a)], capture_output=True, text=True, timeout=t)
    except subprocess.TimeoutExpired: return f"TIMEOUT {t} s"
    return r.stdout.strip()[:170] if r.returncode == 0 else f"DIED {r.returncode}"
for a in [("anyof", 5000, 2048, "read"), ("anyof", 1500, 256, "read"), ("enum", 400, 2048, "read"), ("allof-type", 400, 2048, "read"), ("sibling", 400, 2048, "read")]:
    r = subprocess.run(["gdb", "-q", "-batch", "-ex", "set print frame-arguments none", "-ex", "run", "-ex", "bt 90", "-ex", "bt -12", "--args", "./new/chain", *map(str, a)], capture_output=True, text=True, timeout=900).stdout
    names = [re.sub(r"<.*", "", m) or m for m in re.findall(r"^#\d+ +(?:0x[0-9a-f]+ in )?(.+?) \(", r, re.M)]
    print("\n====", a); print(collections.Counter(re.findall(r"^#\d+ +(?:0x[0-9a-f]+ in )?(.+? \(.*?\)(?: at \S+)?)", r, re.M)[:90]).most_common(16)); print("\n".join(l[:200] for l in r.splitlines() if l.startswith("#"))[-2600:], flush=True)
for shape in ("sibling", "allof-type", "allof-props", "enum"):
    for n in (5, 10, 14, 16, 18, 20, 22, 24, 26, 28):
        x = [run(s, shape, n, 2048, "read") for s in ("main", "new")]; print(shape, n, "main", x[0], "| new", x[1], flush=True)
        if any("TIMEOUT" in y for y in x): break
for n in (50, 100, 200, 300): print("enum", n, [run(s, "enum", n, 2048, "read") for s in ("main", "new")], flush=True)
for n in (2000, 2500, 3000, 3500, 4000, 4500): print("anyof", n, run("new", "anyof", n, 2048, "read"), flush=True)
for shape in ("plain", "allof-one"):
    for n in (10001, 20000, 40000): print(shape, n, [run(s, shape, n, k, "read") for s, k in (("main", 2048), ("main", 8192), ("new", 2048))], flush=True)
for n in (5000, 10001): print("items on 8 MB", n, [run(s, "items", n, 8192, "read") for s in ("main", "new")], flush=True)
