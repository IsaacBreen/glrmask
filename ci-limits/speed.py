"""speed.py BEFORE AFTER DATA ROUNDS MODE: every schema with both programs in turn, least time of each step.
Prints times (slowest first), what differs in masks or errors, and memory."""
import shutil, subprocess, sys
before, after, data, rounds, mode = sys.argv[1:]
if after == before: after = shutil.copy(before, before + '-again')
STEPS = ("reading the schema", "build", "first mask", "all until the first mask")
times = {before: {}, after: {}}; masks = {before: {}, after: {}}; peaks = {before: {}, after: {}}; kept = {before: {}, after: {}}
for i in range(int(rounds)):
    for program in (before, after) if i % 2 == 0 else (after, before):
        run = subprocess.run([program, "suite", mode, f"{data}/vocab.json", f"{data}/schemas.jsonl"], stderr=subprocess.PIPE, text=True, errors="replace")
        if run.returncode: print("EXIT", run.returncode, program, run.stderr[-600:])
        for line in run.stderr.splitlines():
            part = line.split("\t")
            if part[0] != "SUITE": continue
            name = part[1]
            if len(part) < 8:
                masks[program][name] = "\t".join(part[2:3] + part[4:]); continue
            ms = [float(x) for x in part[2:5]]; ms.append(sum(ms))
            old = times[program].get(name, [1e9] * 4)
            times[program][name] = [min(a, b) for a, b in zip(old, ms)]
            if masks[program].setdefault(name, part[7]) != part[7]: print("NOT THE SAME TWICE", program, name)
            peaks[program][name] = int(part[5]); kept[program][name] = int(part[6])
differ = [n for n in masks[before] if masks[before][n] != masks[after].get(n)]
print(f"MASKS {mode}: {len(masks[before])} schemas, {len(times[before])} built before, {len(times[after])} after, {len(differ)} differ")
for n in differ[:20]: print("  DIFFERS", n, masks[before][n][:200], "|", str(masks[after].get(n))[:200])
both = sorted(times[before].keys() & times[after].keys())
def at(v, share): return v[round(share * (len(v) - 1))]
for step, what in enumerate(STEPS):
    b = sorted(times[before][n][step] for n in both); a = sorted(times[after][n][step] for n in both)
    row = [f"{label} {at(b, s):.2f} to {at(a, s):.2f} ms ({at(a, s) / max(at(b, s), 1e-9) - 1:+.1%})" for label, s in (("max", 1), ("p99", .99), ("p90", .9), ("p50", .5))]
    print(f"TIME {mode}, {what}: " + ", ".join(row) + f", sum {sum(b):.0f} to {sum(a):.0f} ms ({sum(a) / sum(b) - 1:+.1%})")
for title, key in (("most ms more", lambda n: times[after][n][3] - times[before][n][3]), ("most times slower", lambda n: times[after][n][3] / times[before][n][3]), ("slowest after", lambda n: times[after][n][3])):
    print(f"{title}:")
    for n in sorted(both, key=key, reverse=True)[:8]: print("  ", n, " | ".join(f"{b:.2f} to {a:.2f}" for b, a in zip(times[before][n], times[after][n])))
for what, sizes in (("peak", peaks), ("kept", kept)):
    b = sorted(sizes[before][n] for n in both); a = sorted(sizes[after][n] for n in both)
    print(f"MEMORY {mode}, {what}: " + ", ".join(f"{label} {at(b, s) / 2**20:.1f} to {at(a, s) / 2**20:.1f} MiB" for label, s in (("max", 1), ("p99", .99), ("p50", .5))))
