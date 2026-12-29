"""share.py PROGRAM DATA MODE: every schema with 1 GiB. Who reaches it, and what is the estimate worth?"""
import os, re, subprocess, sys
program, data, mode = sys.argv[1:]
env = os.environ | dict(GLRMASK_UNSTABLE_ENV="1", GLRMASK_PROFILE_BUILD_LIMITS="1")
run = subprocess.Popen([program, "suite", mode, f"{data}/vocab.json", f"{data}/schemas.jsonl", "1024"], env=env, stderr=subprocess.PIPE, text=True, errors="replace")
built, errors, refused, last = [], [], 0, None
for line in run.stderr:
    m = re.search(r"\[build_limits\] bytes=(\d+)", line)
    if m: last = int(m[1]); continue
    part = line.rstrip("\n").split("\t")
    if part[0] != "SUITE": continue
    if part[2] == "refused": refused += 1
    elif part[2] == "error": errors.append((part[1], int(part[3]), part[4]))
    else: built.append((part[1], float(part[3]), int(part[5]), last, float(part[4])))
    last = None
print("EXIT", run.wait())
M = 1 << 20
def at(v, share): v = sorted(v); return v[round(share * (len(v) - 1))]
print(f"SHARE {mode}: {len(built)} built, {len(errors)} errors, {refused} refused by from_json_schema")
kinds = {}
for name, peak, text in errors: kinds.setdefault(re.sub(r"\d+", "N", text)[:110], []).append((name, peak))
for text, names in sorted(kinds.items(), key=lambda k: -len(k[1])): print("  ", len(names), text, "|", ", ".join(f"{n} {p / M:.0f} MiB" for n, p in names[:4]))
for what, i, unit in (("build ms", 1, 1), ("first mask ms", 4, 1), ("real peak MiB", 2, M), ("estimate MiB", 3, M)):
    v = [b[i] / unit for b in built]; print(f"  {what}: max {max(v):.2f}, p99.9 {at(v, .999):.2f}, p99 {at(v, .99):.2f}, p50 {at(v, .5):.2f}")
print("  built in more than 5 s:", sum(b[1] > 5000 for b in built), " with more than 1 GiB real peak:", sum(b[2] > 1024 * M for b in built))
for least in (1, 16, 128):
    v = [b[3] / b[2] for b in built if b[2] >= least * M]
    if v: print(f"  estimate / real peak, {len(v)} builds with a peak of {least} MiB or more: least {min(v):.2f}, p1 {at(v, .01):.2f}, p50 {at(v, .5):.2f}, p99 {at(v, .99):.2f}, most {max(v):.2f}")
print("largest real peak:")
for name, ms, peak, estimate, _ in sorted(built, key=lambda b: -b[2])[:12]: print(f"   {name} {ms:.0f} ms, peak {peak / M:.0f} MiB, estimate {estimate / M:.0f} MiB")
print("lowest estimate for its peak (16 MiB or more):")
for name, ms, peak, estimate, _ in sorted((b for b in built if b[2] >= 16 * M), key=lambda b: b[3] / b[2])[:8]: print(f"   {name} {ms:.0f} ms, peak {peak / M:.0f} MiB, estimate {estimate / M:.0f} MiB")
print("highest estimate:")
for name, ms, peak, estimate, _ in sorted(built, key=lambda b: -b[3])[:8]: print(f"   {name} {ms:.0f} ms, peak {peak / M:.0f} MiB, estimate {estimate / M:.0f} MiB")
