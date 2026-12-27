"""perms.py HZ BUILDS A.txt B.txt: ms per build of every function (inclusive and self), main thread and all threads, A against B."""
import sys, re, collections
hz, builds = float(sys.argv[1]), int(sys.argv[2])
def load(p):
    inc = collections.Counter(); slf = collections.Counter(); minc = collections.Counter(); main = None; n = 0
    for block in open(p, errors="replace").read().split("\n\n"):
        L = block.strip("\n").split("\n")
        if len(L) < 2: continue
        tid = L[0].split()[1]
        syms = [re.sub(r"::h[0-9a-f]{16}$|\+0x[0-9a-f]+.*$|::<.*$", "", l.strip().split(" ", 1)[-1]) for l in L[1:]]
        if main is None: main = tid
        if not any("glrmask" in s for s in syms): continue
        n += 1; slf[syms[0]] += 1
        for s in set(syms):
            inc[s] += 1
            if tid == main: minc[s] += 1
    print(p, "samples with glrmask", n, "ms per build, all threads %.2f, main thread %.2f" % (n / hz * 1e3 / builds, minc.most_common(1)[0][1] / hz * 1e3 / builds if minc else 0))
    return inc, slf, minc
A, B = load(sys.argv[3]), load(sys.argv[4]); f = 1e3 / hz / builds
for name, i in (("main thread, inclusive", 2), ("all threads, inclusive", 0), ("all threads, self", 1)):
    print(f"-- {name}: before, after, difference (ms per build)")
    for s in sorted(set(A[i]) | set(B[i]), key=lambda s: A[i][s] - B[i][s])[:45]: print(f"{A[i][s]*f:7.2f} {B[i][s]*f:7.2f} {(B[i][s]-A[i][s])*f:+7.2f}  {s[:140]}")
