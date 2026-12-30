"""calls.py C.OUT TOP: for each function its own instructions, all below it, and how often it was called."""
import re, sys, collections
names = {}; own = collections.Counter(); below = collections.Counter(); calls = collections.Counter(); fn = callee = None; expect = False
def name(x):
    m = re.match(r"\((\d+)\)(?: (.*))?", x)
    if m[2]: names[m[1]] = m[2]
    return m[1]
for l in open(sys.argv[1], errors="replace"):
    l = l.rstrip("\n")
    if l.startswith("fn="): fn = name(l[3:])
    elif l.startswith("cfn="): callee = name(l[4:])
    elif l.startswith("calls="): calls[callee] += int(l[6:].split()[0]); expect = True
    elif re.match(r"[+\-*\d]", l):
        p = l.split(); n = int(p[1]) if len(p) > 1 else 0
        if expect:
            if callee != fn: below[callee] += n
            expect = False
        else: own[fn] += n
total = sum(own.values()); print("TOTAL", total)
short = lambda s: re.sub(r"17h[0-9a-f]{16}E?$|::h[0-9a-f]{16}$", "", s)[-150:]
for f, n in own.most_common(int(sys.argv[2])): print(f"SELF {100 * n / total:5.1f}% all {100 * below[f] / total:5.1f}% calls {calls[f]:>9} {short(names[f])}")
