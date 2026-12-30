"""Second round: how far over the limit, what stays, servers, reading, linking, and steps after a build."""
import json, os, random, subprocess, sys, threading, time
from r83 import MODES, keys, make, nasty, status, vocab

def run(*args, timeout=150, env=None):
    try:
        d = subprocess.run([sys.executable, __file__, *map(str, args)], capture_output=True, text=True, timeout=timeout, env=dict(os.environ, **(env or {})))
        out = {k: x for l in d.stdout.splitlines() if l.startswith("{") for k, x in json.loads(l).items()}
        return out | ({"died": d.returncode, "err": d.stderr[-250:]} if d.returncode else {})
    except subprocess.TimeoutExpired as e:
        return {k: x for l in (e.stdout or b"").decode().splitlines() if l.startswith("{") for k, x in json.loads(l).items()} | {"timeout": timeout}

def reset(): open("/proc/self/clear_refs", "w").write("5")

def over_one(name, mode, mib):
    """The same stopped build six times in one process: peak and what is left each time."""
    import glrmask
    v = vocab(); S = getattr(glrmask.MaskStrategy, mode)
    make("json", '{"properties":{"a":{"type":"string"}}}').compile(v, mask_strategy=S)
    _, kind, source = next(g for g in nasty() if g[0] == name)
    g = make(kind, source); base = status("VmRSS"); rows = []
    for _ in range(6):
        reset(); t = time.perf_counter()
        try: g.compile(v, mask_strategy=S, memory_limit=int(mib) << 20, time_limit=20.0); said = "ok"
        except glrmask.GLRMaskError as e: said = str(e)[43:75]
        rows.append([(status("VmHWM") - base) >> 10, (status("VmRSS") - base) >> 10, round(time.perf_counter() - t, 2)])
        print(json.dumps({"peak,left,s": rows, "said": said}), flush=True)

def over(part, parts):
    names = ["re-subsets-24", "re-subsets-words", "re-nested-counts", "re-nested-counts-3", "re-count-million", "re-words-counted", "re-unicode", "re-many-subsets",
             "terminals-20000", "terminals-dots-300", "lr-exponential", "rules-60000", "rules-chain-20000", "pattern-items", "keys-3000", "keys-3000-open", "keys-700-required", "patternProperties", "enum-60000", "tree-doubling", "additional-names"]
    for name in names[part::parts]:
        for mode in MODES:
            for mib in (256, 1024):
                print(json.dumps({"name": name, "mode": mode, "limit": mib} | run("over_one", name, mode, mib)), flush=True)

def server(seconds):
    """Six callers with limits. One of them now and then sends a long grammar."""
    import glrmask
    v = vocab(); S = glrmask.MaskStrategy
    small = make("json", keys(20, '{"type":["string","null"]}')); long = make("lark", 'start: R\nR: /(a|b)*a(a|b){24}/')
    has_limits = "memory_limit" in glrmask.__init__.__doc__ if False else hasattr(glrmask.Constraint, "memory_size")
    for hogs in (0, 1, 2):
        took, failed, end = [], [], time.time() + seconds
        def user():
            while time.time() < end:
                t = time.perf_counter()
                try: small.compile(v, mask_strategy=S.FAST_MASKS, **({"time_limit": 2.0} if has_limits else {}))
                except glrmask.GLRMaskError as e: failed.append(str(e)[:120])
                took.append(time.perf_counter() - t); time.sleep(0.02)
        def hog():
            while time.time() < end:
                try: long.compile(v, mask_strategy=S.FAST_MASKS, **({"time_limit": 2.0} if has_limits else {}))
                except glrmask.GLRMaskError: pass
        if hogs and not has_limits: print(json.dumps({"hogs": hogs, "note": "main has no limits, one long build runs through"}))
        ts = [threading.Thread(target=user) for _ in range(4)] + [threading.Thread(target=hog, daemon=True) for _ in range(hogs)]
        [t.start() for t in ts]; [t.join() for t in ts[:4]]
        took.sort()
        print(json.dumps({"hogs": hogs, "small builds": len(took), "failed": len(failed), "why": failed[:1], "ms max p99 p50": [round(took[int((len(took) - 1) * q)] * 1e3, 1) for q in (1, .99, .5)]}), flush=True)
        if hogs and not has_limits: os._exit(0)

def read_one(kind, what, n):
    n = int(n)
    source = {"open": lambda: keys(n, '{"type":["string","null"],"maxLength":300}'), "plain": lambda: keys(n, '{"type":"integer"}'), "closed": lambda: keys(n, '{"type":"string"}', ',"additionalProperties":false'),
              "required": lambda: keys(n, '{"type":"integer"}', ',"required":[%s]' % ",".join('"k%d"' % i for i in range(n))),
              "enum": lambda: json.dumps({"enum": ["v%d" % (i * 7919) for i in range(n)]}), "anyOf": lambda: json.dumps({"anyOf": [{"type": "object", "properties": {"t": {"const": "a%d" % i}, "x": {"type": "string"}}, "required": ["t"]} for i in range(n)]}),
              "oneOf": lambda: json.dumps({"oneOf": [{"type": "object", "properties": {"t": {"const": "a%d" % i}}, "required": ["t"]} for i in range(n)]}),
              "patterns": lambda: json.dumps({"type": "object", "properties": {"k%d" % i: {"type": "string", "pattern": "^.*a.{%d}$" % (i % 40)} for i in range(n)}}),
              "patternlen": lambda: json.dumps({"type": "object", "properties": {"k%d" % i: {"type": "string", "pattern": "^[a-z]+([0-9]|x.*%d)" % i, "maxLength": 100 + i} for i in range(n)}}),
              "regex": lambda: 'start: ' + " | ".join("T%d" % i for i in range(n)) + "\n" + "\n".join('T%d: /[a-z]+%d[^x]*/' % (i, i) for i in range(n)),
              "rules": lambda: 'start: r0\n' + "\n".join('r%d: "a%d" r%d | "b" r%d | "c"' % (i, i % 50, (i * 7 + 1) % n, (i * 13 + 5) % n) for i in range(n)),
              "options": lambda: 'start: a\na: ' + " ".join('("x%d" | "y")?' % i for i in range(n))}[what]()
    base = status("VmRSS"); t = time.perf_counter()
    try: make(kind, source); said = "ok"
    except Exception as e: said = str(e)[:100]
    print(json.dumps({"kb": len(source) >> 10, "s": round(time.perf_counter() - t, 2), "mb": (status("VmHWM") - base) >> 10, "said": said}), flush=True)

def read():
    for kind, what, sizes in (("json", "open", (1500, 3000, 6000, 12000)), ("json", "plain", (3000, 12000)), ("json", "closed", (3000, 12000)), ("json", "required", (3000, 12000)), ("json", "enum", (20000, 80000)),
                              ("json", "anyOf", (500, 2000, 6000)), ("json", "oneOf", (500, 2000)), ("json", "patterns", (500, 2000)), ("json", "patternlen", (200, 1000)),
                              ("lark", "regex", (2000, 8000)), ("lark", "rules", (20000, 80000)), ("lark", "options", (100, 3000))):
        for n in sizes:
            print(json.dumps({"what": what, "n": n} | run("read_one", kind, what, n, timeout=60)), flush=True)

def link():
    """Parts that are built together: what is counted against what is used."""
    import glrmask
    v = vocab(); S = glrmask.MaskStrategy
    os.environ.update(GLRMASK_UNSTABLE_ENV="1", GLRMASK_PROFILE_BUILD_LIMITS="1")
    for parts in (1, 8, 32):
        for mode in MODES:
            host = glrmask.Module(glrmask.Grammar.from_glrm("".join("extern grammar E%d\n" % i for i in range(parts)) + "start s\nnt s = " + " | ".join('"%d:" E%d' % (i, i) for i in range(parts)) + ";"))
            for i in range(parts): host.bind("E%d" % i, glrmask.Module(make("lark", 'start: R\nR: /(a|b|%d)*a(a|b){13}/' % i)))
            base = status("VmRSS"); reset(); t = time.perf_counter()
            try: c = host.compile(v, mask_strategy=getattr(S, mode), memory_limit=8 << 30, time_limit=60.0); said = "size %d MiB" % (c.memory_size >> 20)
            except glrmask.GLRMaskError as e: said = str(e)[:120]
            sys.stderr.flush()
            print(json.dumps({"parts": parts, "mode": mode, "s": round(time.perf_counter() - t, 2), "real peak mb": (status("VmHWM") - base) >> 10, "said": said}), flush=True)

def steps_one(name, mode):
    import glrmask
    v = vocab(); _, kind, source = next(g for g in nasty() if g[0] == name); base = status("VmRSS")
    c = make(kind, source).compile(v, mask_strategy=getattr(glrmask.MaskStrategy, mode), memory_limit=256 << 20, time_limit=5.0)
    after = (status("VmHWM") - base) >> 10
    import numpy as np
    r = random.Random(1); s = c.start(); worst = 0; begin = time.time(); n = 0
    while time.time() - begin < 25:
        t = time.perf_counter(); m = s.mask(); worst = max(worst, time.perf_counter() - t)
        ok = np.flatnonzero(np.unpackbits(m.view(np.uint8), bitorder="little")); n += 1
        if not len(ok): s = c.start(); continue
        t = time.perf_counter(); s.commit_token(int(ok[r.randrange(len(ok))])); worst = max(worst, time.perf_counter() - t)
        if n % 20 == 0 or worst > 1: print(json.dumps({"built_mb": after, "steps": n, "worst_ms": round(worst * 1e3, 1), "mb": (status("VmHWM") - base) >> 10}), flush=True)

def steps():
    for name in ("terminals-dots-300", "re-count-million", "count-rule-100000", "ambiguous", "optional-40", "re-nested-counts", "re-subsets-words", "additional-names", "keys-3000", "tree-doubling"):
        print(json.dumps({"name": name} | run("steps_one", name, "FAST_COMPILE", timeout=60)), flush=True)

if __name__ == "__main__":
    f, a = sys.argv[1], sys.argv[2:]
    globals()[f](*(map(int, a) if f in ("over", "server") else a))
