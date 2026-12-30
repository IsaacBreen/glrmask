"""Third round: bursts of builds, and other grammars that could run past a limit."""
import json, os, subprocess, sys, threading, time
from r83 import MODES, keys, make, status, vocab
W = lambda n, p="w": " | ".join('"%s%dx"' % (p, i * 7919) for i in range(n))
def hard():
    L, J = "lark", "json"
    yield "two lists", L, "start: ((%s) (%s))+" % (W(5000), W(5000, "v"))
    yield "words optional", L, "start: (%s)* (%s)* (%s)*" % (W(4000), W(4000, "v"), W(4000, "u"))
    yield "words separated", L, 'start: x ("," x)*\nx: %s' % W(20000)
    yield "words ignore", L, 'start: (%s)+\n%%ignore " "' % W(8000)
    yield "word rules", L, "start: x+\nx: " + " | ".join("r%d" % i for i in range(5000)) + "\n" + "\n".join('r%d: "w%dx" x? "e%d"?' % (i, i * 7919, i) for i in range(5000))
    yield "words 26 nullable", L, "start: " + " ".join("a%d?" % i for i in range(400)) + "\n" + "\n".join('a%d: "k%dx" | "l%dx"' % (i, i, i) for i in range(400))
    yield "regex list", L, "start: (" + " | ".join("T%d" % i for i in range(3000)) + ")+\n" + "\n".join("T%d: /w%d[a-z]*;/" % (i, i * 7919) for i in range(3000))
    yield "terminal thirds", L, "start: T0\n" + "\n".join("T%d: T%d T%d T%d" % (i, i + 1, i + 1, i + 1) for i in range(17)) + '\nT17: "a" | "b"'
    yield "terminal choice", L, "start: T0\n" + "\n".join('T%d: T%d "x" | T%d "y"' % (i, i + 1, i + 1) for i in range(26)) + '\nT26: "a" | "b"'
    yield "terminal repeat", L, "start: T0\n" + "\n".join("T%d: T%d~2..3" % (i, i + 1) for i in range(16)) + '\nT16: "a" | "b"'
    yield "terminal doubled in list", L, "start: (" + " | ".join("T%d" % i for i in range(23)) + ")+\n" + "\n".join("T%d: T%d T%d" % (i, i + 1, i + 1) for i in range(23)) + '\nT23: "a" | "b"'
    yield "terminal options", L, "start: T0\n" + "\n".join("T%d: T%d? T%d?" % (i, i + 1, i + 1) for i in range(22)) + '\nT22: "a" | "b"'
    yield "enum in array", J, json.dumps({"type": "array", "items": {"enum": ["w%d" % (i * 7919) for i in range(20000)]}})
    yield "enum integers", J, json.dumps({"type": "array", "items": {"enum": [i * 7919 for i in range(20000)]}})
    yield "names anyOf", J, json.dumps({"type": "array", "items": {"anyOf": [{"type": "object", "properties": {"t": {"const": "a%d" % i}, "x%d" % i: {"type": "string"}}, "required": ["t"]} for i in range(3000)]}})
    yield "not enum", J, json.dumps({"type": "array", "items": {"type": "string", "not": {"enum": ["w%d" % (i * 7919) for i in range(5000)]}}})
    yield "keys open 5000", J, keys(5000, '{"type":"integer"}')
    yield "allOf patterns", J, json.dumps({"type": "string", "allOf": [{"pattern": "a.{%d}b" % k} for k in (5, 7, 11, 13)]})
def one(name, mode, limits):
    import glrmask
    _, kind, source = next(g for g in hard() if g[0] == name); v = vocab(); S = getattr(glrmask.MaskStrategy, mode)
    make("json", '{"properties":{"a":{"type":"string"}}}').compile(v, mask_strategy=S); base = status("VmRSS")
    t = time.perf_counter()
    try: g = make(kind, source)
    except Exception as e: print(json.dumps({"read_s": round(time.perf_counter() - t, 2), "refused": str(e)[:150]}), flush=True); return
    print(json.dumps({"read_s": round(time.perf_counter() - t, 2)}), flush=True); t = time.perf_counter()
    try: g.compile(v, mask_strategy=S, **json.loads(limits)); said = "ok"
    except glrmask.GLRMaskError as e: said = str(e)[24:130]
    print(json.dumps({"s": round(time.perf_counter() - t, 2), "peak_mb": (status("VmHWM") - base) >> 10, "said": said}), flush=True)
def past(part, parts):
    for name in [g[0] for g in hard()][int(part)::int(parts)]:
        for mode in MODES:
            for limits in ({"time_limit": 1.0}, {"memory_limit": 256 << 20}, {"memory_limit": 256 << 20, "time_limit": 5.0}):
                try:
                    d = subprocess.run([sys.executable, __file__, "one", name, mode, json.dumps(limits)], capture_output=True, text=True, timeout=60, preexec_fn=lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_AS, (12 << 30,) * 2))
                    r = {k: x for l in d.stdout.splitlines() for k, x in json.loads(l).items()} | ({"died": d.returncode, "err": d.stderr[-200:]} if d.returncode else {})
                except subprocess.TimeoutExpired as e: r = {"timeout": 60, "out": (e.stdout or b"").decode()}
                print(json.dumps({"name": name, "mode": mode, "limits": str(limits)} | r), flush=True)
def burst():
    """Many builds at once: how long for all, the slowest one, threads and memory."""
    import glrmask
    v = vocab(); S = glrmask.MaskStrategy
    cases = [("tiny", make("json", '{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}}}')), ("20 keys", make("json", keys(20, '{"type":["string","null"],"maxLength":40}'))), ("120 keys", make("json", keys(120, '{"type":["integer","string","null"]}'))), ("regex", make("lark", "start: R\nR: /(a|b)*a(a|b){15}/"))]
    for name, g in cases:
        for mode in MODES:
            g.compile(v, mask_strategy=getattr(S, mode))
            for callers in (1, 4, 16, 64):
                total = max(callers, 16 if name == "regex" else 256 if name == "120 keys" else 1024); took, threads, stop = [], [0], [False]
                if name == "regex" and callers > 16: continue
                left = [total]; lock = threading.Lock()
                def work():
                    while True:
                        with lock:
                            if left[0] == 0: return
                            left[0] -= 1
                        t = time.perf_counter(); g.compile(v, mask_strategy=getattr(S, mode)); took.append(time.perf_counter() - t)
                def watch():
                    while not stop[0]: threads[0] = max(threads[0], status("Threads")); time.sleep(0.002)
                w = threading.Thread(target=watch); w.start(); open("/proc/self/clear_refs", "w").write("5"); base = status("VmRSS"); begin = time.perf_counter()
                ts = [threading.Thread(target=work) for _ in range(callers)]; [t.start() for t in ts]; [t.join() for t in ts]; all_ = time.perf_counter() - begin; stop[0] = True; w.join(); took.sort()
                print(json.dumps({"case": name, "mode": mode, "callers": callers, "builds/s": round(total / all_, 1), "ms max p99 p50": [round(took[int((len(took) - 1) * q)] * 1e3, 2) for q in (1, .99, .5)], "most threads": threads[0], "extra mb": (status("VmHWM") - base) >> 10}), flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
