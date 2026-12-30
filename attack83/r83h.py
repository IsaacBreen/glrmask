"""Check runs for a review of the build limits. Every build runs in a process of its own."""
import hashlib, json, os, random, subprocess, sys, threading, time

MODES = ("FAST_MASKS", "FAST_COMPILE")

def status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1])
    return 0

def vocab():
    import glrmask
    table = json.load(open("vocab.json", encoding="utf8"))
    back = {}
    n = 0
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
            back[chr(b)] = b
        else:
            back[chr(256 + n)] = b
            n += 1
    return glrmask.Vocab({i: bytes(back[c] for c in t) for t, i in table.items() if all(c in back for c in t)})

# ---- grammars that are short and hard
def keys(n, value, extra=""):
    return '{"type":"object","properties":{%s}%s}' % (",".join('"k%d":%s' % (i, value) for i in range(n)), extra)

def nasty():
    L, J, G = "lark", "json", "glrm"
    yield "re-subsets-24", L, 'start: R\nR: /(a|b)*a(a|b){24}/'
    yield "re-subsets-words", L, 'start: R\nR: /[a-z ]*a[a-z ]{40}b[a-z ]*/'
    yield "re-nested-counts", L, 'start: R\nR: /((a{0,60}b){0,60}c){0,60}/'
    yield "re-nested-counts-3", L, 'start: R\nR: /(((a{0,200}b){0,200}c){0,200}d){0,200}/'
    yield "re-count-million", L, 'start: R\nR: /(ab?c?){0,1000000}/'
    yield "re-words-counted", L, 'start: R\nR: /(\\w{1,300} ){1,300}/'
    yield "re-unicode", L, 'start: R\nR: /(\\w|\\p{Greek}|\\p{Lu}){20,900}\\p{Ll}{3}/'
    yield "re-many-subsets", L, 'start: (R0|R1|R2|R3|R4|R5)+\n' + "\n".join('R%d: /(a|b|%d)*a(a|b|%d){14}/' % (i, i, i) for i in range(6))
    yield "terminals-20000", L, 'start: (' + "|".join('"w%dx"' % (i * 7919) for i in range(20000)) + ')+'
    yield "terminals-dots-300", L, 'start: x+\nx: ' + "|".join("T%d" % i for i in range(300)) + "\n" + "\n".join('T%d: /[^%s]*%s/' % (i, chr(97 + i % 26), chr(97 + i % 26) + str(i)) for i in range(300))
    yield "optional-40", L, 'start: ' + " ".join('a%d?' % i for i in range(40)) + "\n" + "\n".join('a%d: "x%d" | "y"' % (i, i % 7) for i in range(40))
    yield "count-rule-100000", L, 'start: a~1..100000\na: "x" | "y" a'
    yield "nested-count-rules", L, 'start: a~1..300\na: b~1..300\nb: c~1..300\nc: "x" | "(" start ")"'
    yield "ambiguous", L, 'start: s\ns: s s | s s s | "a" | "b" s | s "a" s'
    n = 26
    yield "lr-exponential", L, 'start: s\ns: ' + " | ".join('"%s" a%d' % (chr(97 + i), i) for i in range(n)) + "\n" + "\n".join('a%d: ' % i + " | ".join('"%s" a%d' % (chr(97 + j), i) for j in range(n) if j != i) + ' | "%s" b%d | "."' % (chr(97 + i), i) + '\nb%d: "x" a%d | "."' % (i, i) for i in range(n))
    yield "rules-60000", L, 'start: r0\n' + "\n".join('r%d: "a%d" r%d | "b" r%d | "c"' % (i, i % 50, (i * 7 + 1) % 60000, (i * 13 + 5) % 60000) for i in range(60000))
    yield "rules-chain-20000", L, 'start: r0\n' + "\n".join('r%d: r%d | r%d "z"' % (i, i + 1, i + 1) for i in range(20000)) + '\nr20000: "q"'
    yield "doubling-60", L, 'start: r0\n' + "\n".join('r%d: r%d r%d' % (i, i + 1, i + 1) for i in range(60)) + '\nr60: "q" | "p"'
    yield "nullable-doubling", L, 'start: r0\n' + "\n".join('r%d: r%d r%d r%d | "a%d"' % (i, i + 1, i + 1, i + 1, i) for i in range(30)) + '\nr30: "q"?'
    yield "terminal-doubling", L, 'start: T0\n' + "\n".join('T%d: T%d T%d' % (i, i + 1, i + 1) for i in range(26)) + '\nT26: "q" | "p"'
    yield "intersections-json", J, json.dumps({"type": "string", "allOf": [{"pattern": "^(a|b)*a(a|b){%d}$" % k} for k in (9, 11, 13)]})
    yield "pattern-length", J, json.dumps({"type": "string", "pattern": "^([a-z]+[0-9]?)*x[a-z]{12}$", "minLength": 200, "maxLength": 20000})
    yield "pattern-items", J, json.dumps({"type": "array", "items": {"type": "string", "pattern": "^.*a.{18}$"}, "maxItems": 5000})
    yield "keys-3000", J, keys(3000, '{"type":"integer"}', ',"additionalProperties":false')
    yield "keys-3000-open", J, keys(3000, '{"type":["string","null"],"maxLength":300}')
    yield "keys-700-required", J, keys(700, '{"enum":["a","b",null]}', ',"required":[%s]' % ",".join('"k%d"' % i for i in range(0, 700, 2)))
    yield "patternProperties", J, json.dumps({"type": "object", "patternProperties": {"^.*%s.{%d}$" % (chr(97 + i), 3 + i % 5): {"type": "string", "maxLength": 50 + i} for i in range(14)}})
    yield "allOf-anyOf", J, json.dumps({"allOf": [{"anyOf": [{"type": "object", "properties": {"a%d" % i: {"const": 1}}, "required": ["a%d" % i]}, {"type": "object", "properties": {"b%d" % i: {"const": 2}}, "required": ["b%d" % i]}]} for i in range(18)]})
    yield "oneOf-objects", J, json.dumps({"oneOf": [{"type": "object", "properties": {"k%d" % j: {"type": "string", "maxLength": 5 + i} for j in range(12)}, "required": ["k%d" % (i % 12)]} for i in range(120)]})
    yield "enum-60000", J, json.dumps({"enum": ["value %d of many" % (i * 7919) for i in range(60000)]})
    yield "number-range", J, json.dumps({"type": "array", "items": {"type": "number", "minimum": -123456789.123456, "exclusiveMaximum": 98765432109.87654, "multipleOf": 0.00137}})
    yield "tree-doubling", J, json.dumps({"$defs": {"d%d" % i: {"type": "object", "properties": {"l": {"$ref": "#/$defs/d%d" % (i + 1)}, "r": {"anyOf": [{"$ref": "#/$defs/d%d" % (i + 1)}, {"type": "string", "pattern": "^x%d" % i}]}}} for i in range(400)} | {"d400": {"type": "integer"}}, "$ref": "#/$defs/d0"})
    yield "additional-names", J, json.dumps({"type": "object", "properties": {"n%dx" % (i * 31): {"type": "integer"} for i in range(1500)}, "additionalProperties": {"type": "string", "pattern": "^(foo|bar)*.{9}z$"}, "minProperties": 3})

def make(kind, source):
    import glrmask
    return getattr(glrmask.Grammar, {"lark": "from_lark", "json": "from_json_schema", "glrm": "from_glrm"}[kind])(source)

def child(work):
    """Runs one job in a new process and returns its last JSON line, or how it ended."""
    try:
        done = subprocess.run([sys.executable, __file__, "one", json.dumps(work)], capture_output=True, text=True, timeout=work.get("timeout", 60),
                              preexec_fn=lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_AS, (work.get("cap", 12) << 30,) * 2))
        lines = [json.loads(l) for l in done.stdout.splitlines() if l.startswith("{")]
        out = {k: v for l in lines for k, v in l.items()}
        counted = [l for l in done.stderr.splitlines() if "build_limits]" in l]
        if counted: out["counted"] = [int(l.split("bytes=")[1].split()[0]) for l in counted]
        if done.returncode: out["died"] = done.returncode; out["err"] = done.stderr[-300:]
        return out
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or b"").decode()
        out = {k: v for l in text.splitlines() if l.startswith("{") for k, v in json.loads(l).items()}
        return out | {"timeout": work.get("timeout", 60)}

def one(work):
    import glrmask
    v = vocab()
    name, kind, source = next(g for g in nasty() if g[0] == work["name"])
    # The vocabulary's own tables first, as on a server that has built something before.
    if work.get("warm", True):
        for m in MODES: make("json", '{"type":"object","properties":{"a":{"type":"string"}}}').compile(v, mask_strategy=getattr(glrmask.MaskStrategy, m))
    base = status("VmRSS")
    t = time.perf_counter()
    try:
        g = make(kind, source)
    except Exception as e:
        print(json.dumps({"read_s": round(time.perf_counter() - t, 2), "read_error": str(e)[:120]}), flush=True); return
    print(json.dumps({"read_s": round(time.perf_counter() - t, 2), "read_mb": (status("VmHWM") - base) >> 10}), flush=True)
    t = time.perf_counter()
    try:
        c = g.compile(v, mask_strategy=getattr(glrmask.MaskStrategy, work["mode"]), **work.get("limits", {}))
        out = {"ok": True, "size_mb": c.memory_size >> 20 if hasattr(c, "memory_size") else -1}
    except glrmask.GLRMaskError as e:
        c, out = None, {"error": str(e)[:200]}
    out |= {"build_s": round(time.perf_counter() - t, 2), "peak_mb": (status("VmHWM") - base) >> 10, "left_mb": (status("VmRSS") - base) >> 10, "threads": status("Threads")}
    print(json.dumps(out), flush=True)
    if c is not None:
        t = time.perf_counter(); s = c.start(); s.mask()
        print(json.dumps({"first_s": round(time.perf_counter() - t, 2), "peak2_mb": (status("VmHWM") - base) >> 10}), flush=True)

def escape(part, parts):
    names = [g[0] for g in nasty()][part::parts]
    for name in names:
        for mode in MODES:
            for limits in ({"time_limit": 1.0}, {"memory_limit": 256 << 20}, {"memory_limit": 256 << 20, "time_limit": 5.0}):
                r = child({"name": name, "mode": mode, "limits": limits, "timeout": 60})
                print(json.dumps({"name": name, "mode": mode, "limits": {k: (x >> 20 if k[0] == "m" else x) for k, x in limits.items()}} | r), flush=True)

# ---- a build next to a long one
def queue(limited):
    import glrmask
    v = vocab()
    S = glrmask.MaskStrategy
    small = [("small", "json", '{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}}}'), ("tiny", "lark", 'start: "yes" | "no"'),
             ("middle", "json", keys(60, '{"type":["string","null"]}'))]
    # Long, and with little memory: one long regular expression with many states.
    long = make("lark", 'start: R\nR: /(a|b)*a(a|b){19}/')
    tiny_long = make("json", keys(1500, '{"type":"integer"}', ',"additionalProperties":false'))
    for hog_name, hog in (("regex", long), ("keys", tiny_long)):
        for hog_mode in MODES:
            alone = {}
            for (name, kind, source) in small:
                for mode in MODES:
                    g = make(kind, source); g.compile(v, mask_strategy=getattr(S, mode))
                    t = time.perf_counter(); g.compile(v, mask_strategy=getattr(S, mode)); alone[name, mode] = time.perf_counter() - t
            took = []
            def run():
                t = time.perf_counter()
                try: hog.compile(v, mask_strategy=getattr(S, hog_mode))
                except Exception as e: took.append(str(e)[:80])
                took.append(round(time.perf_counter() - t, 2))
            thread = threading.Thread(target=run); thread.start(); time.sleep(0.3)
            rows = {}
            def build(name, kind, source, mode):
                g = make(kind, source); t = time.perf_counter()
                try:
                    g.compile(v, mask_strategy=getattr(S, mode), **({"time_limit": 1.0} if limited else {})); said = ""
                except Exception as e: said = str(e)[:110]
                rows[name + " " + mode] = [round(alone[name, mode] * 1e3, 1), round((time.perf_counter() - t) * 1e3, 1), said]
            many = [threading.Thread(target=build, args=(*s, m)) for s in small for m in MODES]
            [t.start() for t in many]; [t.join() for t in many]; thread.join()
            print(json.dumps({"hog": hog_name, "hog_mode": hog_mode, "hog_took": took, "ms alone, next to it": rows}), flush=True)

# ---- after many stopped builds
ORDINARY = [("json", '{"type":"object","properties":{"id":{"type":"string","pattern":"^[a-f0-9]{8}-[a-f0-9]{4}$"},"n":{"type":"integer","minimum":3,"maximum":977},"tags":{"type":"array","items":{"type":"string","maxLength":40},"maxItems":9}},"required":["id"]}'),
            ("json", keys(120, '{"type":["integer","string","null"]}')), ("json", "{}"),
            ("json", '{"$ref":"#/$defs/n","$defs":{"n":{"type":"object","properties":{"v":{"type":"number"},"c":{"type":"array","items":{"$ref":"#/$defs/n"}}},"required":["v"]}}}'),
            ("lark", 'start: s\ns: p | s "+" p | s "-" p\np: a | p "*" a\na: /[0-9]+(\\.[0-9]+)?/ | /[a-z_]\\w*/ | "(" s ")" | STR\nSTR: /"([^"\\\\]|\\\\.)*"/\n%ignore " "'),
            ("lark", 'start: (A|B|C)+\nA: /(x|y)*x(x|y){9}/\nB: /[a-z]{2,40};/\nC: "if" | "else" | /[0-9]{1,30}/')]

def walk(c, seed):
    r, h = random.Random(seed), hashlib.sha256()
    import numpy as np
    for _ in range(6):
        s = c.start()
        for _ in range(12):
            m = s.mask(); h.update(m.tobytes())
            ok = np.flatnonzero(np.unpackbits(m.view(np.uint8), bitorder="little"))
            if not len(ok): break
            s.commit_token(int(ok[r.randrange(len(ok))]))
    return h.hexdigest()[:16]

def after(seed, seconds):
    import glrmask
    S, v, r = glrmask.MaskStrategy, vocab(), random.Random(seed)
    gs = [make(*g) for g in ORDINARY]
    want, full = {}, {}
    for i, g in enumerate(gs):
        for m in MODES:
            g.compile(v, mask_strategy=getattr(S, m))
            t = time.perf_counter(); c = g.compile(v, mask_strategy=getattr(S, m)); full[i, m] = time.perf_counter() - t
            want[i, m] = (walk(c, 1), hashlib.sha256(c.save()).hexdigest()[:12]); size = c.memory_size
            assert size > 0
    base, threads = status("VmRSS"), status("Threads")
    count = {"stopped": 0, "passed": 0, "wrong": 0, "wrong_bytes": 0, "other": []}
    lock, end = threading.Lock(), time.time() + seconds
    def work(k):
        r = random.Random(seed * 100 + k)
        while time.time() < end:
            i, m = r.randrange(len(gs)), r.choice(MODES)
            limits = {} if os.environ.get("FREE") else r.choice([{"time_limit": max(1e-4, full[i, m] * r.uniform(0.02, 1.4))}, {"memory_limit": int(10 ** r.uniform(3, 7.7))}, {}])
            try:
                fresh = make(*ORDINARY[i]) if r.random() < .5 else gs[i]
                c = fresh.compile(v, mask_strategy=getattr(S, m), **limits)
            except glrmask.GLRMaskError as e:
                with lock:
                    if "the build reached" in str(e) and e.kind == "resource_limit": count["stopped"] += 1
                    else: count["other"].append(str(e)[:200])
                continue
            except BaseException as e:
                with lock: count["other"].append(repr(e)[:200])
                continue
            got = (walk(c, 1), hashlib.sha256(c.save()).hexdigest()[:12])
            with lock:
                count["passed"] += 1; count["wrong"] += got[0] != want[i, m][0]; count["wrong_bytes"] += got[1] != want[i, m][1]
    marks = []
    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    while any(t.is_alive() for t in ts):
        time.sleep(seconds / 8); marks.append((status("VmRSS") >> 10, status("Threads")))
    [t.join() for t in ts]
    count["other"] = count["other"][:5]
    print(json.dumps({"seed": seed, "before_mb": base >> 10, "threads": threads} | count | {"mb, threads": marks, "full_ms": [round(x * 1e3, 1) for x in full.values()]}), flush=True)

# ---- the same number every time?
def same():
    for name in ["re-subsets-words", "keys-700-required", "optional-40", "oneOf-objects", "patternProperties", "tree-doubling", "lr-exponential"]:
        for mode in MODES:
            row = {}
            for threads in ("1", "4", "4", "16"):
                os.environ.update(GLRMASK_COMPILE_THREADS=threads, GLRMASK_UNSTABLE_ENV="1", GLRMASK_PROFILE_BUILD_LIMITS="1")
                r = child({"name": name, "mode": mode, "limits": {"memory_limit": 6 << 30, "time_limit": 25}, "timeout": 60})
                row.setdefault(threads, []).append([r.get("counted"), r.get("peak_mb"), r.get("build_s"), (r.get("error") or r.get("err") or "")[:90]])
            print(json.dumps({"name": name, "mode": mode} | row), flush=True)

# ---- what it costs without a limit
def cost(side, schemas):
    import glrmask
    S, v = glrmask.MaskStrategy, vocab()
    lines = [json.loads(l) for l in open(schemas, encoding="utf8")]
    for i, source in enumerate(lines):
        for m in MODES:
            try: g = make("json", source)
            except Exception: break
            best = []
            try:
                for _ in range(5):
                    t = time.perf_counter(); c = g.compile(v, mask_strategy=getattr(S, m)); best.append(time.perf_counter() - t)
                    if sum(best) > 6: break
            except Exception as e: print(json.dumps({"i": i, "mode": m, "side": side, "error": str(e)[:90]}), flush=True); continue
            print(json.dumps({"i": i, "mode": m, "side": side, "ms": round(min(best) * 1e3, 3), "first": round(best[0] * 1e3, 3)}), flush=True)

def api():
    import glrmask
    v = glrmask.Vocab({0: b"a", 1: b"b"})
    g = glrmask.Grammar.from_lark('start: "a"')
    import datetime, numpy
    for limits in ({"time_limit": 5}, {"time_limit": True}, {"time_limit": datetime.timedelta(seconds=5)}, {"memory_limit": "1GB"}, {"memory_limit": 1e9}, {"memory_limit": numpy.int64(1 << 30)}, {"memory_limit": 0}, {"memory_limit": True}, {"time_limit": 1e-9}, {"memory_limit": 1}, {"timeout": 3}, {"time_limit": 1e300}):
        try: g.compile(v, **limits); said = "ok"
        except BaseException as e: said = type(e).__name__ + ": " + str(e)[:160]
        print(json.dumps({"limits": repr(limits), "said": said}))

if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "one": one(json.loads(args[0]))
    if what == "escape": escape(int(args[0]), int(args[1]))
    if what == "queue": queue(args[0] == "limited")
    if what == "after": after(int(args[0]), float(args[1]))
    if what == "same": same()
    if what == "cost": cost(args[0], args[1])
    if what == "api": api()
