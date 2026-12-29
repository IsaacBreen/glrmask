"""Check runs for a review of `format`: valid values against independent checks, combined schemas, real schemas, times."""
import collections, datetime, glob, ipaddress, json, os, random, re, sys, time, uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
import glrmask

S = glrmask.MaskStrategy
TEN = "date-time date time duration email hostname ipv4 ipv6 uuid uri".split()
BYTES = None
def bytes_vocab():
    global BYTES
    BYTES = BYTES or glrmask.Vocab({i: bytes([i]) for i in range(256)})
    return BYTES
def build(schema, mode="FAST_COMPILE", vocab=None):
    return glrmask.Grammar.from_json_schema(json.dumps(schema)).compile(vocab or bytes_vocab(), mask_strategy=getattr(S, mode))
def takes(c, text):
    s = c.start()
    try: return bool(s.commit_bytes(text.encode("utf8", "surrogatepass")) is not False and s.is_accepting())
    except glrmask.GLRMaskError: return False
def out(**k): print(json.dumps(k, ensure_ascii=False), flush=True)

def suite():
    """The official test suite, for the ten formats."""
    wrong = collections.defaultdict(list); n = 0
    for name in TEN:
        for f in glob.glob(f"suite/**/{name}.json", recursive=True) + glob.glob(f"suite/**/format-{name}.json", recursive=True):
            for group in (lambda d: d["tests"] if isinstance(d, dict) else d)(json.load(open(f, encoding="utf8"))):
                groups = group.get("tests", []); schema = group.get("schema", {"format": name})
                cs = [build({"type": "string", "format": name}, m) for m in ("FAST_COMPILE", "FAST_MASKS")]
                for t in groups:
                    data = t.get("data", t.get("instance"))
                    if not isinstance(data, str): continue
                    got = [takes(c, json.dumps(data, ensure_ascii=False)) for c in cs]; n += 1
                    if got[0] != got[1]: wrong["modes differ"].append([name, data])
                    if got[0] != t["valid"] and [t["description"][:70], data[:80]] not in wrong[name + (" VALID REFUSED" if t["valid"] else " invalid taken")]: wrong[name + (" VALID REFUSED" if t["valid"] else " invalid taken")].append([t["description"][:70], data[:80]])
    print(glob.glob("suite/**/*uuid*", recursive=True)); out(strings=n, **{k: v for k, v in wrong.items() if v})

def values(r):
    """Valid values from the standard library and hand-written ones."""
    d = datetime.datetime(1, 1, 1) + datetime.timedelta(seconds=r.randrange(0, 315537897599), microseconds=r.randrange(10**6))
    z = datetime.timezone(datetime.timedelta(minutes=r.randrange(-1439, 1440)))
    yield "date", d.date().isoformat()
    yield "date-time", d.replace(tzinfo=z).isoformat()
    yield "date-time", d.isoformat(timespec=r.choice(["seconds", "milliseconds", "microseconds"])) + r.choice("Zz")
    yield "time", d.replace(tzinfo=z).timetz().isoformat()
    yield "ipv4", str(ipaddress.IPv4Address(r.getrandbits(32)))
    n = r.getrandbits(128) & r.choice([-1, 0xffff0000ffff00000000ffff00000000, 0xffffffff, 0xffff << 112, 0xffff, 0x0000ffff0000ffff0000ffff0000ffff])
    a = ipaddress.IPv6Address(n); yield "ipv6", str(a); yield "ipv6", a.exploded; yield "ipv6", a.exploded.upper()
    h = a.exploded.split(":"); yield "ipv6", ":".join(h[:6]) + ":" + str(ipaddress.IPv4Address(n & 0xffffffff))
    i = r.randrange(8); j = r.randrange(i, 8); yield "ipv6", ":".join(h[:i]) + "::" + ":".join(h[j + 1:])
    u = uuid.UUID(int=r.getrandbits(128)); yield "uuid", str(u); yield "uuid", str(u).upper()
    word = lambda k: "".join(r.choice("abcxyzABC0189") for _ in range(r.randint(1, k)))
    host = ".".join(word(9) + r.choice(["", "-" + word(3), "--" + word(2)]) for _ in range(r.randint(1, 5))); yield "hostname", host; yield "hostname", "a" * 63 + ".com"
    yield "email", ".".join(word(5) + r.choice(["", "+", "_", "-", "'", "#", "~"]) for _ in range(r.randint(1, 3))) + "@" + host
    from urllib.parse import quote, urlencode
    yield "uri", r.choice(["http", "https", "ftp", "git+ssh", "s3", "HTTPS"]) + "://" + r.choice(["", "me@", "me:pw@", "me%40x:@"]) + r.choice([host, "[" + str(a) + "]", str(ipaddress.IPv4Address(n & 0xffffffff)), quote("münchen.de")]) + r.choice(["", ":", ":80", ":65535"]) + r.choice(["", "/", "//", "/" + quote("a b/ü/%"), "/;p=1/a,b/(c)'*!$&+=:@", "/../."]) + r.choice(["", "?", "?" + urlencode({"q": "ä &=/", "z": word(3)}), "?a=/?:@"]) + r.choice(["", "#", "#/a/b?c", "#%20"])
    yield "uri", r.choice(["mailto:a@b.c", "urn:isbn:0451450523", "tel:+1-816-555-1212", "data:text/plain;base64,SGVsbG8=", "file:///etc/hosts", "news:comp.lang", "a:", "a:/", "a:b//c", "about:blank", "jdbc:x:y@z:1", "x://", "http://", "urn:uuid:" + str(u)])
    k = r.randrange(6); num = lambda: str(r.choice([0, 1, 7, 30, 2026, "007"]))
    yield "duration", "P" + [num() + "W", num() + "D", num() + "Y" + num() + "M" + num() + "D", num() + "M" + num() + "DT" + num() + "H", "T" + num() + "H" + num() + "M" + num() + "S", "T" + num() + "M"][k]

CHECK = {"date": r"\d{4}-\d\d-\d\d", "time": r"\d\d:\d\d:\d\d(\.\d+)?([Zz]|[+-]\d\d:\d\d)", "uuid": r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", "duration": r"P(\d+W|(?=.)(\d+Y(\d+M(\d+D)?)?|\d+M(\d+D)?|\d+D)?(T(\d+H(\d+M(\d+S)?)?|\d+M(\d+S)?|\d+S))?)(?<=[YMWDHS])"}
def judge(name, v):
    """An independent answer: is `v` valid?"""
    try:
        if not v.isascii(): return False
        if name == "date": datetime.date.fromisoformat(v if v[:4] != "0000" else "2000" + v[4:]); return bool(re.fullmatch(CHECK[name], v))
        if name == "time":
            if not re.fullmatch(CHECK[name], v): return False
            z = v[-5:] if v[-1] not in "Zz" else "00:00"
            return int(v[:2]) < 24 and int(v[3:5]) < 60 and int(v[6:8]) < 60 and int(z[:2]) < 24 and int(z[3:]) < 60
        if name == "date-time": return v[10:11] in ("T", "t") and judge("date", v[:10]) and judge("time", v[11:])
        if name == "ipv4": ipaddress.IPv4Address(v); return True
        if name == "ipv6": ipaddress.IPv6Address(v); return "%" not in v
        if name in ("uuid", "duration"): return bool(re.fullmatch(CHECK[name], v))
        if name == "hostname": return all(re.fullmatch(r"[A-Za-z0-9-]{1,63}", l) and l[0] != "-" != l[-1] for l in v.split("."))
        if name == "uri":
            from rfc3986_validator import validate_rfc3986; return bool(validate_rfc3986(v))
        if name == "email":
            l, _, d = v.rpartition("@"); return all(re.fullmatch(r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+", x) for x in l.split(".")) and all(re.fullmatch(r"[A-Za-z0-9-]+", x) and x[0] != "-" != x[-1] for x in d.split("."))
    except ValueError: return False

def oracle(seconds):
    cs = {n: build({"type": "string", "format": n}) for n in TEN}; st = {n: build({"type": "string", "format": n}, "FAST_MASKS") for n in TEN}
    r = random.Random(5); end = time.time() + seconds; count = collections.Counter(); bad = collections.defaultdict(set)
    while time.time() < end:
        for name, v in values(r):
            for w in (v, None):
                valid = True
                if w is None:
                    w = list(v)
                    for _ in range(r.choice([1, 1, 2])):
                        i = r.randrange(len(w) + 1); k = r.randrange(3); ch = r.choice("0123456789afZTPg:.-/@#?%[] +" + v)
                        if k == 0: w[i:i] = [ch]
                        elif k == 1: w[i:i + 1] = [ch]
                        else: del w[i:i + 1]
                    w = "".join(w)
                    if name == "uri" and r.random() < .9: continue
                    valid = judge(name, w)
                text = json.dumps(w); got = takes(cs[name], text); count[name, "valid" if valid else "invalid"] += 1
                if got != takes(st[name], text): bad[name + " modes differ"].add(w)
                if got != valid: bad[name + (" VALID REFUSED" if valid else " invalid taken")].add(w)
    out(tested={" ".join(k): n for k, n in sorted(count.items())}, **{k: [len(v), sorted(v, key=len)[:12]] for k, v in bad.items()})

def combos():
    D = "2026-12-29"; s = {"type": "string"}
    cases = [
        ({"enum": [D, "soon"], "format": "date"}, [D], ["soon"]), ({"const": "soon", "format": "date"}, [], ["soon"]), ({"enum": [1, 2], "format": "int32"}, [1, 2], [3]), ({"const": 5, "format": "int64"}, [5], [6]),
        ({"allOf": [{"type": "integer"}, {"format": "int32"}]}, [1], ["a"]), ({"anyOf": [{"type": "integer"}, {"type": "null"}], "format": "int64"}, [1, None], ["a"]), ({"oneOf": [{"type": "integer"}, {"type": "null"}], "format": "int64"}, [1, None], ["a"]),
        ({"$ref": "#/$defs/i", "format": "int32", "$defs": {"i": {"type": "integer"}}}, [1], ["a"]), ({"properties": {"a": {"type": "integer", "format": "int32"}}, "type": "object"}, [{"a": 1}], [{"a": "x"}]),
        ({"minimum": 0, "format": "double"}, [1], []), ({"type": "array", "items": {"type": "number", "format": "float"}}, [[1.5]], [["a"]]), ({"type": ["integer", "null"], "format": "int32"}, [1, None], ["a"]),
        ({"anyOf": [{**s, "format": "date"}, {**s, "format": "ipv4"}]}, [D, "1.2.3.4"], ["x"]), ({"oneOf": [{**s, "format": "date"}, {**s, "format": "ipv4"}]}, [D, "1.2.3.4"], ["x"]), ({"oneOf": [{**s, "format": "date"}, {**s, "format": "date-time"}]}, [D], ["x"]),
        ({"oneOf": [{**s, "format": "hostname"}, {**s, "format": "ipv4"}]}, ["a.b"], ["1.2.3.4"]), ({"anyOf": [{**s, "format": "uri"}, {**s, "maxLength": 3}]}, ["a:bcdef", "abc"], ["abcd"]), ({"anyOf": [{**s, "format": "date"}, s]}, ["x", D], [1]),
        ({"allOf": [{**s, "format": "date"}, {"pattern": "^2026"}]}, [D], ["2025-01-01", "2026"]), ({"allOf": [{**s, "format": "hostname"}, {**s, "format": "ipv4"}]}, ["1.2.3.4"], ["a.b"]), ({"allOf": [{**s, "format": "hostname"}, {"maxLength": 3}]}, ["a.b"], ["a.bc"]), ({"allOf": [{**s, "format": "date"}, {"minLength": 11}]}, [], [D]),
        ({"not": {**s, "format": "date"}}, ["x", 1], [D]), ({"not": {"format": "date"}}, ["x"], [D, 1]), ({"allOf": [s, {"not": {"format": "ipv4"}}]}, ["x"], ["1.2.3.4"]),
        ({**s, "format": "email", "pattern": "@example\\.com$"}, ["a@example.com"], ["a@b.com", "@example.com"]), ({**s, "format": "email", "minLength": 6, "maxLength": 8}, ["a@b.cd", "ab@c.def"], ["a@b.c", "abc@d.efg"]), ({**s, "format": "uri", "pattern": "^https://", "maxLength": 20}, ["https://a.b/c"], ["http://a.b", "https://a b", "https://aaaaaaaaaaaaaaaaaa"]), ({**s, "format": "uuid", "minLength": 36, "maxLength": 36}, ["123e4567-e89b-12d3-a456-426614174000"], ["123e4567"]), ({**s, "format": "date", "maxLength": 9}, [], [D]), ({**s, "format": "date", "maxLength": 255}, [D], ["x"]),
        ({"format": "date"}, [D, 1, None, [], {}], ["x"]), ({"type": ["string", "null"], "format": "date"}, [D, None], ["x", 1]), ({**s, "format": ""}, [], []), ({**s, "format": "Date"}, [], []),
        ({"type": "object", "propertyNames": {"format": "date"}}, [{D: 1}, {}], [{"x": 1}]), ({"type": "object", "propertyNames": {**s, "format": "uuid"}, "additionalProperties": {"type": "integer"}}, [{"123e4567-e89b-12d3-a456-426614174000": 1}], [{"x": 1}]), ({"type": "object", "properties": {"format": {"type": "string"}}}, [{"format": "x"}], []), ({"enum": [{"format": "color"}]}, [{"format": "color"}], []), ({"default": {"format": "color"}, "type": "string"}, ["x"], []),
        ({"if": {"format": "date"}, "then": True}, ["x"], []), ({"$defs": {"unused": {**s, "format": "color"}}, "type": "integer"}, [1], ["a"]), ({**s, "format": 5}, [], []), ({"$schema": "http://json-schema.org/draft-04/schema#", **s, "format": "uuid"}, [], ["x"]), ({"$schema": "http://json-schema.org/draft-07/schema#", "definitions": {"i": {"type": "integer"}}, "properties": {"a": {"$ref": "#/definitions/i", "format": "int32"}}}, [{"a": 1}], [{"a": "x"}]),
        ({"type": "object", "properties": {"d": {**s, "format": "date"}, "e": {**s, "format": "email"}}, "required": ["d"], "additionalProperties": False}, [{"d": D}, {"d": D, "e": "a@b"}], [{"d": "x"}, {"d": D, "e": "x"}]), ({"type": "array", "items": {**s, "format": "ipv6"}, "maxItems": 3}, [["::", "::1"]], [["x"]])]
    for schema, good, bad in cases:
        r = {}
        for m in ("FAST_COMPILE", "FAST_MASKS"):
            try:
                c = build(schema, m); d = lambda v: json.dumps(v, separators=(", ", ": "))
                r[m] = {k: v for k, v in (("REFUSED", [v for v in good if not takes(c, d(v)) and not takes(c, json.dumps(v, separators=(",", ":")))]), ("TAKEN", [v for v in bad if takes(c, d(v)) or takes(c, json.dumps(v, separators=(",", ":")))])) if v} or "ok"
            except glrmask.GLRMaskError as e: r[m] = "ERROR " + str(e)[:150]
        out(schema=schema, result=r["FAST_MASKS"] if r["FAST_MASKS"] == r["FAST_COMPILE"] else r)

def other():
    """Every other format name in use, and what the message says."""
    for n in "uri-reference iri iri-reference idn-email idn-hostname uri-template json-pointer relative-json-pointer regex password byte binary path file-path directory-path ipv4network ipv6network ipvanyaddress json-string uuid4 uuid1 color phone url int32 DateTime datetime date_time UUID ip hostname-port markdown html unix-time decimal".split():
        try: build({"type": "object", "properties": {"a": {"type": "string", "format": n}}}); said = "ok"
        except glrmask.GLRMaskError as e: said = str(e)
        out(format=n, said=said)

def one(f):
    import signal  # only stops between calls
    d = json.load(open(f, encoding="utf8")); names = collections.Counter()
    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("format"), str): names[x["format"]] += 1
            for v in x.values(): walk(v)
        elif isinstance(x, list): [walk(v) for v in x]
    walk(d["schema"]); r = {"name": os.path.basename(f)[:-5], "formats": dict(names)}
    if not names: return r
    def stop(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, stop); signal.alarm(60)
    try:
        t = time.perf_counter(); c = build(d["schema"]); r["ms"] = round((time.perf_counter() - t) * 1e3, 1)
        r["tests"] = [[bool(t["valid"]), any(takes(c, json.dumps(t["data"], ensure_ascii=False, separators=p)) for p in ((", ", ": "), (",", ":")))] for t in d["tests"]]
    except (glrmask.GLRMaskError, TimeoutError) as e: r["error"] = (str(e) or "timeout")[:200]
    signal.alarm(0); return r
def single(f): print(json.dumps(one(f)), flush=True)
def schemas(to):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    files = [f for f in sorted(glob.glob("bench/maskbench/data/*.json")) if '"format"' in open(f, encoding="utf8").read()]; t = time.time()
    def run(f):
        try:
            d = subprocess.run(["bash", "-c", "ulimit -v 9000000; exec timeout -s KILL 25 %s r82.py single %s" % (sys.executable, f)], capture_output=True, text=True)
            return json.loads(d.stdout)
        except ValueError: return {"name": os.path.basename(f)[:-5], "formats": {"?": 1}, "error": "killed after 25 s or out of memory"}
    with ThreadPoolExecutor(4) as p, open(to, "w", encoding="utf8") as f:
        for r in p.map(run, files): f.write(json.dumps(r) + "\n")
    print(len(files), "schemas", round(time.time() - t), "s", flush=True)
def compare(a, b):
    a, b = ({r["name"]: r for r in map(json.loads, open(x, encoding="utf8"))} for x in (a, b))
    c = collections.Counter(); why = collections.Counter(); valid_refused = []; still = []; other_err = []; slow = []; names = collections.Counter()
    for n, x in a.items():
        y = b[n]; c["all"] += 1
        if not x["formats"]: continue
        c["with format"] += 1
        for k in x["formats"]: names[k] += 1
        if "error" in x: c["main refuses too"] += 1; continue
        c["main builds"] += 1
        if "error" in y:
            c["refused now"] += 1; m = re.search(r'unknown format "(.*?)"', y["error"]); why[m[1] if m else "OTHER"] += 1
            if not m: other_err.append([n, y["error"]])
            continue
        slow.append([round(y["ms"] / x["ms"], 2), n, x["ms"], y["ms"]])
        for (v, p), (_, q) in zip(x["tests"], y["tests"]):
            c[("valid" if v else "invalid") + (" main takes" if p else " main refuses") + (", #82 takes" if q else ", #82 refuses")] += 1
            if v and p and not q: valid_refused.append([n, list(x["formats"])])
    out(counts=c, refused_because=why.most_common(60), other_errors=other_err[:20], formats=names.most_common(60)); slow.sort(reverse=True)
    out(valid_tests_refused_now=len(valid_refused), which=valid_refused[:60]); out(slowest_ratio=slow[:10], median=slow[len(slow) // 2][0] if slow else None, max_ms=[max(s[2] for s in slow), max(s[3] for s in slow)])

def gpt2():
    table = json.load(open("vocab.json", encoding="utf8")); back, n = {}, 0
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255: back[chr(b)] = b
        else: back[chr(256 + n)] = b; n += 1
    return glrmask.Vocab({i: bytes(back[c] for c in t) for t, i in table.items() if all(c in back for c in t)})
def times():
    import numpy as np
    v = gpt2(); build({"type": "string"}, vocab=v); s = {"type": "string"}
    rows = [(n, {**s, "format": n}) for n in TEN] + [("none", s)]
    for n in ("date-time", "uri", "email", "ipv6"):
        rows += [(n + " maxLength 100", {**s, "format": n, "maxLength": 100}), (n + " maxLength 2000", {**s, "format": n, "maxLength": 2000}), (n + " x20", {"type": "object", "properties": {"k%d" % i: {**s, "format": n} for i in range(20)}, "additionalProperties": False})]
    rows += [("uri pattern", {**s, "format": "uri", "pattern": "^https?://", "maxLength": 200}), ("email pattern", {**s, "format": "email", "pattern": "^.*@.*\\.com$"}), ("uri+email+date anyOf", {"anyOf": [{**s, "format": n} for n in ("uri", "email", "date", "ipv6", "hostname")]})]
    for name, schema in rows:
        for m in ("FAST_MASKS", "FAST_COMPILE"):
            try:
                b = min(timed(lambda: build(schema, m, v)) for _ in range(3)); c = build(schema, m, v); steps = []; r = random.Random(1)
                for _ in range(20):
                    st = c.start(); t = time.perf_counter(); mask = st.mask(); steps.append(time.perf_counter() - t)
                    for _ in range(60):
                        ok = np.flatnonzero(np.unpackbits(np.asarray(mask).view(np.uint8), bitorder="little"))
                        if not len(ok): break
                        tok = int(ok[r.randrange(len(ok))]); t = time.perf_counter()
                        st.commit_token(tok); mask = st.mask(); steps.append(time.perf_counter() - t)
                steps.sort(); out(name=name, mode=m, build_ms=round(b * 1e3, 1), us_max=round(steps[-1] * 1e6), us_p99=round(steps[int(len(steps) * .99)] * 1e6), us_p50=round(steps[len(steps) // 2] * 1e6))
            except Exception as e: out(name=name, mode=m, error=str(e)[:160])
def timed(f): t = time.perf_counter(); f(); return time.perf_counter() - t

if __name__ == "__main__":
    f, a = sys.argv[1], sys.argv[2:]
    globals()[f](*(int(x) if x.isdigit() else x for x in a))
