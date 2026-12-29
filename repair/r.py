import json, subprocess, sys, threading, time
def chain(n, link): return json.dumps({"$defs": {**{f"d{i}": json.loads(json.dumps(link).replace("NEXT", f"#/$defs/d{i+1}")) for i in range(n)}, f"d{n}": {"type": "object"}}, "$ref": "#/$defs/d0"})
N = {"$ref": "NEXT"}
LINK = {"items": {"type": "array", "items": N}, "null": {"anyOf": [N, {"type": "null"}]}, "allOf twice": {"allOf": [N, N]}, "anyOf twice": {"anyOf": [N, N]}}
CASES = [("items", n) for n in (100, 400, 1500)] + [("null", n) for n in (400, 1500)] + [(k, n) for k in ("allOf twice", "anyOf twice") for n in (8, 10, 12, 14, 16, 18, 20, 60)]
def child(link, n, mode):
    import glrmask, resource
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    def work():
        t = time.time(); g = glrmask.Grammar.from_json_schema(chain(n, LINK[link])); print("read %.2f s" % (time.time() - t), end="; ", flush=True)
        t = time.time(); g.compile(v, mask_strategy=getattr(glrmask.MaskStrategy, mode)); print("built %.2f s" % (time.time() - t), end="", flush=True)
    v = glrmask.Vocab({bytes([b]): b for b in range(256)}) if False else make(glrmask)
    threading.stack_size(2 << 20); t = threading.Thread(target=work); t.start(); t.join()
def make(glrmask):
    e = None
    for a in ([(b, bytes([b])) for b in range(256)], {b: bytes([b]) for b in range(256)}, {bytes([b]): b for b in range(256)}, [bytes([b]) for b in range(256)]):
        try: return glrmask.Vocab(a)
        except Exception as x: e = x
    raise e
if len(sys.argv) > 1: child(sys.argv[1], int(sys.argv[2]), sys.argv[3])
else:
    from concurrent.futures import ThreadPoolExecutor
    def run(c):
        (link, n), mode, py = c
        try:
            d = subprocess.run([f"{py}/bin/python", "repair/r.py", link, str(n), mode], capture_output=True, text=True, timeout=40); end = "exit %d" % d.returncode; out, err = d.stdout, d.stderr
        except subprocess.TimeoutExpired as x: end = "KILLED after 40 s"; out = (x.stdout or b"").decode(); err = ""
        return f"{py:5} {mode:13} {link:12} {n:5}  {out} [{end}] {err.strip().splitlines()[-1][:160] if err.strip() else ''}"
    todo = [(c, m, p) for p in ("vold", "vnew") for m in ("FAST_COMPILE", "FAST_MASKS") for c in CASES]
    with ThreadPoolExecutor(3) as p:
        for line in p.map(run, todo): print("R", line, flush=True)
