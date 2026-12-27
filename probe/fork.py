"""fork.py: builds before a fork, then builds, masks and commits in the child."""
import itertools, json, os, signal, sys, time, glrmask as g
vocab = g.Vocab({i: bytes([i]) for i in range(256)} | {256 + i: w.encode() for i, w in enumerate(["ab", "name", "true", "12", '":', '", "'])})
big = {"type": "object", "properties": {f"p{i}": {"type": ["string", "integer", "array"], "maxLength": 40} for i in range(60)}, "required": ["p3"]}
S = g.MaskStrategy
def work(mode, schema):
    if mode.startswith("SAVE"):
        c = g.Grammar.from_json_schema(schema).compile(vocab, mask_strategy=S.FAST_COMPILE); g.Constraint.load(c.save(), vocab).start().mask(); return
    s = g.Grammar.from_json_schema(schema).compile(vocab, mask_strategy=getattr(S, mode)).start(); s.mask(); s.commit_token(ord("{")); s.mask()
print(g.__version__ if hasattr(g, "__version__") else "", "RAYON", os.environ.get("RAYON_NUM_THREADS"), "THREADS", os.environ.get("GLRMASK_COMPILE_THREADS"))
def forked(before, after):
    a = os.fork()                      # a fresh parent for every case
    if a == 0:
        for m, s in before: work(m, s)
        c = os.fork()
        if c == 0:
            try:
                for m, s in after: work(m, s)
                os._exit(0)
            finally: os._exit(2)
        end = time.monotonic() + 25
        while time.monotonic() < end:
            p, st = os.waitpid(c, os.WNOHANG)
            if p: os._exit(0 if st == 0 else 3)
            time.sleep(.01)
        os.kill(c, signal.SIGKILL); os.waitpid(c, 0); os._exit(4)
    return {0: "ok", 3: "FAILED", 4: "HANGS"}.get(os.waitstatus_to_exitcode(os.waitpid(a, 0)[1]), "parent failed")
small = {"type": "object"}
for size, schema in (("small", small), ("large", big)):
    for x, y in itertools.product(("FAST_COMPILE", "FAST_MASKS", "SAVE+LOAD"), repeat=2):
        print(f"  {size:6} {x:13} then in the child {y:13} {forked([(x, schema)], [(y, schema)])}", flush=True)
