"""Where a build is while it's past its time limit, and how that grows."""
import json, subprocess, sys, threading, time, os
from r83 import make, vocab
def words(n): return "lark", 'start: (' + "|".join('"w%dx"' % (i * 7919) for i in range(n)) + ')+'
def words_plain(n): return "lark", 'start: ' + "|".join('"w%dx"' % (i * 7919) for i in range(n))
def names(n): return "json", json.dumps({"type": "object", "properties": {"w%dx" % (i * 7919): {"type": "integer"} for i in range(n)}, "additionalProperties": False})
def doubling(n): return "lark", 'start: T0\n' + "\n".join('T%d: T%d T%d' % (i, i + 1, i + 1) for i in range(n)) + '\nT%d: "q" | "p"' % n
def doubling_one(n): return "lark", 'start: T0\n' + "\n".join('T%d: T%d T%d' % (i, i + 1, i + 1) for i in range(n)) + '\nT%d: "q"' % n
def one(what, n, mode, limit):
    import glrmask
    g = make(*globals()[what](int(n))); v = vocab()
    kw = {} if limit == "none" else {"time_limit": float(limit)}
    t = time.perf_counter()
    try: g.compile(v, mask_strategy=getattr(glrmask.MaskStrategy, mode), **kw); said = "ok"
    except glrmask.GLRMaskError as e: said = str(e)[43:130]
    print(json.dumps({"s": round(time.perf_counter() - t, 2), "said": said}), flush=True)
def sizes(limit="1"):
    for what, ns in (("words", (1000, 2500, 5000, 10000, 20000)), ("words_plain", (2500, 5000, 20000)), ("names", (2500, 5000)), ("doubling", (16, 19, 22, 24, 26)), ("doubling_one", (19, 24, 26))):
        for n in ns:
            for mode in ("FAST_MASKS", "FAST_COMPILE"):
                try: d = subprocess.run([sys.executable, __file__, "one", what, str(n), mode, limit], capture_output=True, text=True, timeout=100); r = d.stdout.strip() or "died %d %s" % (d.returncode, d.stderr[-150:])
                except subprocess.TimeoutExpired: r = "over 100 s"
                print(what, n, mode, "limit", limit, r, flush=True)
def stacks():
    for what, n, mode in (("doubling", 26, "FAST_COMPILE"), ("doubling", 26, "FAST_MASKS"), ("words", 20000, "FAST_COMPILE")):
        p = subprocess.Popen([sys.executable, __file__, "one", what, str(n), mode, "5"])
        for wait in (14, 10, 15):
            time.sleep(wait); print("=====", what, n, mode, flush=True)
            o = subprocess.run(["sudo", "gdb", "-p", str(p.pid), "-batch", "-ex", "thread apply all bt 40"], capture_output=True, text=True).stdout
            for block in o.split("\nThread ")[1:]:
                if "glrmask" in block and block.count("\n") > 6 and not ("futex" in block.split("\n")[1] ): print("\n".join(l[:230] for l in block.split("\n")[:36]), flush=True)
        p.kill()
def memory():
    """A list of words with a memory limit: the real memory, looked at from outside."""
    for n in (5000, 10000, 20000):
        for mode in ("FAST_MASKS", "FAST_COMPILE"):
            code = "import glrmask;from where import *;g=make(*words(%d));v=vocab();print('go',flush=True)\ntry: g.compile(v,mask_strategy=glrmask.MaskStrategy.%s,memory_limit=256<<20,time_limit=5.0);print('ok')\nexcept Exception as e: print(str(e)[43:110])" % (n, mode)
            p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True); p.stdout.readline(); t = time.time(); peak = 0
            while p.poll() is None and time.time() - t < 90 and peak < 11 << 20:
                try: peak = max(peak, next(int(l.split()[1]) for l in open("/proc/%d/status" % p.pid) if l.startswith("VmRSS")))
                except (StopIteration, OSError): break
                time.sleep(0.02)
            took = time.time() - t; done = p.poll() is not None; p.kill()
            print("memory", n, mode, "limit 256 MiB + 5 s: real peak", peak >> 10, "MiB after", round(took, 2), "s", p.stdout.read().strip() if done else "STOPPED BY ME", flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
