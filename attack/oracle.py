"""oracle.py FROM TO SECONDS OUT: plays the attack's steps (kinds 0-2) with an Earley recogniser instead of GLRMask and writes the expected sums, as many as fit in SECONDS per seed."""
import importlib.util, itertools, json, os, sys, time
from multiprocessing import Pool
s = importlib.util.spec_from_file_location("gen", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen.py")); gen = importlib.util.module_from_spec(s); s.loader.exec_module(gen)
M = (1 << 64) - 1; W = ["".join(p) for n in (1, 2, 3) for p in itertools.product("abc ", repeat=n)] + ["aaaaaaaa", "abababab", "aaaabbbbcccc", "b" * 20]; LEN = (len(W) + 31) // 32
def hashed(can):
    w = [0] * LEN
    for i in can: w[i // 32] |= 1 << i % 32
    h = 0xcbf29ce484222325
    for x in w: h = ((h ^ x) * 0x100000001b3) & M; h ^= h >> 29
    return h
class Out(Exception): pass
def play(a):
    seed, limit = a; end = time.time() + limit; e = gen.Earley(seed); sums = []; TR = {}
    for i, w in enumerate(W):
        t = TR
        for c in w: t = t.setdefault(c, {})
        t["#"] = i
    def mask(sets):
        can = []; todo = [(sets, TR)]
        while todo:
            if time.time() > end: raise Out
            at, t = todo.pop()
            for c, n in t.items():
                if c == "#": can.append(n)
                else:
                    new = e.feed(at, c)
                    if new is not None: todo.append((new, n))
        return sorted(can)
    try:
        r = gen.R(seed ^ 0xabcdef); st = e.begin(); pool = [(st, mask(st))]; sums.append(hashed(pool[0][1]))
        for step in range(90):
            at = len(pool) - 1 if r.below(3) > 0 else r.below(len(pool)); state, can = pool[at]
            if step % 9 == 8 and can:
                first = r.below(1 << 20); got = []
                for w in range(4):
                    q, own, c, h = gen.R(first * 4 + w), state, can, 0
                    for _ in range(4):
                        if not c: break
                        own = e.feed(own, W[c[q.below(len(c))]]); c = mask(own); h = hashed(c) ^ e.accepts(own)
                    got.append(h)
                sums += got; continue
            wrong = r.below(12) == 0 or not can; token = r.below(len(W)) if wrong else can[r.below(len(can))]; own = e.feed(state, W[token])
            if own is None: sums.append([hashed(can) ^ e.accepts(state), hashed([])]); continue   # refused: unchanged, or nothing allowed
            c = mask(own); sums.append(hashed(c) ^ e.accepts(own) ^ 2)
            if len(pool) < 6: pool.append((own, c))
            else:
                last = len(pool) - 1; to = last if r.below(2) == 0 else r.below(6); pool[to] = (own, c); pool[to], pool[last] = pool[last], pool[to]
    except Out: pass
    return dict(seed=seed, sums=sums)
if __name__ == "__main__":
    a, b, lim = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    with Pool() as p, open(sys.argv[4], "w") as f:
        for d in p.imap_unordered(play, [(k, lim) for k in range(a, b) if k % 4 != 3]): f.write(json.dumps(d) + "\n")
