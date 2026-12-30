"""gen.py SEED...: prints the attack's grammars. prefixes(seed, text): which texts are a beginning, by an Earley table over letters."""
import re, sys
M = (1 << 64) - 1
class R:
    def __init__(s, x): s.x = x & M
    def below(s, n): s.x = (s.x * 6364136223846793005 + 1442695040888963407) & M; return (s.x >> 33) % n
def grammar(seed):
    r = R(((seed * 0x9e3779b97f4a7c15) & M) ^ 77)
    for _ in range(5): r.below(2)
    kind = seed % 4; count = 2 + r.below(3); out = "start n0\n"
    if kind == 3: out += "ignore W\nt W = / /\nt T = /a+/\nt U = /[ab]b?/\n"
    for n in range(count):
        alts = []
        for _ in range(1 + r.below(4)):
            ln = r.below(4) if kind == 2 else 1 + r.below(4); rhs = []
            for _ in range(ln):
                if r.below(100) < 55: rhs.append(f"n{r.below(count)}")
                elif kind == 3: rhs.append(["T", "U", "'c'", "'ab'"][r.below(4)])
                else: rhs.append(["'a'", "'b'", "'c'"][r.below(3)])
            if kind == 1 and r.below(3) > 0:
                own = f"n{0 if r.below(3) == 0 else n}"; w = r.below(3)
                if w == 0: rhs = [own] + rhs + [own]
                elif w == 1: rhs = [own] + rhs
                else: rhs = rhs + [own]
            alts.append(" ".join(rhs or ['""']))
        alts.append(["T", "U"][r.below(2)] if kind == 3 else ["'a'", "'b'"][r.below(2)])
        out += f"nt n{n} = {' | '.join(alts)}\n"
    return out
def rules(seed):
    g = {}
    for l in grammar(seed).splitlines():
        if l.startswith("nt "): n, b = l[3:].split(" = "); g[n] = [[] if a == '""' else a.split() for a in b.split(" | ")]
    if seed % 4 == 3:  # letters: T = a+, U = a|b then maybe b, spaces between terminals
        g = {n: [[x if x in g else {"T": "@T", "U": "@U", "'c'": "@c", "'ab'": "@ab"}[x] for x in a] for a in v] for n, v in g.items()}
        g |= {"@W": [[], ["' '", "@W"]], "@T": [["'a'", "@T1"]], "@T1": [["@W"], ["'a'", "@T1"]], "@U": [["'a'", "@W"], ["'b'", "@W"], ["'a'", "'b'", "@W"], ["'b'", "'b'", "@W"]], "@c": [["'c'", "@W"]], "@ab": [["'a'", "'b'", "@W"]], "@S": [["@W", "n0"]]}
    return g, ("@S" if seed % 4 == 3 else "n0")
class Earley:
    def __init__(s, seed):
        s.g, s.start = rules(seed); s.empty = set(); ch = True
        while ch:
            ch = False
            for n, v in s.g.items():
                if n not in s.empty and any(all(x in s.empty for x in a) for a in v): s.empty.add(n); ch = True
    def close(s, sets, new):
        i = len(sets); seen = set(new); q = list(new); sets.append(seen)
        def put(x):
            if x not in seen: seen.add(x); q.append(x)
        while q:
            n, a, d, o = q.pop(); body = s.g[n][a]
            if d == len(body):
                for m, b, e, p in list(sets[o]):
                    if e < len(s.g[m][b]) and s.g[m][b][e] == n: put((m, b, e + 1, p))
            elif body[d] in s.g:
                for b in range(len(s.g[body[d]])): put((body[d], b, 0, i))
                if body[d] in s.empty: put((n, a, d + 1, o))
        return seen
    def begin(s): sets = []; s.close(sets, [(s.start, a, 0, 0) for a in range(len(s.g[s.start]))]); return sets
    def feed(s, sets, text):
        """A new list of sets, or None if the text stops being a beginning."""
        sets = list(sets)
        for c in text:
            new = [(n, a, d + 1, o) for n, a, d, o in sets[-1] if d < len(s.g[n][a]) and s.g[n][a][d] == f"'{c}'"]
            if not new: return None
            s.close(sets, new)
        return sets
    def accepts(s, sets): return any(n == s.start and d == len(s.g[n][a]) and o == 0 for n, a, d, o in sets[-1])
if __name__ == "__main__":
    for k in sys.argv[1:]: print("#", k); print(grammar(int(k)))
