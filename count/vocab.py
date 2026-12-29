import json, struct, sys
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1]); by = {i: s for s, i in t.get_vocab().items()}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
back = {chr(c): b for b, c in zip(bs, cs)}
special = {i for i, a in t.get_added_tokens_decoder().items()}
with open("vocab.bin", "wb") as f:
    for i in range(max(by) + 1):
        w = b"" if i in special or i not in by else bytes(back[c] for c in by[i])
        f.write(struct.pack("<I", len(w)) + w)
