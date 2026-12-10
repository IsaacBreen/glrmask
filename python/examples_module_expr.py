"""Small canonical assembly example; run against the installed glrmask wheel."""
from glrmask import Expr, Grammar, Module, MaskStrategy, Vocab

vocab = Vocab({0: b'xay', 1: b'xby'})
child = Module(Grammar.from_lark('start: "a"'), vocab)
child.precompile(mask_strategy=MaskStrategy.FAST_MASKS)
parent = Module(Grammar.from_glrm(
    'glrm 1; start start; extern grammar child; nt start = "x" child "y";'
), vocab)
parent.bind('child', child)
restored = Module.load(parent.save(), vocab)
assert restored.compile().start().mask().tolist() == [1]

choice = Expr.choice(child, Grammar.from_lark('start: "b"'))
parent2 = Module(Grammar.from_glrm(
    'glrm 1; start start; extern grammar child; nt start = "x" child "y";'
), vocab)
parent2.bind('child', choice)
assert parent2.compile().start().mask().tolist() == [3]
