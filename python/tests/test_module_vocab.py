"""A Module is created for one vocabulary."""
import pytest
import glrmask
from glrmask import Expr, Grammar, Module, TokenSet, Vocab

HOST = 'glrm 1; start s; extern grammar child; nt s = "a" child;'


def vocab():
    return Vocab({0: b"a", 1: b"b", 2: b"ab"})


def other_vocab():
    # Same IDs, one token's bytes differ.
    return Vocab({0: b"a", 1: b"b", 2: b"ba"})


def host(v):
    return Module(Grammar.from_glrm(HOST), v)


def child():
    return Grammar.from_lark('start: "b"')


def mismatch(call):
    with pytest.raises(glrmask.GLRMaskError) as exc:
        call()
    assert exc.value.kind == "vocab_mismatch"
    return exc.value


def test_bind_rejects_a_constraint_for_another_vocabulary():
    constraint = child().compile(other_vocab())
    error = mismatch(lambda: host(vocab()).bind("child", constraint))
    assert '"child"' in str(error)


def test_bind_rejects_a_constraint_for_another_vocabulary_inside_an_expr():
    constraint = child().compile(other_vocab())
    expr = Expr.sequence(Expr.literal("b"), constraint)
    error = mismatch(lambda: host(vocab()).bind("child", expr))
    assert '"child"' in str(error)


def test_bind_rejects_a_module_for_another_vocabulary():
    other = Module(child(), other_vocab())
    mismatch(lambda: host(vocab()).bind("child", other))
    mismatch(lambda: host(vocab()).bind("child", Expr.choice(other, Expr.literal("b"))))


def test_bind_accepts_an_equal_vocabulary():
    module = host(vocab())
    module.bind("child", child().compile(vocab()))
    module.compile()


def test_token_sets_are_not_checked():
    module = Module(Grammar.from_glrm('glrm 1; start s; extern token end; nt s = "a" end;'), vocab())
    module.bind("end", TokenSet([7]))


def test_load_rejects_another_vocabulary():
    module = host(vocab())
    module.bind("child", child())
    module.precompile()
    data = module.save()
    mismatch(lambda: Module.load(data, other_vocab()))
    loaded = Module.load(data, vocab())
    assert loaded.compile().start().mask().tolist() == module.compile().start().mask().tolist()


def test_save_without_precompile_records_the_vocabulary():
    data = host(vocab()).save()
    mismatch(lambda: Module.load(data, other_vocab()))
    loaded = Module.load(data, vocab())
    loaded.bind("child", child())
    loaded.compile()


def test_copy_keeps_the_vocabulary():
    base = host(vocab())
    base.precompile()
    copy = base.copy()
    mismatch(lambda: copy.bind("child", child().compile(other_vocab())))
    copy.bind("child", child())
    copy.compile()


def test_vocab_is_required():
    with pytest.raises(TypeError):
        Module(child())
    with pytest.raises(TypeError):
        Module(child(), "not a vocab")
    with pytest.raises(TypeError):
        host(vocab()).compile(vocab())
    with pytest.raises(TypeError):
        Module.load(host(vocab()).save())

def test_precompiling_one_module_leaves_others_from_the_same_grammar_untouched():
    grammar = Grammar.from_glrm(HOST)
    a = Module(grammar, vocab())
    b = Module(grammar, other_vocab())
    b_before, plain = b.save(), Module(grammar, vocab()).save()
    a.precompile(mask_strategy=glrmask.MaskStrategy.FAST_MASKS)
    assert a.save() != plain
    assert b.save() == b_before
    assert Module(grammar, vocab()).save() == plain
    mismatch(lambda: Module.load(b.save(), vocab()))
    b = Module.load(b.save(), other_vocab())
    b.bind("child", child())
    b.compile()
