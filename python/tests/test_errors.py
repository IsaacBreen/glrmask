import pytest
import glrmask

def test_error_base_and_syntax():
    assert glrmask.GLRMaskError.__base__ is Exception
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Grammar.from_glrm("start s nt s = )")
    assert exc.value.kind == "syntax"

def test_invalid_input():
    g = glrmask.Grammar.from_glrm("start s extern token E nt s = E")
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module(g, glrmask.Vocab({0: b"a"})).bind("missing", glrmask.TokenSet([0]))
    assert exc.value.kind == "invalid_input"
    with pytest.raises(glrmask.GLRMaskError) as exc:
        g.compile(glrmask.Vocab({0: b"a"}))
    assert exc.value.kind == "invalid_input"
    g = glrmask.Module(g, glrmask.Vocab({0: b"a"}))
    g.bind("E", glrmask.TokenSet([0]))
    with pytest.raises(glrmask.GLRMaskError) as exc:
        g.bind("E", glrmask.TokenSet([0]))
    assert exc.value.kind == "invalid_input"

def test_wrong_type_and_missing_key():
    g = glrmask.Grammar.from_glrm("start s extern token E nt s = E")
    with pytest.raises(TypeError):
        glrmask.Module(g, glrmask.Vocab({0: b"a"})).bind("E", object())
    with pytest.raises(KeyError):
        g.externs["missing"]

def test_serialization():
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module.load(b"bad", glrmask.Vocab({0: b"a"}))
    assert exc.value.kind == "serialization"

def test_resource_limit():
    expr = glrmask.Expr.literal("a")
    for _ in range(70):
        expr = glrmask.Expr.sequence([expr])
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Grammar.from_expr(expr)
    assert exc.value.kind == "resource_limit"

def test_vocab_mismatch_and_buffer_too_small():
    import numpy as np
    v1 = glrmask.Vocab({0: b"a"})
    v2 = glrmask.Vocab({0: b"z"})
    m = glrmask.Module(glrmask.Grammar.from_lark('start: "a"'), v1)
    m.precompile()
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module.load(m.save(), v2)
    assert exc.value.kind == "vocab_mismatch"
    s = m.compile().start()
    with pytest.raises(glrmask.GLRMaskError) as exc:
        s.fill_mask(np.empty(0, dtype=np.uint32))
    assert exc.value.kind == "buffer_too_small"
