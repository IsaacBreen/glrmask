"""Tests for v1 API rules and semantics."""

from collections.abc import Mapping
import copy
import numpy as np
import pytest
import glrmask

HOST = 'glrm 1; start start; extern grammar child; nt start = "x" child "y";'
TWO_EXTERNS = 'glrm 1; start start; extern token A; extern grammar B; nt start = A B;'
MARK = 'glrm 1; start start; extern token MARK; nt start = MARK;'


def vocab():
    return glrmask.Vocab({0: b"x", 1: b"a", 2: b"b", 3: b"y", 4: b"xay", 5: b"xb", 63: b""})




def test_rebinding_error():
    m = glrmask.Module(glrmask.Grammar.from_glrm(TWO_EXTERNS))
    m = m.bind("A", glrmask.TokenSet([1]))
    with pytest.raises(glrmask.GLRMaskError, match="already bound"):
        m = m.bind("A", glrmask.TokenSet([1]))


def test_qualified_paths_rejected():
    m = glrmask.Module(glrmask.Grammar.from_glrm(HOST))
    with pytest.raises(glrmask.GLRMaskError, match="there is no extern named"):
        m = m.bind("child::sub", glrmask.Grammar.from_lark('start: "a"'))


def test_open_child_rejected():
    open_child = glrmask.Module(glrmask.Grammar.from_glrm(MARK))
    parent = glrmask.Module(glrmask.Grammar.from_glrm(HOST))
    # Binding open child to parent raises ValueError
    with pytest.raises(glrmask.GLRMaskError, match="unbound externs"):
        parent = parent.bind("child", open_child)
    # Expr.choice / sequence with open child raises ValueError immediately
    with pytest.raises(glrmask.GLRMaskError, match="unbound externs"):
        glrmask.Expr.choice(open_child, glrmask.Grammar.from_lark('start: "a"'))
    with pytest.raises(glrmask.GLRMaskError, match="unbound externs"):
        glrmask.Expr.sequence(open_child)


def test_externs_mapping_semantics():
    m = glrmask.Module(glrmask.Grammar.from_glrm(TWO_EXTERNS))
    externs = m.externs
    assert isinstance(externs, Mapping)
    assert len(externs) == 2
    assert "A" in externs
    assert "B" in externs
    assert "C" not in externs

    # Declaration order preserved
    assert list(externs) == ["A", "B"]
    from collections.abc import KeysView, ValuesView, ItemsView
    assert isinstance(externs.keys(), KeysView)
    assert isinstance(externs.values(), ValuesView)
    assert isinstance(externs.items(), ItemsView)
    assert list(externs.keys()) == ["A", "B"]
    assert externs.keys() == {"A", "B"}
    assert "A" in externs.keys()
    assert list(externs.values()) == [externs["A"], externs["B"]]
    assert list(externs.items()) == [("A", externs["A"]), ("B", externs["B"])]

    # Item access
    a = externs["A"]
    assert a.name == "A"
    assert a.kind == "token"

    b = externs["B"]
    assert b.name == "B"
    assert b.kind == "grammar"

    with pytest.raises(KeyError):
        _ = externs["missing"]

    assert externs.get("A").name == "A"
    assert externs.get("missing") is None
    assert externs.get("missing", 42) == 42

    # Unbound view
    assert list(externs.unbound) == ["A", "B"]
    assert isinstance(externs.unbound, Mapping)
    assert externs.unbound.unbound == externs.unbound

    # After binding A, unbound only has B, but externs still has A and B
    m = m.bind("A", glrmask.TokenSet([1]))
    assert list(m.externs.unbound) == ["B"]
    assert list(m.externs) == ["A", "B"]


def test_copies_are_the_same_module():
    m = glrmask.Module(glrmask.Grammar.from_glrm(TWO_EXTERNS))
    assert not hasattr(m, "clone")

    assert not hasattr(m, "copy")
    assert copy.copy(m) is m
    assert copy.deepcopy(m) is m

    bound = m.bind("A", glrmask.TokenSet([1]))
    assert "A" in m.externs.unbound
    assert "A" not in bound.externs.unbound


def test_compile_options_and_save_load_roundtrip():
    v = vocab()
    g = glrmask.Grammar.from_lark('start: "a"')
    m = glrmask.Module(g)
    m = m.precompile(
        v,
        mask_strategy=glrmask.MaskStrategy.FAST_MASKS,
    )

    # Preferences have distinct identities.
    assert glrmask.MaskStrategy.FAST_COMPILE != glrmask.MaskStrategy.FAST_MASKS

    # Save / load round-trip preserves retained work; options are supplied per compile.
    saved = m.save()
    loaded = glrmask.Module.load(saved, v)
    assert loaded.compile(
        v,
        mask_strategy=glrmask.MaskStrategy.FAST_COMPILE,
    ).start().mask().tolist() == m.compile(v).start().mask().tolist()


def test_expr_literal_str_rejection_and_empty_choice():
    v = vocab()
    # Expr.literal accepts str and bytes
    lit_str = glrmask.Expr.literal("x")
    lit_bytes = glrmask.Expr.literal(b"x")
    assert isinstance(lit_str, glrmask.Expr)
    assert isinstance(lit_bytes, glrmask.Expr)

    # Plain str in Expr.choice / sequence raises TypeError mentioning Expr.literal
    with pytest.raises(TypeError, match="wrap them in a literal expression"):
        glrmask.Expr.choice("x")
    with pytest.raises(TypeError, match="wrap them in a literal expression"):
        glrmask.Expr.sequence("x")

    # A list or tuple of parts raises TypeError: parts are separate arguments
    for build in (glrmask.Expr.choice, glrmask.Expr.sequence):
        for parts in ([glrmask.Expr.literal("x")], (glrmask.Expr.literal("x"),)):
            with pytest.raises(TypeError, match="separate arguments"):
                build(parts)

    # Empty choice matches nothing, does not error
    empty_choice = glrmask.Expr.choice()
    assert isinstance(empty_choice, glrmask.Expr)

    # Empty sequence matches empty string
    empty_seq = glrmask.Expr.sequence()
    assert isinstance(empty_seq, glrmask.Expr)


def test_grammar_compile_sugar():
    v = vocab()
    g = glrmask.Grammar.from_lark('start: "a"')
    sugar_constraint = g.compile(
        v,
        mask_strategy=glrmask.MaskStrategy.FAST_MASKS,
    )
    module_constraint = glrmask.Module(g).compile(
        v,
        mask_strategy=glrmask.MaskStrategy.FAST_MASKS,
    )
    assert np.array_equal(sugar_constraint.start().mask(), module_constraint.start().mask())

    # Grammar is source-only
    assert not hasattr(g, "bind")
    assert not hasattr(g, "prepare")
    assert not hasattr(g, "module")
    assert not hasattr(g, "unbound")
    assert hasattr(g, "externs")
    assert not hasattr(g, "clone")
    assert not hasattr(g, "exact")

def test_singleton_expression_binding_matches_direct():
    v = glrmask.Vocab({0: b"a"})
    g = glrmask.Grammar.from_lark('start: "a"')
    m = glrmask.Module(g)
    c = m.compile(v)
    for value, kind, token in [(g, "grammar", 0), (m, "grammar", 0),
                               (c, "grammar", 0), (glrmask.Expr.literal(b"a"), "grammar", 0),
                               (glrmask.TokenSet([99]), "token", 99)]:
        host = glrmask.Grammar.from_glrm(f"extern {kind} T start root nt root=T")
        direct = glrmask.Module(host)
        direct = direct.bind("T", value)
        for expr in [glrmask.Expr.choice(value), glrmask.Expr.sequence(value)]:
            wrapped = glrmask.Module(host)
            wrapped = wrapped.bind("T", expr)
            a = direct.compile(v).start()
            b = wrapped.compile(v).start()
            assert list(a.mask()) == list(b.mask())
            assert a.commit_token(token) and b.commit_token(token)
            assert list(a.mask()) == list(b.mask())
            assert a.is_accepting() and b.is_accepting()
