"""Target public API contract tests for v1 API.

No live tokenizer/model, network, or large vocabulary is required.
"""

import gc
import numpy as np
import pytest
import glrmask

from mask_helpers import token_allowed, unpack_mask

MODES = [
    {},
    {"mask_strategy": glrmask.MaskStrategy.FAST_MASKS},
    {"mask_strategy": glrmask.MaskStrategy.FAST_COMPILE},
]


TOKENS = {0: b"x", 1: b"a", 2: b"b", 3: b"y", 4: b"xay", 7: b"a", 63: b"", 127: b""}
HOST = 'glrm 1; start start; extern grammar child; nt start = "x" child "y";'
MARK = 'glrm 1; start start; extern token MARK; nt start = MARK;'


def vocab(entries=None):
    return glrmask.Vocab(TOKENS if entries is None else entries)


def accepting(state):
    value = state.is_accepting
    return bool(value() if callable(value) else value)


def _bound_snapshot(source, name, value, vocab):
    """Preserve fixture snapshots while exercising public single-item mutation."""
    m = glrmask.Module(source, vocab) if isinstance(source, glrmask.Grammar) else source.copy()
    assert m.bind(name, value) is None
    return m


def test_public_types_exist_without_exposing_backend_selection():
    for name in ["Grammar", "Module", "Constraint", "ConstraintState", "Vocab", "TokenSet", "MaskStrategy"]:
        assert hasattr(glrmask, name), name
    for strategy in (glrmask.MaskStrategy,):
        assert len({strategy.AUTO, strategy.FAST_COMPILE, strategy.FAST_MASKS}) == 3
        assert not hasattr(strategy, "PARSER_DWA")
        assert not hasattr(strategy, "TOKEN_TRIE")


def test_source_child_uses_immutable_bind_and_compiled_child_is_accepted():
    v = vocab()
    parent = glrmask.Grammar.from_glrm(HOST)
    child = glrmask.Grammar.from_lark('start: "a"')
    c = _bound_snapshot(parent, "child", child, v).compile()
    state = c.start()
    mask = np.asarray(state.mask())
    assert mask.dtype == np.uint32
    assert token_allowed(mask, 4)
    assert state.commit_token(4)
    assert accepting(state)
    with pytest.raises((glrmask.GLRMaskError, RuntimeError)):
        parent.compile(v)
    compiled = child.compile(v)
    direct = _bound_snapshot(parent, "child", compiled, v).compile().start()
    wrapped = _bound_snapshot(parent, "child", glrmask.Expr.sequence(compiled), v).compile().start()
    assert direct.mask().tolist() == wrapped.mask().tolist()
    assert direct.commit_token(4) and wrapped.commit_token(4)
    assert direct.is_accepting() and wrapped.is_accepting()


def test_module_save_load_remains_open_and_immutable():
    v = vocab()
    host = glrmask.Module(glrmask.Grammar.from_glrm(HOST), v)
    host.precompile()
    artifact = host.save()
    assert isinstance(artifact, bytes)
    loaded = glrmask.Module.load(artifact, v)
    child = glrmask.Module(glrmask.Grammar.from_lark('start: "a"'), v)
    bound = _bound_snapshot(loaded, "child", child, v).compile()
    assert token_allowed(bound.start().mask(), 4)
    for open_mod in [host, loaded]:
        with pytest.raises((glrmask.GLRMaskError, RuntimeError)):
            open_mod.compile()
    with pytest.raises((glrmask.GLRMaskError, RuntimeError)):
        glrmask.Constraint.load(artifact, v)


def test_exact_values_survive_original_vocab_lifetime_and_keep_ids():
    value = glrmask.TokenSet([63, 7])
    gc.collect()
    v = vocab()
    assert repr(value) == "TokenSet([range(7, 8), range(63, 64)])"
    c = _bound_snapshot(glrmask.Grammar.from_glrm(MARK), "MARK", value, v).compile()
    mask = c.start().mask()
    assert token_allowed(mask, 7) and token_allowed(mask, 63)
    assert not token_allowed(mask, 1)  # Same bytes as token 7, not the same token ID.
    empty = glrmask.TokenSet([])
    assert empty == glrmask.TokenSet([])
    for mode in MODES:
        m = glrmask.Module(glrmask.Grammar.from_glrm(MARK), v)
        m.bind("MARK", empty)
        impossible = _module_expr(glrmask.Expr.sequence(m, glrmask.TokenSet([127])), v).compile(**mode)
        state = impossible.start()
        assert not accepting(state) and not state.mask().any()
        assert state.forced_bytes() == b"" and state.forced_bytes() == b""
    assert glrmask.TokenSet([7, 7]) == glrmask.TokenSet([7])


def test_nested_path_and_open_child_are_rejected():
    v = vocab()
    child = glrmask.Module(glrmask.Grammar.from_glrm(MARK), v)
    parent = glrmask.Module(glrmask.Grammar.from_glrm(HOST), v)
    with pytest.raises(glrmask.GLRMaskError, match="unbound externs"):
        parent.bind("child", child)
    with pytest.raises(glrmask.GLRMaskError, match="there is no extern named"):
        parent.bind("child::MARK", glrmask.TokenSet([7]))
    child.bind("MARK", glrmask.TokenSet([7]))
    parent.bind("child", child)
    c = parent.compile()
    state = c.start()
    assert not token_allowed(state.mask(), 4)
    assert state.commit_token(0)
    assert token_allowed(state.mask(), 7) and not token_allowed(state.mask(), 1)
    assert state.commit_token(7)
    assert state.commit_token(3)
    assert accepting(state)


def test_precompiled_module_with_precompiled_child():
    v = vocab()
    child = glrmask.Module(glrmask.Grammar.from_glrm(MARK), v)
    child.bind("MARK", glrmask.TokenSet([7]))
    child.precompile()
    parent = glrmask.Module(glrmask.Grammar.from_glrm(HOST), v)
    parent.precompile()
    parent.bind("child", child)
    state = parent.compile().start()
    for token in [0, 7, 3]:
        assert token_allowed(state.mask(), token)
        assert state.commit_token(token)
    assert accepting(state)


def test_state_retains_constraint_after_python_owner_is_collected():
    v = vocab()
    constraint = glrmask.Grammar.from_lark('start: "a"').compile(v)
    state = constraint.start()
    del constraint, v
    gc.collect()
    assert token_allowed(state.mask(), 1)
    assert state.commit_token(1)
    assert accepting(state)


def test_token_membership_is_checked_against_target_without_identity_guarantees():
    v = vocab()
    different = dict(TOKENS)
    different[7] = b"changed"
    desc = _bound_snapshot(glrmask.Grammar.from_glrm(MARK), "MARK", glrmask.TokenSet([7]), v)
    for target in [v, vocab(different)]:
        mask = _bound_snapshot(glrmask.Grammar.from_glrm(MARK), "MARK", glrmask.TokenSet([7]), target).compile().start().mask()
        assert token_allowed(mask, 7) and not token_allowed(mask, 1)
    with pytest.raises(glrmask.GLRMaskError):
        _bound_snapshot(desc, "missing", glrmask.TokenSet([7]), v)


def test_packed_numpy_fill_mask_agrees_with_allocating_mask():
    v = vocab()
    c = _bound_snapshot(glrmask.Module(glrmask.Grammar.from_glrm(MARK), v), "MARK", glrmask.TokenSet([7, 63, 127]), v).compile()
    state = c.start()
    words = np.full(6, 0xffffffff, dtype=np.uint32)
    state.fill_mask(words)
    actual = words
    assert actual.tolist() == [1 << 7, 1 << 31, 0, 1 << 31, 0, 0]
    packed = state.mask()
    assert packed.dtype == np.uint32 and len(packed) == (c.mask_bit_len + 31) // 32 == (state.mask_bit_len + 31) // 32
    assert np.array_equal(packed, actual[:len(packed)])
    assert np.array_equal(np.unpackbits(packed.astype('<u4').view(np.uint8), bitorder='little')[:state.mask_bit_len].astype(bool), unpack_mask(packed, state.mask_bit_len))
    assert np.flatnonzero(unpack_mask(state.mask())).tolist() == [7, 63, 127]


@pytest.mark.parametrize("mode_name", ["AUTO", "FAST_COMPILE", "FAST_MASKS"])
def test_final_keyword_options_and_child_root_end_isolation(mode_name):
    v = vocab()
    mode = getattr(glrmask.MaskStrategy, mode_name)
    child_source = glrmask.Grammar.from_lark('start: "a"')
    child_mod = glrmask.Module(child_source, v)
    child = _module_expr(glrmask.Expr.sequence(child_source, glrmask.TokenSet([127])), v).compile(mask_strategy=mode)
    child = glrmask.Constraint.load(child.save(), v)
    own_state = child.start()
    assert not token_allowed(own_state.mask(), 127)
    assert own_state.commit_token(1)
    assert not accepting(own_state) and token_allowed(own_state.mask(), 127)
    parent_mod = glrmask.Module(glrmask.Grammar.from_glrm(HOST), v)
    parent_mod.bind("child", child_mod)
    root = glrmask.Module(glrmask.Grammar.from_glrm("start s extern grammar BODY extern token END nt s = BODY END"), v)
    root.bind('BODY', parent_mod)
    root.bind('END', glrmask.TokenSet([63]))
    c = root.compile(mask_strategy=mode)
    state = c.start()
    assert token_allowed(state.mask(), 4)
    assert state.commit_token(4)
    assert not accepting(state)
    assert token_allowed(state.mask(), 63) and not token_allowed(state.mask(), 127)
    assert state.commit_token(63)
    assert accepting(state)
    assert not np.any(state.mask())


def _module_expr(value, vocab):
    module = glrmask.Module(glrmask.Grammar.from_glrm("extern grammar VALUE start root nt root = VALUE"), vocab)
    module.bind("VALUE", value)
    return module
