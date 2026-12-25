"""The public mutable/snapshot and canonical-forcing contracts (no fixture adapter)."""

import copy
from concurrent.futures import ThreadPoolExecutor

import glrmask
from mask_helpers import token_allowed, unpack_mask

import numpy as np
import pytest


MODES = [
    {},
    {"mask_strategy": glrmask.MaskStrategy.FAST_MASKS},
    {"mask_strategy": glrmask.MaskStrategy.FAST_COMPILE},
]


def vocab():
    return glrmask.Vocab({0: b"a", 1: b"b", 2: b"ab", 17: b"", 29: b""})


def test_bind_returns_a_new_module_and_leaves_the_old_one():
    v = vocab()
    grammar = glrmask.Module(glrmask.Grammar.from_glrm('extern token M start r nt r=M'))
    untouched = grammar
    grammar = grammar.bind("M", glrmask.TokenSet([17]))
    assert list(grammar.externs.unbound) == []
    assert list(untouched.externs.unbound) == ["M"]
    for name, value in [("M", glrmask.TokenSet([29])), ("absent", glrmask.TokenSet([17]))]:
        with pytest.raises(glrmask.GLRMaskError):
            grammar.bind(name, value)
        assert list(grammar.externs.unbound) == []
    assert not hasattr(untouched, "copy")
    for method in [copy.copy, copy.deepcopy]:
        assert method(untouched) is untouched
        fork = method(untouched).bind("M", glrmask.TokenSet([29]))
        assert list(untouched.externs.unbound) == ["M"]
        assert np.flatnonzero(unpack_mask(fork.compile(v).start().mask())).tolist() == [29]


def test_child_and_sibling_snapshots_survive_later_edits():
    v = vocab()
    child_17 = glrmask.Module(glrmask.Grammar.from_glrm('extern token M start r nt r=M'))
    child_17 = child_17.bind("M", glrmask.TokenSet([17]))
    child_29 = glrmask.Module(glrmask.Grammar.from_glrm('extern token M start r nt r=M'))
    child_29 = child_29.bind("M", glrmask.TokenSet([29]))

    parent = glrmask.Module(glrmask.Grammar.from_glrm('extern grammar L extern grammar R start r nt r=L R'))
    parent = parent.precompile(v)
    parent = parent.bind("L", child_17)
    parent = parent.bind("R", child_29)

    constraint = parent.compile(v)
    state = constraint.start()
    assert state.forced_bytes() == b""
    for token in [17, 29]:
        assert state.forced_bytes() == b""
        assert token_allowed(state.mask(), token)
        assert state.commit_token(token)
    assert state.is_accepting()
    assert not hasattr(state, "forced")
    assert not hasattr(state, "forced_token_ids")
    assert not hasattr(state, "commit_forced_tokens")
    assert not hasattr(state, "mask_if_at_most"), "bounded query must stay private"


@pytest.mark.parametrize("mode", MODES)
def test_exact_values_widen_to_grammar_without_becoming_printed_bytes(mode):
    v = vocab()
    for value in [glrmask.TokenSet([17]), glrmask.TokenSet([17, 29])]:
        m1 = glrmask.Module(glrmask.Grammar.from_glrm('extern grammar X start r nt r=X'))
        m2 = glrmask.Module(glrmask.Grammar.from_glrm('extern grammar X start r nt r=X'))
        m2 = m2.precompile(v, **mode)
        m1 = m1.bind("X", value)
        m2 = m2.bind("X", value)
        a = m1.compile(v, **mode)
        b = m2.compile(v, **mode)
        assert np.array_equal(a.start().mask(), b.start().mask())
        for constraint in [a, b, glrmask.Constraint.load(b.save(), v)]:
            assert token_allowed(constraint.start().mask(), 17)
            state = constraint.start()
            assert not state.commit_bytes(b"a")
            state = constraint.start()
            assert state.commit_token(17)
            assert state.is_accepting()


@pytest.mark.parametrize("mode", MODES)
def test_canonical_forcing_is_read_only_and_stops_at_acceptance(mode):
    v = vocab()
    state = glrmask.Grammar.from_lark('start: "ab"').compile(v, **mode).start()
    assert state.forced_bytes() == b"ab"
    assert state.commit_token(0)
    assert state.forced_bytes() == b"b"
    before = state.mask().copy()
    assert state.forced_bytes() == b"b"
    assert np.array_equal(before, state.mask())
    assert state.commit_token(1)
    assert state.is_accepting() and state.forced_bytes() == b""


def test_parallel_binds_keep_the_shared_template_open():
    v = vocab()
    template = glrmask.Module(glrmask.Grammar.from_glrm('extern token M start r nt r=M'))
    template = template.precompile(v)

    def specialize(index):
        token = 17 if index % 2 == 0 else 29
        request = template.bind("M", glrmask.TokenSet([token]))
        compiled = request.compile(v)
        state = compiled.start()
        assert state.forced_bytes() == b""
        return np.flatnonzero(unpack_mask(state.mask())).tolist(), token

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(specialize, range(32)))
    assert all(ids == [token] for ids, token in results)
    assert list(template.externs.unbound) == ["M"]


def test_incremental_many_bindings_and_requirements_preserve_all_snapshots():
    size = 512
    text = "\n".join(f"extern token E{i}" for i in range(size)) + "\nstart r nt r=E0"
    g = glrmask.Module(glrmask.Grammar.from_glrm(text))
    original = g
    assert len(g.externs.unbound) == size
    for i in range(size):
        g = g.bind(f"E{i}", glrmask.TokenSet([17]))
    assert len(g.externs.unbound) == 0
    assert len(original.externs.unbound) == size
