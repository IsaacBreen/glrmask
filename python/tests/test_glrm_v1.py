

def _bound_snapshot(source, name, value, vocab):
    """Preserve fixture snapshots while exercising public single-item mutation."""
    m = glrmask.Module(source, vocab) if isinstance(source, glrmask.Grammar) else source.copy()
    assert m.bind(name, value) is None
    return m

import pytest
import glrmask

from mask_helpers import token_allowed, unpack_mask

MODES = [
    {},
    {"mask_strategy": glrmask.MaskStrategy.FAST_MASKS},
    {"mask_strategy": glrmask.MaskStrategy.FAST_COMPILE},
]
from glrmask._glrmask import DynamicConstraint as LegacyDynamicConstraint


def _vocab():
    return glrmask.Vocab({
        0: b"a",
        1: b"b",
        77: b"<END77>",
        78: b"<END78>",
    })


def _grammar():
    return '''
    glrm 1;
    start start;
    extern token END;
    nt start = "a" END;
    '''


def _final_constraint():
    vocab = _vocab()
    return (
        _bound_snapshot(glrmask.Grammar.from_glrm(_grammar()), "END", glrmask.TokenSet([77, 78]), vocab)
        .compile()
    )


def _legacy_dynamic_constraint():
    return LegacyDynamicConstraint.from_glrm_grammar(
        _grammar(), _vocab(), bindings={"END": [77, 78]}
    )


@pytest.mark.parametrize("factory", [_final_constraint, _legacy_dynamic_constraint])
def test_named_external_terminal_binding(factory):
    constraint = factory()
    state = constraint.start()
    assert state.commit_token(0)
    mask = unpack_mask(state.mask(), 79)
    assert mask[77] and mask[78]
    assert state.commit_token(77)
    assert state.is_accepting()


@pytest.mark.parametrize("bad_bindings", [{}, {"OTHER": 77}, {"END": [-1]}])
def test_named_external_terminal_binding_errors(bad_bindings):
    vocab = _vocab()
    grammar = glrmask.Grammar.from_glrm(_grammar())
    expected = ValueError if bad_bindings == {"END": [-1]} else glrmask.GLRMaskError
    with pytest.raises(expected):
        for name, value in bad_bindings.items():
            ids = value if isinstance(value, list) else [value]
            grammar = _bound_snapshot(grammar, name, glrmask.TokenSet(ids), vocab)
        grammar.compile(vocab)


def test_empty_event_binding_recognizes_no_output():
    vocab = _vocab()
    for mode in MODES:
        grammar = _bound_snapshot(glrmask.Grammar.from_glrm(_grammar()), "END", glrmask.TokenSet([]), vocab)
        constraint = grammar.compile(**mode)
        state = constraint.start()
        assert not state.is_accepting()
        # The preceding literal can be a locally viable parser prefix. Empty
        # event sets promise no successful event/complete match, not a new global
        # dead-production elimination policy. Check the actual event boundary.
        prefix_mask = unpack_mask(state.mask(), 79)
        assert not prefix_mask[1:].any()
        if prefix_mask[0]:
            assert state.commit_token(0)
        assert not state.is_accepting()
        assert not unpack_mask(state.mask(), 79).any()
        assert not state.forced_bytes()


def test_glrm_markers_are_rejected_by_the_public_parser():
    with pytest.raises((glrmask.GLRMaskError, RuntimeError)) as excinfo:
        glrmask.Grammar.from_glrm('start start;\nnt start = @mark(1) "a";')
    assert "`@mark` isn't supported" in str(excinfo.value)

@pytest.mark.parametrize("word", ["as", "fn", "let", "mod", "pub", "macro", "include"])
def test_additional_reserved_words(word):
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Grammar.from_glrm(f'start s; nt {word} = "a"; nt s = {word};')
    assert exc.value.kind == "syntax"
    glrmask.Grammar.from_glrm(f'start s; nt `{word}` = "a"; nt s = `{word}`;')

@pytest.mark.parametrize("source", ['; start s; nt s = "a";', 'start s;; nt s = "a";;;', ';; glrm 1;;; start s; nt s = "a";;;'])
def test_extra_semicolons(source):
    glrmask.Grammar.from_glrm(source)
