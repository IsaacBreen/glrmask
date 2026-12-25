

def _bound_snapshot(module, name, value):
    """Preserve fixture snapshots while exercising public single-item mutation."""
    result = module.copy()
    assert result.bind(name, value) is None
    return result

import glrmask
import pytest


from mask_helpers import token_allowed, unpack_mask

def _prepare_glrm(source, vocab, *, subgrammars=None):
    parent = glrmask.Module(glrmask.Grammar.from_glrm(source))
    for name, child in (subgrammars or {}).items():
        parent.bind(name, child)
    parent.precompile(vocab)
    return parent


def _glrm(source, vocab, *, subgrammars=None, end_tokens=None, mask_strategy=None):
    kwargs = {}
    m = _prepare_glrm(source, vocab, subgrammars=subgrammars)
    if end_tokens is not None:
        root = glrmask.Module(glrmask.Grammar.from_glrm("start s extern grammar BODY extern token END nt s = BODY END"))
        root.bind('BODY', m)
        root.bind('END', glrmask.TokenSet(end_tokens))
        m = root
    if mask_strategy is not None:
        kwargs["mask_strategy"] = mask_strategy
    return m.compile(vocab, **kwargs)


def test_from_glrm_grammar_binds_typed_external_subgrammar() -> None:
    vocab = glrmask.Vocab(
        {0: b"X", 1: b"ab!", 2: b"Xab!", 3: b"a", 4: b"b", 5: b"!"}
    )
    child = _prepare_glrm(
        '''
        glrm 1;
        start child;
        nt child = "a" "b";
        ''',
        vocab,
    )
    composed = _glrm(
        '''
        glrm 1;
        start document;
        extern grammar payload;
        nt document = "X" payload "!";
        ''',
        vocab,
        subgrammars={"payload": child},
    )
    inline = _glrm(
        '''
        glrm 1;
        start document;
        grammar payload {
            start child;
            nt child = "a" "b";
        };
        nt document = "X" payload "!";
        ''',
        vocab,
    )

    actual = composed.start()
    expected = inline.start()
    assert actual.mask().tolist() == expected.mask().tolist()
    assert actual.commit_token(2)
    assert expected.commit_token(2)
    assert actual.is_accepting()
    assert expected.is_accepting()


def test_external_subgrammar_matches_monolithic_across_token_boundary() -> None:
    vocab = glrmask.Vocab(
        {0: b"X", 1: b"ab!", 2: b"a", 3: b"b", 4: b"!"}
    )
    child = _prepare_glrm(
        '''
        glrm 1;
        start child;
        nt child = "a" "b";
        ''',
        vocab,
    )
    composed = _glrm(
        '''
        glrm 1;
        start document;
        extern grammar payload;
        nt document = "X" payload "!";
        ''',
        vocab,
        subgrammars={"payload": child},
    )
    monolithic = _glrm(
        '''
        glrm 1;
        start document;
        grammar inner {
            start child;
            nt child = "a" "b";
        };
        nt document = "X" inner "!";
        ''',
        vocab,
    )

    expected = monolithic.start()
    actual = composed.start()
    assert actual.mask().tolist() == expected.mask().tolist()
    assert actual.commit_token(0)
    assert expected.commit_token(0)
    assert actual.mask().tolist() == expected.mask().tolist()
    assert token_allowed(actual.mask(), 1)
    assert actual.commit_token(1)
    assert expected.commit_token(1)
    assert actual.is_accepting()
    assert expected.is_accepting()


def test_external_subgrammar_matches_monolithic_for_nullable_child() -> None:
    vocab = glrmask.Vocab(
        {0: b"X!", 1: b"Xa!", 2: b"X", 3: b"a", 4: b"!"}
    )
    child = _prepare_glrm(
        '''
        glrm 1;
        start child;
        nt item = "a";
        nt child = item?;
        ''',
        vocab,
    )
    composed = _glrm(
        '''
        glrm 1;
        start document;
        extern grammar payload;
        nt document = "X" payload "!";
        ''',
        vocab,
        subgrammars={"payload": child},
    )
    monolithic = _glrm(
        '''
        glrm 1;
        start document;
        nt item = "a";
        nt document = "X" item? "!";
        ''',
        vocab,
    )

    for sequence in ([0], [1], [2, 4], [2, 3, 4]):
        expected = monolithic.start()
        actual = composed.start()
        for token in sequence:
            assert actual.mask().tolist() == expected.mask().tolist()
            assert actual.commit_token(token)
            assert expected.commit_token(token)
        assert actual.is_accepting()
        assert expected.is_accepting()


def test_nested_nullable_external_subgrammar_survives_save_load() -> None:
    vocab = glrmask.Vocab(
        {0: b"X!", 1: b"Xa!", 2: b"X", 3: b"a", 4: b"!"}
    )
    leaf = _prepare_glrm(
        '''
        glrm 1;
        start leaf;
        nt leaf = "a";
        ''',
        vocab,
    )
    middle = _prepare_glrm(
        '''
        glrm 1;
        start middle;
        extern grammar leaf;
        nt middle = leaf?;
        ''',
        vocab,
        subgrammars={"leaf": leaf},
    )
    middle = glrmask.Module.load(middle.save(), vocab)
    composed = _glrm(
        '''
        glrm 1;
        start document;
        extern grammar middle;
        nt document = "X" middle "!";
        ''',
        vocab,
        subgrammars={"middle": middle},
    )
    monolithic = _glrm(
        '''
        glrm 1;
        start document;
        nt item = "a";
        nt document = "X" item? "!";
        ''',
        vocab,
    )

    for sequence in ([0], [1], [2, 4], [2, 3, 4]):
        expected = monolithic.start()
        actual = composed.start()
        for token in sequence:
            assert actual.mask().tolist() == expected.mask().tolist()
            assert actual.commit_token(token)
            assert expected.commit_token(token)
        assert actual.is_accepting()
        assert expected.is_accepting()


def test_external_subgrammar_handles_ignore_inside_fused_boundary_token() -> None:
    vocab = glrmask.Vocab(
        {
            0: b"X a!",
            1: b"Xa!",
            2: b"X",
            3: b" ",
            4: b"a",
            5: b"!",
            6: b" a",
            7: b"a!",
        }
    )
    child = _prepare_glrm(
        '''
        glrm 1;
        start child;
        nt child = "a";
        ''',
        vocab,
    )
    composed = _glrm(
        '''
        glrm 1;
        start document;
        ignore WS;
        t WS = " "+;
        extern grammar payload;
        nt document = "X" payload "!";
        ''',
        vocab,
        subgrammars={"payload": child},
    )
    monolithic = _glrm(
        '''
        glrm 1;
        start document;
        ignore WS;
        t WS = " "+;
        nt document = "X" "a" "!";
        ''',
        vocab,
    )

    for sequence in ([0], [1], [2, 3, 4, 5], [2, 6, 5], [2, 3, 7]):
        expected = monolithic.start()
        actual = composed.start()
        for token in sequence:
            assert actual.mask().tolist() == expected.mask().tolist()
            assert actual.commit_token(token)
            assert expected.commit_token(token)
        assert actual.is_accepting()
        assert expected.is_accepting()


def test_same_compiled_child_can_fill_two_external_subgrammars() -> None:
    vocab = glrmask.Vocab(
        {
            0: b"<a>,<b>",
            1: b"<b>,<a>",
            2: b"<",
            3: b"a",
            4: b"b",
            5: b">,<",
            6: b">",
        }
    )
    child = _prepare_glrm(
        '''
        glrm 1;
        start child;
        nt child = "a" | "b";
        ''',
        vocab,
    )
    composed = _glrm(
        '''
        glrm 1;
        start document;
        extern grammar left;
        extern grammar right;
        nt document = "<" left ">,<" right ">";
        ''',
        vocab,
        subgrammars={"left": child, "right": child},
    )
    monolithic = _glrm(
        '''
        glrm 1;
        start document;
        nt child = "a" | "b";
        nt document = "<" child ">,<" child ">";
        ''',
        vocab,
    )

    for sequence in ([0], [1], [2, 3, 5, 4, 6], [2, 4, 5, 3, 6]):
        expected = monolithic.start()
        actual = composed.start()
        for token in sequence:
            assert actual.mask().tolist() == expected.mask().tolist()
            assert actual.commit_token(token)
            assert expected.commit_token(token)
        assert actual.is_accepting()
        assert expected.is_accepting()


def test_external_subgrammar_acceptance_supports_caller_end_policy() -> None:
    end_token = 1000
    vocab = glrmask.Vocab(
        {0: b"Xa!", 1: b"X", 2: b"a", 3: b"!"}
    )
    child = _prepare_glrm(
        """
        glrm 1;
        start child;
        nt child = "a";
        """,
        vocab,
    )
    composed = _glrm(
        """
        glrm 1;
        start document;
        extern grammar payload;
        nt document = "X" payload "!";
        """,
        vocab,
        subgrammars={"payload": child},
    )

    for sequence in ([0], [1, 2, 3]):
        state = composed.start()
        for token in sequence:
            assert state.commit_token(token)
        assert state.is_accepting()
        mask = unpack_mask(state.mask(), end_token + 1)
        assert not mask[end_token]
        mask[end_token] = True
        assert mask[end_token]
        assert state.forced_bytes() == b""

    loaded = glrmask.Constraint.load(composed.save(), vocab)
    loaded_state = loaded.start()
    assert loaded_state.commit_token(0)
    assert loaded_state.is_accepting()

def test_manual_subgrammar_composition_api_is_not_exposed() -> None:
    assert not hasattr(glrmask.Constraint, "compose_subgrammars")


def test_compiled_parent_can_be_cached_and_rebound() -> None:
    vocab = glrmask.Vocab({
        0: b"<",
        1: b">",
        2: b"a",
        3: b"b",
        4: b"x",
    })
    parent = glrmask.Module(glrmask.Grammar.from_glrm(
        """
        glrm 1;
        extern grammar payload;
        start document;
        nt document = "x" | "<" payload ">";
        """
    ))
    parent.precompile(vocab)
    child_a = _prepare_glrm(
        'glrm 1; start value; nt value = "a";',
        vocab,
    )
    child_b = _prepare_glrm(
        'glrm 1; start value; nt value = "b";',
        vocab,
    )

    with_a = _bound_snapshot(parent, "payload", child_a).compile(vocab)
    with_b = _bound_snapshot(parent, "payload", child_b).compile(vocab)

    state = with_a.start()
    assert state.commit_token(0)
    assert state.commit_token(2)
    assert state.commit_token(1)
    assert state.is_accepting()

    state = with_b.start()
    assert state.commit_token(0)
    assert state.commit_token(3)
    assert state.commit_token(1)
    assert state.is_accepting()

    loaded_parent = glrmask.Module.load(parent.save(), vocab)
    loaded_with_a = _bound_snapshot(loaded_parent, "payload", child_a).compile(vocab)
    state = loaded_with_a.start()
    assert state.commit_token(0)
    assert state.commit_token(2)
    assert state.commit_token(1)
    assert state.is_accepting()


def test_documented_tool_composition():
    from pathlib import Path

    doc = Path(__file__).resolve().parents[2] / "docs/content/python-composition.md"
    code = doc.read_text(encoding="utf-8").split("```python\n", 1)[1].split("\n```", 1)[0]
    scope = {}
    exec(code, scope)
    state = scope["constraint"].start()
    assert state.commit_bytes(b'<weather>{"city": "Perth"}</weather>')
    assert state.is_accepting()


def test_documented_quickstart():
    from pathlib import Path
    import json

    doc = Path(__file__).resolve().parents[2] / "docs/content/python-quickstart.md"
    code = doc.read_text(encoding="utf-8").split("```python\n", 1)[1].split("\n```", 1)[0]
    scope = {}
    exec(code, scope)
    assert scope["state"].is_accepting()
    assert json.loads(bytes(scope["output"]))["color"] in {"red", "green", "blue"}


@pytest.mark.parametrize("strategy", ["AUTO", "FAST_MASKS", "FAST_COMPILE"])
def test_documented_lark_externs(strategy):
    from pathlib import Path

    doc = Path(__file__).resolve().parents[2] / "docs/lark-dialect.md"
    section = doc.read_text(encoding="utf-8").split("### Externs\n", 1)[1]
    code = section.split("```python\n", 1)[1].split("\n```", 1)[0]
    begin_call_id = 9
    scope = {"glrmask": glrmask, "begin_call_id": begin_call_id}
    exec(code, scope)
    vocab = glrmask.Vocab({0: b"<", 1: b">", 2: b"null", 3: b"x", begin_call_id: b"<|begin_call|>"})
    constraint = scope["call"].compile(vocab, mask_strategy=getattr(glrmask.MaskStrategy, strategy))
    state = constraint.start()
    for token in [begin_call_id, 0, 2, 1]:
        allowed = unpack_mask(state.mask(), state.mask_bit_len).nonzero()[0]
        assert list(allowed) == [token]
        assert state.commit_token(token)
    assert state.is_accepting()
