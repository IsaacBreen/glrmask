"""Installed-extension tests of the end-to-end configured module contract."""
import copy
import pytest
import glrmask


from mask_helpers import token_allowed, unpack_mask

def vocab():
    return glrmask.Vocab(
        {0: b"a", 1: b"b", 2: b"ab", 3: b",", 4: b"a,b", 5: b""}
    )


def source(text):
    return glrmask.Grammar.from_lark(f'start: "{text}"')


def test_open_precompiled_parent_takes_late_children_more_than_once():
    v = vocab()
    parent = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern grammar LEFT; extern grammar RIGHT; nt s=LEFT RIGHT;"
    ))
    parent = parent.precompile(v)
    persisted = parent.save()
    loaded = glrmask.Module.load(persisted, v)
    first = loaded.bind("LEFT", source("a"))
    first = first.bind("RIGHT", source("b"))
    second = loaded.bind("LEFT", source("b"))
    second = second.bind("RIGHT", source("a"))
    assert list(parent.externs.unbound) == ["LEFT", "RIGHT"]
    assert parent.save() == persisted
    assert first.compile(v).start().mask().tolist() != second.compile(v).start().mask().tolist()
    state = first.compile(v).start()
    assert token_allowed(state.mask(), 2)
    assert state.commit_token(2)
    assert state.is_accepting()
    assert not state.mask().any()


@pytest.mark.parametrize("options", [
    {},
    {"mask_strategy": glrmask.MaskStrategy.FAST_COMPILE},
    {"mask_strategy": glrmask.MaskStrategy.FAST_MASKS},
])
def test_python_compile_options_do_not_discard_work(options):
    v = vocab()
    g = source("a")
    m = glrmask.Module(g)
    m = m.precompile(v, **options)
    assert g.compile(v).start().mask().tolist() == m.compile(v, **options).start().mask().tolist()
    assert g.compile(v).start().mask().tolist() == m.compile(v).start().mask().tolist()


def test_one_event_widens_to_grammar_slot_but_not_the_reverse():
    v = vocab()
    grammar_slot = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern grammar EVENT; nt s=EVENT;"
    ))
    grammar_slot = grammar_slot.bind("EVENT", glrmask.TokenSet([5]))
    state = glrmask.Module.load(grammar_slot.save(), v).compile(v).start()
    assert token_allowed(state.mask(), 5)
    assert state.commit_token(5)
    assert state.is_accepting()
    token_slot = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern token EVENT; nt s=EVENT;"
    ))
    with pytest.raises(glrmask.GLRMaskError):
        token_slot = token_slot.bind("EVENT", source("a"))
    assert list(token_slot.externs.unbound) == ["EVENT"]


def test_invalid_target_and_artifact_are_not_accepted_silently():
    v = vocab()
    m = glrmask.Module(source("a"))
    m = m.precompile(v)
    data = m.save()
    different = glrmask.Vocab({0: b"b", 1: b"a"})
    assert glrmask.Module.load(data, v) is not None
    with pytest.raises(glrmask.GLRMaskError):
        m.compile(different)
    with pytest.raises(glrmask.GLRMaskError):
        glrmask.Module.load(b"not a module")
    assert m.save() == data
