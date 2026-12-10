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


def test_open_precompiled_parent_late_children_and_copy_independence():
    v = vocab()
    parent = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern grammar LEFT; extern grammar RIGHT; nt s=LEFT RIGHT;"
    ), v)
    assert parent.precompile() is None
    persisted = parent.save()
    first = glrmask.Module.load(persisted, v)
    second = copy.copy(first)
    assert first.bind("LEFT", source("a")) is None
    assert first.bind("RIGHT", source("b")) is None
    second.bind("LEFT", source("b"))
    second.bind("RIGHT", source("a"))
    assert list(parent.externs.unbound) == ["LEFT", "RIGHT"]
    assert parent.save() == persisted
    assert first.compile().start().mask().tolist() != second.compile().start().mask().tolist()
    state = first.compile().start()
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
    m = glrmask.Module(g, v)
    m.precompile(**options)
    assert g.compile(v).start().mask().tolist() == m.compile(**options).start().mask().tolist()
    assert g.compile(v).start().mask().tolist() == m.compile().start().mask().tolist()


def test_one_event_widens_to_grammar_slot_but_not_the_reverse():
    v = vocab()
    grammar_slot = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern grammar EVENT; nt s=EVENT;"
    ), v)
    grammar_slot.bind("EVENT", glrmask.TokenSet([5]))
    state = glrmask.Module.load(grammar_slot.save(), v).compile().start()
    assert token_allowed(state.mask(), 5)
    assert state.commit_token(5)
    assert state.is_accepting()
    token_slot = glrmask.Module(glrmask.Grammar.from_glrm(
        "glrm 1; start s; extern token EVENT; nt s=EVENT;"
    ), v)
    with pytest.raises(glrmask.GLRMaskError):
        token_slot.bind("EVENT", source("a"))
    assert list(token_slot.externs.unbound) == ["EVENT"]


def test_invalid_target_and_artifact_are_not_accepted_silently():
    v = vocab()
    m = glrmask.Module(source("a"), v)
    m.precompile()
    data = m.save()
    different = glrmask.Vocab({0: b"b", 1: b"a"})
    assert glrmask.Module.load(data, v) is not None
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module.load(data, different)
    assert exc.value.kind == "vocab_mismatch"
    with pytest.raises(glrmask.GLRMaskError):
        glrmask.Module.load(b"not a module", v)
    assert m.save() == data
