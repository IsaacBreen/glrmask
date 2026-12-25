import glrmask


def test_is_terminated_tracks_commit_admission():
    vocab = glrmask.Vocab({0: b"a"})
    state = glrmask.Grammar.from_lark('start: "a"').compile(vocab).start()
    assert not state.is_terminated()
    assert state.commit_token(0)
    assert state.is_terminated()
    # A rejected commit leaves the state dead, which is also terminated.
    assert not state.commit_token(0)
    assert state.is_terminated()


def test_empty_commit_on_failed_state_returns_false():
    vocab = glrmask.Vocab({0: b"a"})
    grammar = glrmask.Grammar.from_lark('start: "a"')

    # Fresh state: empty commits return true
    fresh = grammar.compile(vocab).start()
    assert not fresh.is_terminated()
    assert not fresh.is_accepting()
    assert fresh.commit_bytes(b"")

    # Finished state: empty commits return true
    finished = grammar.compile(vocab).start()
    assert finished.commit_bytes(b"a")
    assert finished.is_accepting()
    assert finished.is_terminated()
    assert finished.commit_bytes(b"")

    # Failed state: committing a disallowed token
    failed = grammar.compile(vocab).start()
    assert not failed.commit_token(999)
    assert failed.is_terminated()
    assert not failed.is_accepting()
    assert not failed.commit_bytes(b"")
    assert failed.is_terminated()
    assert not failed.is_accepting()
    assert failed.is_terminated()
    assert not failed.is_accepting()



def test_rejected_commits_terminate_live_state():
    vocab = glrmask.Vocab({0: b"a", 1: b"b", 2: b"z"})
    grammar = glrmask.Grammar.from_lark('start: "a" "b"')
    for strategy in (glrmask.MaskStrategy.AUTO, glrmask.MaskStrategy.FAST_COMPILE,
                     glrmask.MaskStrategy.FAST_MASKS):
        constraint = grammar.compile(vocab, mask_strategy=strategy)
        for reject, expected in ((lambda s: s.commit_token(2), False),

                                 (lambda s: s.commit_bytes(b"az"), False)):
            state = constraint.start()
            assert not state.is_terminated()
            assert reject(state) == expected
            assert state.is_terminated()
            assert not state.is_accepting()
            assert not state.mask().any()
            assert state.forced_bytes() == b""
            assert not state.commit_token(1)


def test_commit_outcome_reports_post_state_viability():
    v = glrmask.Vocab({0: b"a", 1: b"b", 2: b"z", 3: b""})
    ordinary = glrmask.Module(glrmask.Grammar.from_lark('start: "a" "b"'))
    empty = glrmask.Module(glrmask.Grammar.from_glrm("extern token T start root nt root=T"))
    empty = empty.bind("T", glrmask.TokenSet([]))
    for mode in (glrmask.MaskStrategy.AUTO, glrmask.MaskStrategy.FAST_COMPILE, glrmask.MaskStrategy.FAST_MASKS):
        for module, is_empty in ((ordinary, False), (empty, True)):
            c = module.compile(v, mask_strategy=mode)
            assert c.start().is_terminated() == is_empty
            for prefix in (b"", b"a", b"ab", b"z"):
                for method, inputs in (("commit_token", (0, 1, 2, 3, 999, 2**32-1)),
                                       ("commit_bytes", (b"", b"a", b"b", b"z", b"ab"))):
                    for data in inputs:
                        state = c.start()
                        state.commit_bytes(prefix)
                        result = getattr(state, method)(data)
                        assert result is (not (state.is_terminated() and not state.is_accepting()))
