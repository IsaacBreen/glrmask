"""A forked process can build: it has none of the threads that built before the fork."""

import os
import signal
import time
import warnings

import glrmask
import pytest


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_process_builds():
    vocab = glrmask.Vocab({0: b"a", 1: b"b", 2: b"ab"})
    grammar = glrmask.Grammar.from_glrm('start s\nnt s = "a" "b"')
    grammar.compile(vocab, mask_strategy=glrmask.MaskStrategy.FAST_MASKS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        try:
            state = grammar.compile(vocab, mask_strategy=glrmask.MaskStrategy.FAST_MASKS).start()
            os._exit(0 if state.commit_token(2) and state.is_accepting() else 1)
        finally:
            os._exit(2)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ended, status = os.waitpid(child, os.WNOHANG)
        if ended:
            assert os.waitstatus_to_exitcode(status) == 0
            return
        time.sleep(0.02)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    pytest.fail("the build in the forked process never finished")
