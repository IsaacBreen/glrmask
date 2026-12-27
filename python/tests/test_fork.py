"""A forked process can build: it has none of the threads that built before the fork."""

import os
import signal
import time
import warnings

import glrmask
import pytest


FAST_COMPILE = glrmask.MaskStrategy.FAST_COMPILE
FAST_MASKS = glrmask.MaskStrategy.FAST_MASKS


def build(strategy):
    """Whether a constraint works that is built, saved and loaded in this process."""
    vocab = glrmask.Vocab({0: b"a", 1: b"b", 2: b"ab"} | {i: b"%d" % i for i in range(3, 3000)})
    grammar = glrmask.Grammar.from_glrm('start s\nnt s = "a" "b"')
    module = glrmask.Module(grammar)
    module.precompile(vocab, mask_strategy=strategy)
    built = [grammar.compile(vocab, mask_strategy=strategy), module.compile(vocab, mask_strategy=strategy)]
    built += [glrmask.Constraint.load(constraint.save(), vocab) for constraint in built]
    states = [constraint.start() for constraint in built]
    return all(state.mask()[0] == 5 and state.commit_token(2) and state.is_accepting() for state in states)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("child_strategy", [FAST_COMPILE, FAST_MASKS])
@pytest.mark.parametrize("parent_strategies", [[FAST_COMPILE], [FAST_MASKS], [FAST_COMPILE, FAST_MASKS]])
def test_a_forked_process_builds(parent_strategies, child_strategy):
    assert all(build(strategy) for strategy in parent_strategies)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        try:
            os._exit(0 if build(child_strategy) else 1)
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
