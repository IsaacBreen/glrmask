import pytest
import glrmask

def test_error_base_and_syntax():
    assert glrmask.GLRMaskError.__base__ is Exception
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Grammar.from_glrm("start s nt s = )")
    assert exc.value.kind == "syntax"

def test_invalid_input():
    g = glrmask.Grammar.from_glrm("start s extern token E nt s = E")
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module(g).bind("missing", glrmask.TokenSet([0]))
    assert exc.value.kind == "invalid_input"
    with pytest.raises(glrmask.GLRMaskError, match='extern "E" is unbound') as exc:
        g.compile(glrmask.Vocab({0: b"a"}))
    assert exc.value.kind == "unbound_extern"
    g = glrmask.Module(g)
    g.bind("E", glrmask.TokenSet([0]))
    with pytest.raises(glrmask.GLRMaskError) as exc:
        g.bind("E", glrmask.TokenSet([0]))
    assert exc.value.kind == "invalid_input"

def test_wrong_type_and_missing_key():
    g = glrmask.Grammar.from_glrm("start s extern token E nt s = E")
    with pytest.raises(TypeError):
        glrmask.Module(g).bind("E", object())
    with pytest.raises(KeyError):
        g.externs["missing"]

def test_serialization():
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Module.load(b"bad")
    assert exc.value.kind == "serialization"

def test_resource_limit():
    expr = glrmask.Expr.literal("a")
    for _ in range(70):
        expr = glrmask.Expr.sequence(expr)
    with pytest.raises(glrmask.GLRMaskError) as exc:
        glrmask.Grammar.from_expr(expr)
    assert exc.value.kind == "resource_limit"

def test_module_in_use_by_another_thread():
    import copy
    import json
    import threading
    properties = {f"name{i}": {"type": "string", "pattern": f"^[a-z]{{{i % 9 + 1}}}[0-9]*$"} for i in range(400)}
    module = glrmask.Module(glrmask.Grammar.from_json_schema(json.dumps({"type": "object", "properties": properties})))
    vocab = glrmask.Vocab({i: bytes([i]) for i in range(256)})
    host = glrmask.Module(glrmask.Grammar.from_glrm("start s extern grammar child nt s = child"))
    uses = [
        lambda: module.externs,
        lambda: module.save(),
        lambda: module.copy(),
        lambda: copy.copy(module),
        lambda: copy.deepcopy(module),
        lambda: module.compile(vocab),
        lambda: module.precompile(vocab),
        lambda: module.bind("child", glrmask.Expr.literal("a")),
        lambda: host.bind("child", module),
        lambda: glrmask.Expr.sequence(module),
    ]
    thread = threading.Thread(target=module.precompile, args=(vocab,))
    thread.start()
    refused = None
    while refused is None and thread.is_alive():
        try:
            uses[0]()
        except glrmask.GLRMaskError as error:
            refused = error
    assert refused is not None
    for use in uses:
        with pytest.raises(glrmask.GLRMaskError, match="another thread") as exc:
            use()
        assert exc.value.kind == "invalid_input"
    assert thread.is_alive()
    thread.join()
    for use in uses[:7]:
        use()

def test_vocab_mismatch_and_buffer_too_small():
    import numpy as np
    v1 = glrmask.Vocab({0: b"a"})
    v2 = glrmask.Vocab({0: b"z"})
    m = glrmask.Module(glrmask.Grammar.from_lark('start: "a"'))
    m.precompile(v1)
    with pytest.raises(glrmask.GLRMaskError) as exc:
        m.compile(v2)
    assert exc.value.kind == "vocab_mismatch"
    s = m.compile(v1).start()
    with pytest.raises(glrmask.GLRMaskError) as exc:
        s.fill_mask(np.empty(0, dtype=np.uint32))
    assert exc.value.kind == "buffer_too_small"
