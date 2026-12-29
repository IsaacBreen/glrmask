"""GLRMask is a grammar-constrained decoding library for high-throughput LLM serving. It is optimized for fast mask computation with extremely low tail latency, even for complex grammars.

GLRMask supports general context-free grammars, including ambiguous ones. It accepts JSON Schema, Lark and [GLRM](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/docs/glrm-format.md).

## Installation

```bash
python -m pip install glrmask
```

## Usage

GLRMask has four core types:

- `Grammar`: a grammar, written as source text or built from an expression.
- `Constraint`: a compiled grammar, ready to use.
- `ConstraintState`: the state of one generated sequence.
- `Module`: a partially compiled grammar ([see below](#composing-grammars)).

## Quickstart

```python
from glrmask import Grammar, Vocab
import numpy as np

# Replace with your tokenizer's token bytes
token_bytes = {i: bytes([i]) for i in range(256)}
EOS = 256
rng = np.random.default_rng(0)


def model(output):
    return rng.standard_normal(EOS + 1)  # 256 byte tokens + EOS


def sample(logits, mask, accepting):
    allowed = np.zeros(len(logits), dtype=bool)
    bits = np.unpackbits(mask.astype('<u4').view(np.uint8), bitorder='little')
    allowed[:EOS] = bits[:EOS]
    allowed[EOS] = accepting
    if not allowed.any():
        raise RuntimeError('no allowed token and cannot stop')
    return int(np.argmax(np.where(allowed, logits, -np.inf)))


grammar = Grammar.from_json_schema(
    {
        "type": "object",
        "properties": {
            "color": {
                "enum": ["red", "green", "blue"]
            }
        },
        "required": ["color"],
        "additionalProperties": False,
    }
)

# Token ID -> exact bytes from tokenizer
vocab = Vocab(token_bytes)
state = grammar.compile(vocab).start()

output = []
while True:
    logits = model(output)
    mask = state.mask()
    token = sample(logits, mask, state.is_accepting())  # mask the logits; allow EOS only if accepting
    if token == EOS:
        break
    if not state.commit_token(token):
        raise RuntimeError("Rejected token")
    output.append(token)
assert state.is_accepting()
print(bytes(output).decode())
```

## Composing grammars

In a typical serving setup, a grammar constraint is one main grammar with smaller grammars nested inside it, some of which, like tool schemas, change from request to request. GLRMask is built to make this kind of composition cheap. Like modules in a program, grammars can be compiled separately and combined later. Combining them only requires compiling the interactions at the *boundaries*, where one grammar meets another.

A server compiles its main grammar once as a `Module`, with a named extern wherever a nested grammar goes. Each tool's schema is compiled on its own, in parallel or across multiple machines, and cached for later requests. When a request arrives with its tools, the server binds their compiled schemas to the externs and calls `compile`, which resolves the boundaries and returns the constraint.

```python
from glrmask import Grammar, Module, Vocab
# Replace with your tokenizer's token bytes
token_bytes = {i: bytes([i]) for i in range(256)}
# Token ID -> exact bytes from tokenizer
vocab = Vocab(token_bytes)

weather = Grammar.from_json_schema(
    {
        "type": "object",
        "properties": {
            "city": {"type": "string"}
        },
        "required": ["city"],
        "additionalProperties": False,
    }
).compile(vocab)

parent = Grammar.from_glrm('''
    extern grammar ARGS
    start call
    nt call = "<weather>" ARGS "</weather>"
''')
call = Module(parent)
call.bind("ARGS", weather)
constraint = call.compile(vocab)
```

Compilation doesn't have to run on the inference machine. Constraints and modules can be compiled on a dedicated machine and sent over as bytes.

## Learn more

[Full guide](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md) · [API reference](https://glrmask.com/api/python/)
"""
from collections.abc import Mapping as _Mapping
from ._glrmask import (
    Vocab,
    Grammar,
    Constraint,
    ConstraintState,
    Module,
    Expr,
    Extern,
    Externs,
    TokenSet,
    MaskStrategy,
    GLRMaskError,
    __version__,
    _internal,
)

_Mapping.register(Externs)

# Native enum defaults cannot be represented in CPython's __text_signature__.
# A thin forwarding method supplies the real default for inspect and help().
from functools import wraps as _wraps
from inspect import signature as _signature

def _with_mask_strategy_default(native):
    @_wraps(native)
    def method(self, /, vocab, *, mask_strategy=MaskStrategy.AUTO, memory_limit=None, time_limit=None):
        return native(self, vocab, mask_strategy=mask_strategy, memory_limit=memory_limit, time_limit=time_limit)
    sig = _signature(native)
    method.__signature__ = sig.replace(parameters=[
        p.replace(default=MaskStrategy.AUTO) if p.name == "mask_strategy" else p
        for p in sig.parameters.values()
    ])
    return method

Grammar.compile = _with_mask_strategy_default(Grammar.compile)
Module.compile = _with_mask_strategy_default(Module.compile)
Module.precompile = _with_mask_strategy_default(Module.precompile)
del _with_mask_strategy_default, _wraps, _signature

__all__ = [
    "Vocab",
    "Grammar",
    "Constraint",
    "ConstraintState",
    "Module",
    "Expr",
    "Extern",
    "Externs",
    "TokenSet",
    "MaskStrategy",
    "GLRMaskError",
    "__version__",
]
