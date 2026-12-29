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
from __future__ import annotations
from collections.abc import Mapping
from typing import Any, ClassVar, Iterable, Literal, NoReturn, final
import numpy as np
from numpy.typing import NDArray

__version__: str
__all__: list[str] = [
    "Vocab",
    "Grammar",
    "Expr",
    "TokenSet",
    "Module",
    "Constraint",
    "ConstraintState",
    "MaskStrategy",
    "Externs",
    "Extern",
    "GLRMaskError",
    "__version__",
]

@final
class Vocab:
    """Each token ID and its bytes.

    Hugging Face tokenizers don't expose token bytes ([#2719](https://github.com/huggingface/tokenizers/issues/2719)). Converting their tokens to bytes is outside GLRMask's scope."""
    def __init__(self, id_to_bytes: Mapping[int, bytes], /) -> None:
        ...
    def __repr__(self) -> str:
        ...

@final
class Grammar:
    """A grammar, written as source text or built from an expression."""
    def __new__(cls, _private: NoReturn, /) -> Grammar: ...
    @staticmethod
    def from_glrm(source: str, /) -> Grammar:
        """Parses [GLRM](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/docs/glrm-format.md) source."""
        ...
    @staticmethod
    def from_lark(source: str, /) -> Grammar:
        """Parses [Lark](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats) source."""
        ...
    @staticmethod
    def from_json_schema(schema: str | bool | dict[str, Any], /) -> Grammar:
        """Parses a [JSON Schema](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats), given as JSON text, a bool or a dict."""
        ...
    @staticmethod
    def from_expr(expr: Expr, /) -> Grammar:
        """Builds a grammar from an `Expr`."""
        ...
    @property
    def externs(self) -> Externs:
        """All extern declarations."""
        ...
    def compile(
        self,
        vocab: Vocab,
        *,
        mask_strategy: MaskStrategy = MaskStrategy.AUTO,
        memory_limit: int | None = None,
        time_limit: float | None = None,
    ) -> Constraint:
        """Compiles the grammar into a constraint."""
        ...
    def __copy__(self) -> Grammar:
        ...
    def __deepcopy__(self, memo: dict[int, Any]) -> Grammar:
        ...

@final
class Expr:
    """A grammar expression."""
    def __new__(cls, _private: NoReturn, /) -> Expr: ...
    @staticmethod
    def literal(value: str | bytes, /) -> Expr:
        """Matches `value` exactly."""
        ...
    @staticmethod
    def sequence(*parts: Grammar | Module | Constraint | Expr | TokenSet) -> Expr:
        """Matches `parts` in order."""
        ...
    @staticmethod
    def choice(*parts: Grammar | Module | Constraint | Expr | TokenSet) -> Expr:
        """Matches any one of `parts`."""
        ...

@final
class TokenSet:
    """A set of token IDs."""
    def __init__(self, ids: Iterable[int | range], /) -> None:
        """Accepts individual IDs and ranges. Raises `GLRMaskError` (`invalid_input`) for an ID of 2^24 or more."""
        ...
    def __repr__(self) -> str:
        ...
    def __eq__(self, other: object, /) -> bool:
        ...

    def __hash__(self) -> int: ...

@final
class Module:
    """A partially compiled grammar."""
    def __init__(self, source: Grammar | Expr, /) -> None:
        """Creates a module from a grammar, with all its externs unbound, or from an `Expr`."""
        ...
    @property
    def externs(self) -> Externs:
        """All extern declarations, including bound externs."""
        ...
    def bind(self, name: str, value: Grammar | Module | Constraint | Expr | TokenSet, /) -> None:
        """Binds an extern by name."""
        ...
    def precompile(
        self,
        vocab: Vocab,
        *,
        mask_strategy: MaskStrategy = MaskStrategy.AUTO,
        memory_limit: int | None = None,
        time_limit: float | None = None,
    ) -> None:
        """Compiles as much of the module as possible and ties it to `vocab`. Later `precompile` and `compile` calls must use the same `vocab`."""
        ...
    def compile(
        self,
        vocab: Vocab,
        *,
        mask_strategy: MaskStrategy = MaskStrategy.AUTO,
        memory_limit: int | None = None,
        time_limit: float | None = None,
    ) -> Constraint:
        """Finishes compiling the module and returns the constraint. A module that isn't tied to a vocabulary stays untied."""
        ...
    def save(self) -> bytes:
        """Serializes the module, including any precompiled work."""
        ...
    @staticmethod
    def load(data: bytes, /, vocab: Vocab | None = None) -> Module:
        """Loads a saved module. A module with compiled work needs the `vocab` it was compiled with. May fail if saved by a different GLRMask version."""
        ...
    def copy(self) -> Module:
        """Creates a snapshot with independent bindings."""
        ...
    def __copy__(self) -> Module:
        ...
    def __deepcopy__(self, memo: dict[int, Any]) -> Module:
        ...

@final
class Constraint:
    """A compiled grammar, ready to compute masks."""
    def __new__(cls, _private: NoReturn, /) -> Constraint: ...
    def __repr__(self) -> str:
        ...
    def start(self) -> ConstraintState:
        """Starts a new sequence."""
        ...
    @property
    def mask_bit_len(self) -> int:
        """The mask's length in bits (max token ID plus one)."""
        ...
    @property
    def memory_size(self) -> int:
        """About how many bytes the constraint takes in memory, without the vocabulary."""
        ...
    def save(self) -> bytes:
        """Serializes the constraint."""
        ...
    @staticmethod
    def load(data: bytes, vocab: Vocab, /) -> Constraint:
        """Loads a saved constraint. May fail if saved by a different GLRMask version. Fails if `vocab` differs from the one it was compiled with."""
        ...

@final
class ConstraintState:
    """The state of one generated sequence."""
    def __new__(cls, _private: NoReturn, /) -> ConstraintState: ...
    def __repr__(self) -> str:
        ...
    def mask(self) -> NDArray[np.uint32]:
        """The allowed tokens, as packed uint32 words: token i is bit i % 32 of word i // 32."""
        ...
    def fill_mask(self, bitmask: NDArray[np.uint32], /) -> None:
        """Like `mask()`, but writes the words into `bitmask`. A longer one is fine: the extra words are set to 0. May release the GIL."""
        ...
    @property
    def mask_bit_len(self) -> int:
        """The mask's length in bits (max token ID plus one)."""
        ...
    def commit_token(self, token_id: int, /) -> bool:
        """Advances the state by the token. If it isn't allowed, returns `False` and terminates the state."""
        ...
    def commit_bytes(self, data: bytes, /) -> bool:
        """Advances the state by the bytes. If they aren't allowed, returns `False` and terminates the state."""
        ...
    def forced_bytes(self) -> bytes:
        """The bytes that must come next."""
        ...
    def is_accepting(self) -> bool:
        """Whether the output so far could end here."""
        ...
    def is_terminated(self) -> bool:
        """Whether nothing more can be committed."""
        ...
    def copy(self) -> ConstraintState:
        """Creates an independent state at the same position."""
        ...
    def __copy__(self) -> ConstraintState:
        ...
    def __deepcopy__(self, memo: dict[int, Any]) -> ConstraintState:
        ...

@final
class MaskStrategy:
    """How masks are computed."""
    def __new__(cls, _private: NoReturn, /) -> MaskStrategy: ...
    AUTO: ClassVar[MaskStrategy]
    """The default. Currently resolves to `FAST_MASKS`."""
    FAST_COMPILE: ClassVar[MaskStrategy]
    """Faster compilation, slower masks."""
    FAST_MASKS: ClassVar[MaskStrategy]
    """Faster masks, slower compilation."""

    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Externs(Mapping[str, "Extern"]):
    """A read-only mapping of extern names to `Extern`."""
    def __new__(cls, _private: NoReturn, /) -> Externs: ...
    @property
    def unbound(self) -> Externs:
        """Only externs that still need bindings."""
        ...
    def __repr__(self) -> str:
        ...
    def __eq__(self, other: object, /) -> bool:
        ...

@final
class Extern:
    """A named placeholder in a grammar."""
    def __new__(cls, _private: NoReturn, /) -> Extern: ...
    @property
    def name(self) -> str:
        ...
    @property
    def kind(self) -> Literal["token", "grammar"]:
        """More kinds may be added."""
        ...
    def __repr__(self) -> str:
        ...
    def __eq__(self, other: object, /) -> bool:
        ...

    def __hash__(self) -> int: ...

class GLRMaskError(Exception):
    """An error raised by GLRMask."""
    kind: Literal[
        "syntax",                # The grammar source (GLRM or Lark) or JSON Schema is malformed.
        "invalid_input",         # An invalid argument, binding or token ID.
        "unbound_extern",        # An extern is still unbound.
        "compilation",           # A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish.
        "resource_limit",        # A resource limit, such as a size, memory or work budget, was exceeded.
        "strategy_unsupported",  # The chosen strategy can't handle this grammar; another strategy may work.
        "serialization",         # Saved bytes are damaged or from another GLRMask version.
        "vocab_mismatch",        # A compiled artifact or module belongs to another vocabulary.
        "buffer_too_small",      # The supplied output buffer is too small.
        "internal",              # A bug in GLRMask.
    ]
    """The category of this error. More kinds may be added."""
