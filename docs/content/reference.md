## Token bytes

GLRMask needs each token's exact bytes. Unfortunately, Hugging Face tokenizers have no API that returns a token's bytes ([huggingface/tokenizers#2719](https://github.com/huggingface/tokenizers/issues/2719)); each tokenizer family stores them in its own encoding (`Ġ` for byte-level BPE, `▁` and `<0x..>` for SentencePiece). Converting them is outside GLRMask's scope.

[toktrie_hf_tokenizers](https://crates.io/crates/toktrie_hf_tokenizers) does this conversion for Rust.

## Generating

Use one `ConstraintState` per sequence. Allow EOS when `is_accepting()` is true; stop if EOS is sampled. `is_terminated()` indicates that no further tokens or bytes are accepted. A rejected commit terminates the state.

For PyTorch serving, allocate a reusable packed mask on the CPU, with `V` equal to the logits width (at least each state's mask bit length):

```python
bitmask = torch.empty((len(states), (V + 31) // 32), dtype=torch.int32, pin_memory=True)
for i, state in enumerate(states):
    state.fill_mask(bitmask[i].numpy().view(np.uint32))
mask_on_device = bitmask.to(device, non_blocking=True)
# Apply the packed mask on the device. Wait for the transfer before reusing the CPU buffer.
```

Token `i` is bit `i % 32` of word `i // 32`. The buffer may be longer than the mask: `fill_mask` sets the extra words to 0, so the logits past the vocabulary are masked out too.

### Forced bytes

`forced_bytes()` gives the bytes that must come next, stopping before a choice, an accepting position or a token-set item. To feed these bytes to a token-based model, tokenize them and commit the resulting tokens. Long forced runs may be returned in parts.

{{composition}}

### Modules and expressions

A grammar extern accepts a grammar, module, constraint, expression or token set. A token extern accepts only a token set. Each extern is bound once; copy a module to use different bindings. Bindings capture the supplied values. A model token can span the boundary between grammar parts.

`precompile(vocab)` compiles as much of a module as possible with its current bindings and ties the module to `vocab`, whatever the mask strategy. Binding a constraint, or a module that is already tied, ties the module the same way. After that, every `precompile` and `compile` must use the same vocabulary. `compile(vocab)` on a module that isn't tied leaves it untied, so one neutral module can compile for several vocabularies. Copy it before you precompile it for one of them.

A bound token set holds token IDs only. Its IDs must mean the same tokens in every vocabulary you compile the module for.

Modules can be saved with unbound externs and loaded later. Loading a module that has compiled work takes the vocabulary it was compiled with, and reads all of that work at once. A server loads a saved module at start-up, then compiles from it. A module without compiled work loads without a vocabulary.

A constraint can be bound to any grammar extern, with one exception. If it was compiled with `FAST_COMPILE` and its grammar can reduce in a circle, as in `nt s = s s "b"? | "a"`, `compile` fails with `strategy_unsupported`. Bind the grammar or a module instead.

Combine parts using `Expr.choice`, `Expr.sequence` and `Expr.literal`. Use `Grammar.from_expr` for expressions made entirely of grammar and literal parts. An expression that contains modules, constraints or token sets makes a module: `Module(expr)`, in Rust `Module::from_expr(&expr)`. You can also bind it to an extern.

## Token sets

A `TokenSet` matches one of its token IDs, including special tokens with no bytes. Token IDs can be allowed through an extern binding even if absent from the vocabulary. See [token sets](docs/token-sets.md).

## Mask strategies

`FAST_MASKS` (static) gives faster masks and slower compilation. `FAST_COMPILE` (dynamic) gives faster compilation and slower masks. `AUTO`, the default, currently resolves to `FAST_MASKS`.

A strategy on `precompile` or `compile` covers what that call still has to compile. Finished static work is never rebuilt or replaced. `FAST_COMPILE` work is done again: `precompile` with it alone keeps nothing for later, and a bound constraint that was compiled with it is converted in every `compile`. Use `FAST_MASKS` for parts that you compile from often.

## Build limits

A grammar can be short and still take minutes or many gigabytes to compile. If your grammars come from users, set limits:

```python
constraint = grammar.compile(vocab, memory_limit=1 << 30, time_limit=5.0)
```

`compile` and `precompile` take both. A build that reaches one fails with `resource_limit`, and the message says which limit and at what step. Its memory is freed, and other builds carry on. There are no limits by default.

- `memory_limit` is in bytes. GLRMask counts what its own tables take, without the vocabulary. The process can use several times more: with a limit of 1 GiB, the worst grammar we tried had a real peak of 4 GiB, and 5 GiB when it was built three times in a row, because freed memory can stay with the process. The number of threads doesn't change the count. The first builds with a new vocabulary can count slightly more or less than later ones.
- `time_limit` is in seconds, from the call until it returns. Where `GLRMASK_COMPILE_THREADS` is set, waiting for a thread counts. A build that takes about as long as the limit can pass once and fail the next time.

`FAST_COMPILE` needs less of both, so it can succeed where `FAST_MASKS` reaches a limit. `AUTO` doesn't switch over by itself.

A finished constraint says how much it keeps: `constraint.memory_size` is about how many bytes it takes, for a cache that has a limit in bytes. What constraints share through the vocabulary isn't counted.

## Grammar formats

JSON Schema supports drafts 4, 6, 7, 2019-09 and 2020-12. Valid features that GLRMask doesn't support fail with `compilation`, with the exception of `format`, which is ignored.

In GLRM, Lark and expressions, a rule that can never finish, such as `nt dead = "x" dead`, fails with `compilation`. A grammar that matches nothing, such as an empty choice, compiles to a constraint that accepts nothing.

### What a JSON Schema generates

- **Extra properties are allowed** unless the schema sets `"additionalProperties": false`.
- **`format` is not enforced.** `{"type": "string", "format": "date"}` accepts any string.
- Properties come in schema order. Extra properties come after the declared ones.

See [JSON Schema](docs/json-schema.md) for `pattern`, schemas that match nothing, and new behaviour.

See the [GLRM format](docs/glrm-format.md) and [Lark dialect](docs/lark-dialect.md) for grammar syntax and extensions.

## Errors

Fallible operations report an error category with the same meaning across all bindings (Rust `ErrorKind`, Python `GLRMaskError.kind`, Node/TS `GLRMaskError.kind`, C `GLRMASK_ERROR_*`, C++ `glrmask::ErrorKind`):

| Category | Meaning |
| --- | --- |
| `syntax` | The grammar source (GLRM or Lark) or JSON Schema is malformed. |
| `invalid_input` | An invalid argument, binding or token ID. |
| `unbound_extern` | An extern is still unbound. |
| `compilation` | A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish. |
| `resource_limit` | A resource limit, such as a size, memory or work budget, was exceeded. |
| `strategy_unsupported` | The chosen strategy can't handle this grammar; another strategy may work. |
| `serialization` | Saved bytes are damaged or from another GLRMask version. |
| `vocab_mismatch` | A compiled artifact or module belongs to another vocabulary. |
| `buffer_too_small` | The supplied output buffer is too small. |
| `internal` | A bug in GLRMask. |

If a bound part can't be compiled, the message names the extern it is bound to. Later releases may add error kinds. Handle kinds you don't know.

## Environment variables

GLRMask ignores environment variables unless `GLRMASK_UNSTABLE_ENV=1` is set. Those variables are for debugging and can change in any release.

The exception is `GLRMASK_COMPILE_THREADS`, the most threads that all builds in the process use together. A build that runs alone gets all of them. Builds that start while none is free wait their turn, so one long build holds up all others. Without it, no build waits: one that runs alone gets 10 threads (6 on Windows), those that start in the meantime get fewer, and `FAST_COMPILE` builds also use Rayon's global pool. A Rust program that starts a build without limits inside its own Rayon pool uses that pool too.
