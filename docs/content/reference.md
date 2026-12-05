## Token bytes

GLRMask needs each token's exact bytes. Unfortunately, Hugging Face tokenizers have no API that returns a token's bytes ([huggingface/tokenizers#2719](https://github.com/huggingface/tokenizers/issues/2719)); each tokenizer family stores them in its own encoding (`Ġ` for byte-level BPE, `▁` and `<0x..>` for SentencePiece). Converting them is outside GLRMask's scope.

[toktrie_hf_tokenizers](https://crates.io/crates/toktrie_hf_tokenizers) does this conversion for Rust.

Create one `Vocab` per tokenizer and reuse it. It caches work that compilations share, so later compiles are much faster.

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

### Forced bytes

`forced_bytes()` gives the bytes that must come next, stopping before a choice, an accepting position or a token-set item. To feed these bytes to a token-based model, tokenize them and commit the resulting tokens. Long forced runs may be returned in parts.

{{composition}}

### Modules and expressions

A grammar extern accepts a grammar, module, constraint, expression or token set. A token extern accepts only a token set. Each extern is bound once; copy a module to use different bindings. Bindings capture the supplied values. A model token can span the boundary between grammar parts.

`precompile(vocab)` compiles as much of a module as possible with its current bindings. Precompiled work is tied to the vocabulary. Modules can be saved with unbound externs and loaded later.

Load only bytes that `save()` produced with the same GLRMask version. Damaged bytes are rejected. Bytes built by an attacker can crash the process.

Combine parts using `Expr.choice`, `Expr.sequence` and `Expr.literal`. Use `Grammar.from_expr` for expressions made entirely of grammar and literal parts; bind expressions containing compiled parts or token sets on a module.

## Token sets

A `TokenSet` matches one of its token IDs, including special tokens with no bytes. Token IDs can be allowed through an extern binding even if absent from the vocabulary. See [token sets](docs/token-sets.md).

## Mask strategies

`AUTO`, the default, is the same as `FAST_MASKS`. `FAST_MASKS` (static masking) and `FAST_COMPILE` (dynamic masking) never switch: if that strategy can't handle the grammar, compile fails with `resource_limit` or `strategy_unsupported`. For static masking the message suggests `FAST_COMPILE`. Previously compiled components keep their own masking engine. Pass the strategy when compiling or precompiling.

Every strategy gives the same masks. A token is allowed only if the output can still be completed.

## Grammar formats

JSON Schema supports drafts 4, 6, 7, 2019-09 and 2020-12. Valid features that GLRMask doesn't support fail with `compilation`. `format` is the exception: it is ignored.

In GLRM, Lark and expressions, a rule that can never finish, such as `nt dead = "x" dead`, fails with `compilation`. So does a grammar that matches nothing.

### What a JSON Schema generates

- **Extra properties are allowed** unless the schema sets `"additionalProperties": false`. That is the JSON Schema default, and the reason the quickstart sets it.
- **`format` is not enforced.** `{"type": "string", "format": "date"}` accepts any string.
- The layout is fixed: `", "` between items and `": "` after keys, with no other whitespace. Other layouts are rejected.
- Properties come in schema order. Extra properties come after the declared ones.
- Strings are raw UTF-8, as from `json.dumps(value, ensure_ascii=False)`. Only control characters use `\uXXXX` escapes.
- Integers have one spelling: `1.0` and `1e3` are not integers. Numbers allow fractions and exponents.
- `pattern` has its ECMAScript meaning: `\d` and `\w` are ASCII, and the match is unanchored.
- A branch with no finite instance, such as a required property that refers back to its own object, matches nothing and is dropped. A schema that matches nothing, such as `false`, fails with `compilation`.

New JSON Schema behaviour arrives as options.

See the [GLRM format](docs/glrm-format.md) and [Lark dialect](docs/lark-dialect.md) for grammar syntax and extensions.

## Errors

Fallible operations report an error category with the same meaning across all bindings (Rust `ErrorKind`, Python `GLRMaskError.kind`, Node/TS `GLRMaskError.kind`, C `GLRMASK_ERROR_*`, C++ `glrmask::ErrorKind`):

| Category | Meaning |
| --- | --- |
| `syntax` | The grammar source (GLRM or Lark) or JSON Schema is malformed. |
| `invalid_input` | An invalid argument, binding or token ID. |
| `compilation` | A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish. |
| `resource_limit` | A resource limit, such as a size, memory or work budget, was exceeded. |
| `strategy_unsupported` | `FAST_MASKS` or `FAST_COMPILE` can't handle this grammar; another strategy may work. |
| `serialization` | Saved bytes are damaged or from another GLRMask version. |
| `vocab_mismatch` | A compiled artifact or module belongs to another vocabulary. |
| `buffer_too_small` | The supplied output buffer is too small. |
| `internal` | A bug in GLRMask. |

## Environment variables

GLRMask ignores environment variables unless `GLRMASK_UNSTABLE_ENV=1` is set. Those variables are for debugging and can change in any release.

The exception is `GLRMASK_COMPILE_THREADS`, the size of GLRMask's compile thread pool (10 by default, 6 on Windows). Compiles running at the same time share the pool.
