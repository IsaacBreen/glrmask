## Vocabularies and token sets

`new Vocab(entries)` takes an iterable of `[id, bytes]` pairs (such as an array or Map), with each token's exact bytes as a `Uint8Array` or `Buffer`.
Use the bytes the tokenizer produces, not its display form: a token may be part of a UTF-8 character. IDs need not be
contiguous, and two tokens may have the same bytes. An ID can't appear twice. Leave out tokens with no bytes, such as
tool-call tokens; a token set can still allow them.

```js
const vocab = new Vocab(
  [
    [0, Uint8Array.of(0xc3)],
    [1, Uint8Array.of(0xa9)],
    [2, Buffer.from('é')],
  ]
);
```

`new TokenSet(ids)` is a set of token IDs, and
`TokenSet.fromRanges([{start, end}])` builds one from ranges that exclude `end`. See [token
sets](https://github.com/IsaacBreen/glrmask/blob/main/docs/token-sets.md).

## Grammars

| Factory | Input |
| --- | --- |
| `Grammar.fromGlrm(source)` | [GLRM](https://github.com/IsaacBreen/glrmask/blob/main/docs/glrm-format.md) |
| `Grammar.fromJsonSchema(schema)` | JSON Schema, as JSON text or a value |
| `Grammar.fromLark(source)` | [Lark](https://github.com/IsaacBreen/glrmask/blob/main/docs/lark-dialect.md) |

## Composing grammars

{{composition}}

On a Module, `bind(name, value)` takes a `Grammar`, `Module`, `Constraint`, `Expr`, or `TokenSet`. `bind` changes the module in place, so `clone()` it first to bind the
same one in different ways. `externs.unbound` lists the unbound names.

`Expr.choice(...parts)`, `Expr.sequence(...parts)` and `Expr.literal(text)` combine grammars without writing a new one:

```js
const reply = Expr.choice(Grammar.fromLark('start: "yes"'), Grammar.fromLark('start: "no"'));
const grammar = Grammar.fromExpr(Expr.sequence(Expr.literal('Answer: '), reply));
```

An expression for `Grammar.fromExpr` must not contain modules, constraints or token sets, even indirectly. Use `new Module(expr)` for those, or bind the expression to an extern.

`precompile(vocab)` compiles as much of a module as possible with its current bindings and ties the module to `vocab`, whatever the mask strategy. Binding a constraint, or a module that is already tied, ties the module the same way. After that, every `precompile` and `compile` must use the same vocabulary. `compile(vocab)` on a module that isn't tied leaves it untied, so one neutral module can compile for several vocabularies. `clone()` it before you precompile it for one of them.

A bound token set holds token IDs only. Its IDs must mean the same tokens in every vocabulary you compile the module for.

Modules can be saved with unbound externs and loaded later. Loading a module that has compiled work takes the vocabulary it was compiled with, and reads all of that work at once. A server loads a saved module at start-up, then compiles from it. A module without compiled work loads without a vocabulary.

## Mask strategies

`compile` and `precompile` take `{maskStrategy, memoryLimit, timeLimitMs}`.

| `MaskStrategy` | Value | Preference |
| --- | --- | --- |
| `Auto` | `'auto'` | The default. Currently resolves to `FastMasks`. |
| `FastCompile` | `'fast_compile'` | Faster compilation, slower masks. |
| `FastMasks` | `'fast_masks'` | Faster masks, slower compilation. |

These are preferences, not speed guarantees.
See [mask strategies](https://github.com/IsaacBreen/glrmask/blob/main/GUIDE.md#mask-strategies).

## Build limits

```js
const constraint = await grammar.compile(vocab, {memoryLimit: 2 ** 30, timeLimitMs: 5000});
```

A build that reaches a limit fails with a `GLRMaskError` whose code is `resource_limit`. There are no limits by default.
In async calls, the time counts from when the build starts on one of Node's worker threads.
See [build limits](https://github.com/IsaacBreen/glrmask/blob/main/GUIDE.md#build-limits).

## Generating

```js
const state = constraint.start();
const mask = new Uint32Array(Math.ceil(constraint.maskBitLength / 32));
state.fillMask(mask);
const allowed = (id) => ((mask[id >>> 5] >>> (id & 31)) & 1) === 1;
```

A mask contains packed uint32 words: token i is bit i % 32 of word Math.floor(i / 32).
`fillMask` writes it into an array you reuse, and sets any extra words to 0; `mask()` returns a new one.

`commitToken` and `commitBytes` consume the input. If the input isn't allowed, they return false and terminate the state. Commit special tokens and token sets with `commitToken`;
bytes never match them.

`isAccepting()` says whether the output so far could end here, and `isTerminated()` whether nothing more can be
committed. `forcedBytes()` returns the bytes that must come next. Tokenize and commit them yourself; exact token-set items are not included.

[examples/generate.mjs](https://github.com/IsaacBreen/glrmask/blob/main/bindings/node/examples/generate.mjs) is a
complete generation loop.

## Async and sync

`compile`, `precompile`, `save` and `load` return promises and run off the main thread. Everything else is synchronous.

An async call works on a snapshot of its inputs, so changing or disposing them afterwards doesn't affect it. If a module
is bound while its `precompile` is running, the promise rejects; precompile it again.

## Saving

```js
const bytes = await constraint.save();
const restored = await Constraint.load(bytes, vocab);

const moduleBytes = await call.save();
const module = await Module.load(moduleBytes, vocab);
```

Saved bytes are the same in every binding, so a constraint saved from Python loads in Node. A saved constraint doesn't
include its vocabulary: pass the same vocabulary to `load`, which checks that it matches exactly. A saved module with
compiled work needs its vocabulary in the same way; one without compiled work loads without a vocabulary. Saved bytes are only guaranteed to load in
the same GLRMask version on the same architecture, so keep the grammar source to compile again after an upgrade. Don't
load saved bytes from untrusted sources.

Empty ranges are no-ops; reversed ranges are invalid. Bindings capture their values. Stop decisions belong to the caller: committing an unknown EOS rejects the state even if it was accepting.

## Errors

Arguments of the wrong type throw `TypeError`. Native GLRMask errors throw a
`GLRMaskError`, whose `kind` is one of:

| Kind | |
| --- | --- |
| `'syntax'` | The grammar source (GLRM or Lark) or JSON Schema is malformed. |
| `'invalid_input'` | An invalid argument, binding or token ID. |
| `'unbound_extern'` | An extern is still unbound. |
| `'compilation'` | A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish. |
| `'resource_limit'` | A resource limit, such as a size, memory or work budget, was exceeded. |
| `'strategy_unsupported'` | The chosen strategy can't handle this grammar; another strategy may work. |
| `'serialization'` | Saved bytes are damaged or from another GLRMask version. |
| `'vocab_mismatch'` | A compiled artifact or module belongs to another vocabulary. |
| `'buffer_too_small'` | The supplied output buffer is too small. |
| `'internal'` | A bug in GLRMask. |

Using a disposed object throws `'invalid_input'`. If the module changes during asynchronous precompile, it rejects with `'invalid_input'`. Async methods reject with the same errors. Out-of-u32 commit arguments raise RangeError without changing the state.

## Freeing memory

Objects hold native memory, freed when they are garbage collected. `dispose()`, or a `using` declaration, frees it
straight away. Disposing twice is harmless. A state keeps its constraint alive, so disposing the constraint doesn't affect
states already started.

## API reference

[index.d.cts](https://github.com/IsaacBreen/glrmask/blob/main/bindings/node/index.d.cts) documents every class and method.
CommonJS and ESM export the same API.

## Building from source

You need Node.js 22 or newer, a stable Rust toolchain, and a C/C++ compiler. On Windows, use a Visual Studio Developer
PowerShell with the MSVC build tools.

```sh
npm ci --ignore-scripts --prefix bindings/node
npm run build --prefix bindings/node
```

`npm run build` puts the compiled addon next to the package's loader, where it takes priority over an installed platform
package. `npm pack --prefix bindings/node` makes a package you can install elsewhere. A build runs only on the platform it
was built for.
