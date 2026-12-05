# `@glrmask/web`

WebAssembly grammar-constrained decoding for browsers and TypeScript.

GLRMask is a grammar-constrained decoding library for high-throughput LLM serving. It is optimized for fast mask computation with extremely low tail latency, even for complex grammars.

GLRMask supports general context-free grammars, including ambiguous ones. It accepts JSON Schema, Lark and [GLRM](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.1/docs/glrm-format.md).

## Install

```bash
npm install @glrmask/web
```

## Quick start

`@glrmask/web` initializes its WebAssembly module via top-level `await`, so the default entry is ready to use on import with the same API as `@glrmask/node`:

```js
import { Vocab, Grammar, MaskStrategy } from '@glrmask/web';

const encoder = new TextEncoder();
const vocab = new Vocab([
  [0, encoder.encode('{"city":')],
  [1, encoder.encode(' "Perth"}')],
]);

const grammar = Grammar.fromJsonSchema({
  type: 'object',
  properties: { city: { type: 'string' } },
  required: ['city'],
  additionalProperties: false,
});

const constraint = await grammar.compile(vocab, { maskStrategy: MaskStrategy.Auto });
const state = constraint.start();
const mask = state.mask();
```

## Custom WASM URL or TLA-free environments

If your environment does not support top-level `await` or you want to supply a custom `.wasm` URL, `Response`, `ArrayBuffer`, or `WebAssembly.Module` (for example from a CDN or custom asset path), import from `@glrmask/web/manual`:

```js
import { init, Vocab, Grammar } from '@glrmask/web/manual';

await init(new URL('./glrmask_wasm_bg.wasm', import.meta.url));
```

## Memory management

WebAssembly handles are automatically freed by `FinalizationRegistry` when JavaScript objects are garbage collected. For deterministic cleanup in tight loops, call `dispose()` or use `using`:

```js
using anotherState = constraint.start();
```

Vite and webpack 5 can bundle the default entry. For esbuild, import the manual entry and serve the WASM file as an asset; pass its URL to init. Browser and native constraints and modules share the serialization format. Browser saves use raw Zstandard blocks, which can be larger than native compressed saves.
