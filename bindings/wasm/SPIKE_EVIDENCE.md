# GLRMask WebAssembly (Browser) Feasibility Spike Evidence

Branch: `spike/wasm-browser` (off `release/1.0-api` `53868663a`)

## 1. Core Compilation for `wasm32-unknown-unknown`

**Result:** Compiles and runs in Node.js and Chrome (`glrmask-wasm` `--release`).

### Blockers & Workarounds

| Blocker | Where | Workaround in Spike |
|---|---|---|
| `getrandom` v0.2.17 (`im`, `rand`) | `Cargo.toml` | Added `getrandom = { version = "0.2", features = ["js"] }` under `cfg(target_arch = "wasm32")` |
| `getrandom` v0.3.4 (`ahash`) | `Cargo.toml` + build env | Added `getrandom03` with `features = ["wasm_js"]` and `RUSTFLAGS='--cfg getrandom_backend="wasm_js"'` |
| `zstd` / `zstd-sys` (C library, requires `clang` + wasm C shim) | `Cargo.toml`, `src/lib.rs`, 6 `src/` files | Gated `zstd` to `cfg(not(target_arch = "wasm32"))`; added `crate::zstd` stub returning `Unsupported` `io::Error` (disables binary `save()`/`load()` in spike) |
| `stacker` / `psm` (OS stack growth) | `Cargo.toml`, `src/public_api/stack.rs` | Gated `stacker` to `cfg(not(target_arch = "wasm32"))`; `with_deep_stack` runs directly on `wasm32` |
| `std::time::Instant` (compiles, **panics at runtime** on `wasm32-unknown-unknown`) | 107 files in `src/` and `crates/` | Routed through `glrmask_invariant::Instant` with a zero-cost no-op `Instant` on `wasm32` (production should use `web-time`) |
| `std::env::vars_os()` (compiles, **panics at runtime** on `wasm32-unknown-unknown`) | `src/env.rs` | Gated `snapshot()` on `wasm32` to return an empty `HashMap` |
| `std::thread::spawn` / `rayon` | `src/compiler/mod.rs`, `src/compiler/constraint_compose.rs` | `rayon` falls back to single-threaded on `wasm32`; `macro_parallelism_disabled()` returns `true` on `wasm32` to skip `std::thread::spawn` |

No SIMD intrinsics or `mmap` blockers were encountered in `src/` or `crates/`.

## 2. `wasm-bindgen` JS API

Implemented in `bindings/wasm/src/lib.rs`, `bindings/wasm/index.js`, and `bindings/wasm/index.d.ts`, mirroring `bindings/node/index.cjs`:
- `init()` (async WASM instantiation) + `version()`
- `Vocab`, `TokenSet`, `Grammar`, `Expr`, `Module`, `Constraint`, `ConstraintState`, `MaskStrategy`, `GLRMaskError`

## 3. Size & Benchmark Numbers

- **WASM binary (`glrmask_wasm_bg.wasm`, `--release`, unstripped, no `wasm-opt`):**
  - Raw: `27,014,890` bytes (`25.76 MiB`)
  - Brotli: `4,853,659` bytes (`4.63 MiB`)

- **JSON Schema Sample Benchmark** (`bindings/wasm/bench/run_bench.mjs`: 4 schemas including `github_hard_o21074.schema.json` and `o9838_problem_schema.json`, 1,024-token vocab, 151 mask+commit steps):

| Target | Compile max | Compile p99 | Compile p50 | TBM max | TBM p99 | TBM p50 | TBM mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native Node (`glrmask.win32-x64-msvc.node`) | 715.7 ms | 715.7 ms | 210.3 ms | 46.5 µs | 29.1 µs | 4.4 µs | 5.6 µs |
| Chrome (Playwright headless) | 1,721.7 ms | 1,721.7 ms | 545.3 ms | 1,600.0 µs | 1,000.0 µs | 0.0 µs* | 33.8 µs |

*\*Chrome `performance.now()` is quantized to 100 µs without COOP/COEP headers; `init()` took `81.2 ms`.*
- **WebKit (Playwright):** Not measured on this Windows host (`webkit-2227/Playwright.exe` missing and `playwright install webkit` hung after download).

### WASM Threads (`SharedArrayBuffer` + COOP/COEP)
Using `wasm-bindgen-rayon` + `SharedArrayBuffer` would parallelize `Grammar::compile` (closing part of the ~2.5× compile gap vs native), but requires every host page to serve `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers (which breaks third-party iframes, embeds, and CDN assets lacking CORP/CORS) plus Web Worker spawning. Single-threaded WASM should remain the default.

## 4. In-Browser Demo

`bindings/wasm/demo/index.html` loads a 265-token demo vocab, compiles a JSON schema, and steps through tokens showing live `mask()`, `forcedBytes()`, `isAccepting()`, and `isTerminated()`. Verified in headless Chrome (`{"color": "blue", "count": 9}`).

## 5. XGrammar Web Comparison

XGrammar ships `@mlc-ai/web-xgrammar` (`0.1.27` on npm, used by WebLLM) compiled via Emscripten to `.wasm` + `.js` glue (`2,385,163` bytes / `2.27 MiB` unpacked).

## 6. Recommendation

- **Feasible:** Yes.
- **Recommended package:** `@glrmask/web` (ESM + `.wasm` + `.d.ts`, `init()` + Web Worker helper).
- **Target release:** **1.1** (not 1.0) — needs `.wasm` size reduction (`wasm-opt -Oz`, stripping debug/diagnostic code paths, and pure-Rust decompression or `save`/`load` story) plus macOS WebKit verification.
