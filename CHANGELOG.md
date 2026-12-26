# Changelog

## 1.0.0

### API surface

- A Module is built from a grammar or an expression, `Module(expr)`, in Rust `Module::from_expr(&expr)`. `precompile` and `compile` take the vocabulary.
- `Module.load` takes the vocabulary as an optional second argument, `Module::load(bytes, Some(&vocab))` in Rust. A saved module with compiled work can't be loaded without it. The vocabulary is checked and all compiled work is read in `load`, so a file for another model fails there and the first compile no longer pays for the reading.
- Expressions and bindings accept tokens only as a `TokenSet`. Grammar bindings and expressions reject model-specific TokenSets, including nested expressions. Bind them on a Module.
- Python `Expr.sequence` and `Expr.choice` take their parts as separate arguments.
- Binding externs is exclusively a Module operation in all languages.
- Vocab has one constructor from IDs to bytes. Rust `Vocab::new` takes any `(u32, bytes)` iterator and returns `Result`; duplicate IDs or IDs above the maximum return `InvalidInput` instead of panicking. Python uses `Vocab({id: bytes})`; `from_dict`, `from_id_to_bytes`, `from_llama_cpp` and `llama_cpp_end_token_ids` are removed.
- Rust token-set ranges are half-open.
- Rust: `ConstraintState` owns its constraint, has no lifetime parameter and can be stored or moved freely. `ExternKind` is re-exported from the public grammar crate.
- Batch token commitment is removed from the 1.0 public API. Committing an integer ID that cannot be admitted returns false and terminates the state.

### Masks

- `MaskStrategy` has three values: Auto, FastCompile and FastMasks. Auto, the default, currently resolves to FastMasks and no longer falls back to dynamic masking. Concrete engine, backend and boundary settings are internal only.
- Removed `BoundaryMaskStrategy` and `Grammar.precompile`. Use a Module to precompile. Boundaries use the automatic strategy.
- Rename `mask_len` to `mask_bit_len` (Node: `maskBitLength`). It returns token slots instead of packed words, including zero for an empty domain. Rust adds `ConstraintState::mask_bit_len` to match the other bindings. In Python, `mask_bit_len` is a read-only property.
- Starting a state no longer computes its first mask; the first `mask` or `fill_mask` call does.
- Compiling a static constraint ends with one commit and two masks on a state that is thrown away, so that the first real step finds code and tables loaded. No result is kept.
- FastMasks: constraints keep ready masks for the final token sets of the parser automaton. The median step on JavaScript falls from 15.58 to 7.06 µs. A loaded constraint takes up to 16 MB more memory and up to about 9 ms more to load; saved files don't grow.
- FastMasks: large grammars build faster and need less memory. On one thread the JavaScript grammar goes from 11.2 to 9.2 seconds to its first mask, and from 775 to 703 MB at its peak.
- FastMasks: on one thread the JavaScript grammar builds in another 16% less time, and its saved file gets 35% smaller.

### Python

- `mask()` returns packed uint32 words: token `i` is bit `i % 32` of word `i // 32`. It returned a Boolean array, and its `size` argument is gone. `fill_mask` accepts packed uint32 arrays (view an int32 buffer as uint32) and releases the GIL during computation. Use distinct states and nonoverlapping output buffers for concurrent calls.
- Strategies, token sets and externs are hashable. Externs keys, values and items are mapping views.

### Errors

- `ErrorKind` has no payloads. New kinds `Syntax`, `InvalidInput`, `UnboundExtern` and `Internal` replace `GrammarParse` and `InternalInvariant` and move caller mistakes from `Compilation` to `InvalidInput`. `kind()` returns it by value. If a part bound to an extern can't be compiled, the message names the extern. Public `From` implementations for internal error types are removed.
- Python raises `glrmask.GLRMaskError` (a `ValueError`) with `.kind`. Node's `GLRMaskError` has `.code` and a plain message. Caught Rust panics are reported as Internal in C and Node.

### Grammar languages

- Lark rejects numeric token atoms, lists, complements and wildcards. Use named token externs bound on a Module.
- GLRM reserves `as`, `fn`, `let`, `mod`, `pub`, `macro` and `include`. Extra semicolons are allowed.
- GLRM no longer has a legacy dialect. Grammars using `::=` are now errors. `@token(...)` and `@tokens(...)` are removed; declare `extern token NAME;` and bind it in code instead. `@mark(id)`, still accepted in 0.5.0 despite its release notes, is now an error.

### C ABI and C++

- C ABI revision 12. `glrmask_module_load` takes the vocabulary, or NULL. Batch token commitment is removed, the old hard-selector codes are rejected and the former tuning fields are reserved. C and C++ no longer expose direct Grammar token-set binding.
- C single-token and byte commits return `bool`, batch commits return a count, and `GLRMASK_REJECTED` is removed.
- C status codes are 0 (OK), 1 (Syntax), 2 (InvalidInput), 3 (Compilation), 4 (ResourceLimit), 5 (StrategyUnsupported), 6 (Serialization), 7 (VocabMismatch), 8 (BufferTooSmall), 9 (Internal) and 10 (UnboundExtern).

### Stability policy

From 1.0, GLRMask follows semantic versioning. A 1.x release won't break the public API in Rust, Python, Node.js, C or C++, GLRM syntax, or which tokens a mask allows for a given grammar and vocabulary (bug fixes aside). Minor releases may add things, including new error kinds. Not covered: items hidden from the docs (`#[doc(hidden)]`), the `internal-api` feature, anything under a `__private` path, and saved bytes: a Module or Constraint saved by one version may not load in another, so keep the grammar source. A minor release may raise the minimum supported Rust version.

### Sub-crates

- The grammar, vocabulary, lexer, GLR, JSON Schema, terminal-DWA, parser-DWA and DWA-merge sub-crates are at 0.7.0. The weight, weighted-automata and artifact crates are at 0.6.0, and the invariant and finite-automata crates at 0.5.0.

### Fixes

- A repeat inside a choice no longer goes on after the other options: `"a" ("b" | "c"*)` accepted `abc`. Wherever a group with a bare `*` or `+` option was part of something longer, masks allowed too much.
- Text that can be split into terminals in more than 64 ways is read right. GLRMask kept 64 of these readings and refused text that only another one allows. It now keeps up to 4,096. Text that needs more panics in Rust and raises an error in the other languages, when it is committed or in the next mask.
- `x{2,}` no longer lifts the limit of every other bounded repeat of `x` in the grammar: next to it, `x{0,1}` accepted any number.
- A counted group whose copies can have different lengths no longer loses texts when something follows it: `/(b+){2}a/` allowed nothing at all, and the JSON Schema pattern `^([A-Z]\w*){2}$` refused every string. Only a text that must be cut into shorter copies than the longest possible ones was affected. Groups with very irregular copies take longer to compile than before: `/(bbaa|aaa|aaba+|b){32}c/` takes 1 to 2 seconds. All versions since 0.1.0 have this fault.
- FastMasks: a token that holds eight or more of the same terminal in a row no longer changes the masks of shorter ones. With `nt a = ("b" a "b")*` a right token like "bbc" was refused at the start and wrongly allowed after "b". It needs a terminal that can always be repeated while its number decides what may follow, such as `**` inside `**` in Markdown. FastCompile was right. All versions since 0.1.1 have this fault.
- Where the output so far can be read in two ways that lead to the same place in the grammar, it stays possible while one of them is. GLRMask kept the restrictions of both, and so refused valid text: with `t T = /[^a]b?/`, `t W = / /`, `ignore W` and `nt s = T "b" T`, it refused "  bc". Versions 0.4.0 and 0.5.0 have this fault too.
- JSON Schema: an `allOf` that refers back to its own schema, like `{"allOf": [{"$ref": "#"}, {"type": "object"}]}`, means its other conditions. It ended the process with a stack overflow. A schema that is nothing but such a loop, like `{"$ref": "#"}`, now accepts any value. It accepted none.
- Lark: a grammar with a token extern or an inline `%json` beside a bound grammar extern compiles with FastMasks and Auto. It was refused with "extern unbound".
- FastMasks: commits and masks no longer take twice as long with every token on very ambiguous grammars. With `s = s s | s s s | "a"`, one step took 2 seconds after 18 letters.
- FastMasks: `compile` waits until its worker threads have ended. They could still slow down the first few steps.
- A terminal with the same pattern as the ignored one is no longer ignored with it. With `t WORDS = / +/`, `t GAP = / +/` and `ignore GAP`, the rule `"a" WORDS "b"` refused "a b"; so did a Lark grammar with `%ignore WS` that uses `WS` in a rule. A literal spelled like the name of the ignored terminal was ignored in its place. Versions 0.4.0 and 0.5.0 have this fault too.
- A regular expression whose first part repeats, such as `/[a-z]*g/`, ends only where it should. As the only terminal of a grammar it took "dogs" for a complete match, and an optional or counted group that begins this way did the same anywhere: `/a(b*d)?/` could end after "ab", and a string with the JSON Schema pattern `^v([0-9]*[.])?$` could be "v12". Versions 0.4.0 and 0.5.0 have this fault too.
- JSON Schema: `^` and `$` in the middle of a `pattern` are checked: `a$b` matches nothing.
- JSON Schema: Character classes in a `pattern` mean what they mean in ECMAScript. `[^é]` leaves out "é", `\W` contains it, `[a&&b]` and `[[:alpha:]]` are plain lists of characters, and a class without characters matches nothing.
- JSON Schema: An excluded limit that is a whole number is refused when the other limit is less than 1 away, as in `{"exclusiveMinimum": 0, "maximum": 0.5}`.
- JSON Schema: `multipleOf` allows negative numbers. This changes behaviour: they were refused on purpose, as llguidance does.
- JSON Schema: A number may have fewer decimals than its limit: `{"maximum": 1.25, "multipleOf": 0.1}` allows `1.2`.
- JSON Schema: Without a `type`, a number limit or an `anyOf` whose parts only have `required` allows values of every other type.
- JSON Schema: a declared property can no longer get around its schema with an escaped name. With `{"properties": {"a": {"type": "integer"}}}`, `{"\u0061": null}` was accepted. It is refused now, as are such spellings of names that a pattern in `patternProperties` covers. Next to such patterns, other escapes like `"\u00e9"` are refused too.
- JSON Schema: `propertyNames` with a pattern refused a name that another object of the schema declares.
- JSON Schema: Next to an `anyOf` with one part, the declared properties come first, as they do with several parts.
- A grammar that allows the empty text also accepts a text of ignored parts only, when such a part could begin a terminal too: `('-' 'q')?` with `t W = ' '+ | '-'` and `ignore W` accepts "-". FastMasks was right.
- FastMasks: a build can no longer mix up two sets of tokens because one got the memory of another that had just been freed. Masks could have allowed or refused wrong tokens, above all in linked grammars. No such grammar is known: the fault showed only in tests of single functions. Version 0.5.0 has it too.
- FastMasks: in linked grammars, a terminal that ended takes its longest match also when the bytes that would make it longer belong to another grammar. After the "a" of a bound `t T = /ab?/`, the mask offered the token "bc" to a host that goes on with `"bc"`, and committing it failed. `commit_token`, FastCompile and grammars that link nothing were right. Version 0.5.0 has this fault too.
- A grammar whose rules name each other in turn, `c1 = s0`, `s1 = c1 c1`, `c2 = s1` and so on, no longer doubles in size with every level. With modules nested like that, 20 levels took over 1 GB with FastCompile.
- `start` on modules nested in modules no longer takes twice as long with every level. 56 levels took half a minute with FastMasks.
- FastMasks: the slowest step on very ambiguous grammars with an optional part, such as `s = s s "b"? | "a"`, falls from 146 to 22 ms after 40 letters.
- FastMasks: rules like `s = s "+" s | "a"` and `s = s s | "a"` no longer slow down with the length of the text. At 500 operators the slowest step falls from 34 ms to 2 µs, and at 500 letters from 76 ms to 2 µs. FastCompile gains as much.
- Tags that may stay open, as in HTML, no longer slow down with the length of the text. In a text of 2,000 tags the slowest step falls from 16 to 0.03 ms with FastMasks, and from 16 to 0.9 ms with FastCompile.
- JSON Schema: where two parts of an `anyOf` fit, such as `integer` and `number`, steps no longer slow down with the depth of the nesting. At 500 levels the slowest falls from 510 to 7 µs with FastMasks, and from 307 to 31 µs with FastCompile.
- FastCompile: `is_accepting` no longer takes longer than the commit and the mask together. After 1,000 open brackets it took 45 ms, now 1 ms.
- Deeply nested expressions can be bound and dropped, and a terminal with thousands of optional parts in a row can be compiled. Both ended the process with a stack overflow.
- A grammar, regular expression or JSON text that is nested too deep is a `resource_limit` error. It was `syntax`.
- Lark: `\f` in a string is a form feed.
- Python: using a module while another thread binds or precompiles it raises `GLRMaskError` with the kind `invalid_input`. It was a bare `RuntimeError`.
- An extern can stand where the grammar can also finish a rule first, as in a list with an item that can end with it and an item that can begin with it, or JavaScript with a call as a line of its own. FastMasks and Auto refused it.
- FastMasks: a cycle of right-recursive rules no longer stops a grammar from being built. Casts after prefix operators, as in C, never finished: `nt u = "x" | "&" c` with `nt c = u | "(" "i" ")" c`. FastCompile was right.
- FastMasks: some grammars of a few very ambiguous rules, such as `x = x x | x "a" y x`, now stop with a `resource_limit` error within seconds. They took minutes or ran out of memory before.
- FastMasks: two builds of the same grammar give the same saved file far more often. Equal sets of tokens are saved once, and two steps no longer depend on which parallel part is ready first. Files can still differ with the number of threads. The masks are the same.
- `compile` no longer waits for ever when two threads, or two parts of one grammar, use a new `Vocab` for the first time at once. Version 0.5.0 has this fault too.
- The ignored terminal takes its longest match also when a token ends in the middle of it. With `/#[^\n]*/` ignored, a comment counted as over at the end of each token, so `a(a#)` was a complete text and what followed the "#" could be read as more of the grammar. The usual ignored spaces, and comments that include their line break, were not affected. Versions 0.4.0 and 0.5.0 have this fault too.
- FastCompile: a token of more than 16 bytes can go on with a comment where the text before has two readings. The mask allowed it and `commit_token` returned false.
- Node.js on Windows: a process could crash while it ended, after the right output, with `Assertion failed: !(handle->flags & UV_HANDLE_CLOSING)`. It happened when memory that `mask`, `forcedBytes` or `save` had lent to Node was freed at that moment (see Node's pull request 67417). These arrays belong to Node now.

## 0.5.0

- Replaced token forcing with the read-only `forced_bytes` query. The caller tokenizes and commits the result; exact token-set items are left to the caller.
- `special_token_ids` and `Vocab::with_special_tokens` are removed. A token ID that isn't in the vocabulary never matches text, and a token set can still allow it.
- In C and C++, token ranges are now `{start, end}` with `end` excluded, as in Rust, Python and Node.js. They used to be `{first, last}` with `last` included.
- Markers (`@mark(id)`, `marker_events()` and `marker_ids()`) are removed for now. They will return in a later release.
- Removed EBNF as a grammar format; use Lark or GLRM. In C, `GLRMASK_EBNF` is gone and the other format constants keep their values.
- Removed the vocabulary's length (`len(vocab)` in Python, `vocab.size` in Node.js, `Vocab::size()` in C++, `glrmask_vocab_len` in C). It counted only tokens with bytes; use `mask_bit_len()` for the number of token slots.
- Weight union, combine, `is_disjoint` and `is_subset` use the joins in range-set-blaze 0.8, contributed by Carl Kadie.
- The minimum supported Rust version is now 1.89.
- Lark grammar source rejects numeric token atoms, lists/ranges, complements, wildcard and @token(...); use named token slots and bind TokenSets on a Module.
  Declare a token extern instead (`<|name|>` in Lark) and bind the token to it.
- Committing empty input to a failed state now returns `false`.

## 0.4.0

0.4 is a new API. Code written for 0.3 needs changes; this section lists them.

### Grammars, modules and constraints

- Four types make up the API: `Grammar` (source text, or built from an expression), `Module` (a grammar with its extern
  bindings and any precompiled work), `Constraint` (a grammar compiled for a vocabulary) and `ConstraintState` (one sequence).
- `Grammar` owns its source and has no lifetime parameter. `from_ebnf`, `from_lark`, `from_glrm`, `from_json_schema` and
  `from_expr` parse the source straight away and return a `Result`.
- `grammar.compile(&vocab)` compiles directly. Use a `Module` to compose and reuse: bind its externs, `precompile` it while
  some are still unbound, `save` and `load` it, then `compile`.
- `Expr::choice`, `Expr::sequence` and `Expr::literal` combine grammars, modules and token sets. Each grammar keeps its own
  rules, including which whitespace it ignores, and one token may span several parts.
- Removed: `PreparedGrammar`, `UnlinkedConstraint`, `BuildOptions`, `Requirement`, `BoundaryTriggerDetail`,
  `UnboundExtern`, `link`, `requirements`, `with_options`, `set_options` and `Grammar::exact`.

### Externs

- A grammar declares `extern token NAME`, bound to a `TokenSet`, or `extern grammar NAME`, bound to a grammar,
  module or expression. In Lark, `<|name|>` declares a token extern and `@name` a grammar extern.
- `bind(name, value)` binds in place. Each extern is bound once, on the grammar or module that declares it. A value that
  has unbound externs of its own can't be bound.
- `externs()` lists the declared externs in order, and `externs().unbound()` the ones not yet bound.

### Tokens and vocabularies

- `TokenSet` replaces `Token` and `ExactTokens`. Create one from IDs or from ranges. Its IDs are checked against the
  vocabulary when you compile.
- Tokens with no bytes are now called special tokens: `Vocab::with_special_tokens(ids)`, Python `special_token_ids=`,
  Node.js `specialTokenIds`.
- `Vocab` has `new`, `with_special_tokens`, `get`, `iter`, `len` and `is_empty`. `len` counts only tokens with bytes.
- The Rust `TokenId` alias is removed.

### Generating

- Forcing stops at accepting states.
- `commit_token`, `commit_bytes` and the new `commit_tokens` return `bool` instead of `Result`. A failed commit ends the
  state: later commits fail, the mask is empty and `is_terminated()` is true. Copy the state to try a token without
  committing to it. `is_rejected` is removed.
- `commit_tokens` commits IDs in order and stops at the first one that isn't allowed.
- New `is_terminated()`: whether nothing more can be committed. `is_accepting()` still says whether the input so far is a
  complete match.
- `forced_tokens()` returns the token IDs, not a `Result`.

### Mask strategies

- `MaskStrategy` replaces `Optimization`. It's a compile setting, passed in `CompileOptions` (Python: keyword arguments;
  Node.js: the options object; C and C++: `glrmask_compile_options` and `CompileOptions`):
  - `Auto`, the default, reuses any precompiled work; otherwise it uses `ParserDwa`, or `TokenTrie` when that would be too
    large.
  - `ParserDwa` is slower to compile and has the fastest masks.
  - `TokenTrie` is the fastest to compile and has slower masks. Its settings choose the parser backend (`LrTable` or
    `TemplateDfa`) and whether to merge equivalent tokens.
  - `FAST_COMPILE` and `FAST_MASKS` name the two ends of the trade-off.
- `BoundaryMaskStrategy` makes the same choice for the boundaries between composed parts.
- A strategy you choose explicitly reports an error if it can't be used. Only `Auto` falls back.
- Strategies apply to parts that aren't compiled yet. Precompiled parts are always reused as they are.

### Saving

- `Constraint::save` no longer stores the vocabulary. `Constraint::load(bytes, &vocab)` checks that the vocabulary is
  the one it was saved with. `save_without_vocab` and `load_with_vocab` are removed.
- `Module::save` and `Module::load(bytes)` keep bindings and precompiled work, including for modules with unbound externs.
- Bytes saved by 0.3 can't be loaded.

### Errors

- `Error` has `kind()` and `source_span()`, and its message includes the line and column when they're known. `Error` and
  `ErrorKind` are `#[non_exhaustive]`.
- Messages are rewritten to say what went wrong and what to do about it.

### Grammar languages

- Lark has one dialect, with every GLRMask extension. `LarkOptions` and `LarkProfile` are removed.
- GLRM: `extern` is allowed only at the top level, an inline grammar can't refer to names outside it, `use`, `export`,
  `import` and `super` are reserved, and `shortest { ... }` is removed (use regular subtraction, or Lark's `[lazy]`).

### Bindings

- Python, Node.js, C and C++ have the same model as Rust, with names in each language's style.
- Python: `Module(grammar)`; `bind` accepts a token ID, and `bind(**bindings)` binds several externs at once; `externs`
  is a read-only mapping; `copy()` replaces `clone()`.
- Node.js: `bind` accepts an object to bind several externs at once, on `Grammar` as well as `Module`.
- C and C++: new `glrmask_grammar_unbound_externs`, `glrmask_token_set_equal` (C++ `TokenSet` `==`), and the C++
  `MarkerId` type. The C++ CMake package accepts any 1.x version request.

### Fixes

- Some grammars that used to fail at the build budget now compile.
- `TokenTrie` masks no longer hang on grammars with reduce cycles.
- Compiling a deeply nested grammar on a thread with a small stack no longer overflows it.

## 0.3.1 — 2026-10-18

- Add native C ABI and C++17 RAII bindings, static/shared libraries, CMake installation and external-consumer support.
- Add a Node-API JavaScript/TypeScript package with asynchronous compilation and persistence, synchronous packed masks and commits, owning snapshots, explicit disposal and CommonJS/ESM support.
- Cover the current public source/prepared/constraint lifecycle, exact token sets and ranges, marker observations, forcing, and cross-language artifact interchange with matching builds.
- Add language guides, native build artifacts, platform validation and links to the hosted C++ and JavaScript documentation. The release workflow distributes verified native package and installation artifacts for each platform using tagged, version-aligned source.
- Overhaul Linux portability: reduce glibc minimum for Node and C++ artifacts via portable `manylinux_2_28` build container (glibc >= 2.28, matching Node 22+ runtime requirements), add native Linux musl x64 and ARM64 builds, relocated consumer tests and C++/Node packaging, and add Python musllinux wheels across Python 3.9–3.13.

## 0.3.0 — 2026-10-17

### Components and public APIs

- Use the `Grammar` → `PreparedGrammar` → `Constraint` → `ConstraintState`
  lifecycle. Source descriptions are parsed and cached once; `prepare()` retains
  reusable vocabulary-specific machinery and `link()` creates a closed runnable
  root. The old public `UnlinkedConstraint` / `compile_unlinked` spellings and
  implicit runnable-constraint child bindings are no longer exposed.
- Make `Grammar.bind(name, value)` and `PreparedGrammar.bind(name, value)`
  single-item mutations in both Rust and Python. They return `Result<()>` and
  `None`, respectively, and leave the previous configuration intact on error.
  Cheap `clone()` creates an independent handle; Python also supports `copy.copy`
  and `copy.deepcopy`. Attaching an open child captures its current snapshot.
  Later edits do not change parents, siblings, or already compiled constraints.
  Qualified `child::NAME` requirements retain their types and source spans.
- Keep explicit `extern token NAME` and `extern grammar NAME` contracts.
  `Token(id)` / `Token::new(id)` consumes one original ID and is checked against
  the target vocabulary. Vocabulary-qualified `ExactTokens` provides compact
  sets/ranges. Exact event values can bind a grammar port directly, with the
  semantics of `Grammar.exact`; arbitrary grammars still cannot bind token ports.
  Empty sets denote the empty language, never epsilon.
- Store prepared assemblies as a bounded DAG with shared compiled definitions
  and distinct instance environments. Reject malformed, excessively deep,
  unreachable or wrong-kind manifests before decoding compiled bodies. Older
  private artifact versions are rejected rather than guessed or upgraded.

### Grammar frontends

- Make native GLRM declarations layout-independent with optional semicolons,
  no required version header, `grammar NAME { ... }` scopes, backtick-escaped
  identifiers, explicit `edge` FA statements, and canonical formatting. Preserve
  `internal t`, maximal munch, ambiguous CFG recognition, regular algebra,
  structural alternative subtraction, and separated-sequence presence semantics.
- Add explicit Unicode/byte strings and regexes, checked useful flags and
  escapes, original-source diagnostics, and regular-terminal `shortest { R }`.
  The braced operator is compositional and replaces the function-call spelling.
  Keep independent ignored-terminal identities and component-local skip policy.
  Regex-internal reluctant quantifiers and nonregular assertions fail explicitly.
- Add a documented Lark recognition profile and an explicit LLM compatibility
  profile. Fix exact/bounded repetition, common imports, Unicode ranges, flags,
  start-rule handling and directive errors. The LLM profile supports exact-ID
  sets/ranges/complements, explicit named-token maps, `@name` grammar requirements,
  isolated `%json` fragments, and regular-body `[lazy]`.
- Do not add numeric-token, named-special or inline-JSON literals to native
  GLRM. Both frontends share the component/compiler machinery; neither accepts
  priorities, captures, substring generation, sampling annotations or rule budgets.

### Correctness and packaging

- Expose only `forced_tokens()` for a safe library-canonical prefix of genuinely
  forced text. Remove `forced()` and `forced_token_ids()` while retaining the
  canonical engine as an implementation detail. Ordinary text uses longest
  admitted spelling and lowest-ID alias selection; exact events retain their IDs,
  and greedy text never crosses an intermediate exact-event opportunity. The
  correctness-first reference may construct full masks. `commit_bytes()` remains
  a separate raw-byte recognition operation, and typed resource failures remain
  errors rather than fabricated ambiguity or completion.
- Correct trailing-unmapped vocabulary-coordinate refinement, productionless
  start coordinates and zero-terminal component ownership, with independent
  byte/event and empty-language regressions.
- Include Python type stubs and `py.typed`, and exclude development interpreter
  caches from distributable wheels. Updated guides describe the canonical API
  and the deliberate native/Lark dialect differences.

- Normalize platform line endings in distribution README metadata checks,
  without accepting actual description drift.
- Add matched core-batch qualification results, portable comparison drivers,
  and explicit remaining performance/scaling limitations in
  `docs/validation/core-batch-2026-10-15.md`.

### Construction efficiency and concurrency

- Share immutable binding snapshots and declaration metadata. Incremental
  instance summaries replace repeated whole-graph discovery during binding and
  closure checks; requirement paths are materialized when requested. Full
  validation remains at artifact trust boundaries.
- Reuse exact-event adapters across prepared links instead of recompiling the
  same event set each time. Cache ownership is limited to the prepared definition;
  no new registry or lookup is added to ordinary runtime masking.
- Release Python's GIL during substantial native binding and requirement work.
  Independent concurrent edits use cloned handles; overlapping access to the
  same mutating handle reports a borrow error rather than losing updates.
- Respect caller-owned Rayon pools during compilation and composition, avoiding
  redirection of independent jobs into a capped or serial helper pool. Keep the
  documented single-build defaults outside a caller-owned execution context.

## 0.2.0 — 2026-10-10

### Public API

- Rust and Python share the `Grammar`, `UnlinkedConstraint`, `Constraint`, and
  `ConstraintState` lifecycle. Immutable bindings support source grammars,
  reusable compiled children, and vocabulary-qualified exact tokens.
- `FastBuild` / `FAST_BUILD` selects ordinary Dynamic/O1; `Balanced` / `BALANCED`
  selects native O2; `FastRuntime` / `FAST_RUNTIME` selects Static; `Auto` / `AUTO`
  retains the existing default. Every mode returns the same public constraint
  and state types. Parser backend selectors and data-only parser providers remain
  unstable tooling under Rust's `internal-api` feature and Python's `_internal`.
- Public persistence supports compiled constraints and open pre-link artifacts.
  Python uses `Constraint.save(*, external_vocab=False)`; Rust uses
  `save_without_vocab()` for external-vocabulary saves. Loading an external
  artifact validates the exact vocabulary identity.
- Boundary queries are selected through Rust `BuildOptions.boundary_trigger` or
  Python's `boundary_trigger` keyword. Exact boundary triggers are unsupported
  by retained-LR Dynamic and return an error. Pre-link artifacts retain requests
  until final link, whose explicit options can override the root request.
- Python exposes exact state snapshots with `ConstraintState.clone()`.
- Remove the public `is_terminated()` accessor. Stop at the first complete match
  with `is_accepting()`, or continue until a configured end-token ID is sampled
  and committed. An allowed end-token commit empties the next mask, preserves
  acceptance, and rejects further commits.

### Correctness and implementation

- Retained-LR Dynamic builds executable actions for compressed direct-regular
  languages. Static declines terminal-run stabilization proofs based on
  admission-only compact tables. Valid whole-word Lark tokens remain maskable
  in both paths, including vocabularies containing only that token.
- Native O2 and Static parser representations execute without retained LR
  action/goto tables. Retained-LR artifacts stay LR and native artifacts stay
  native when loaded, independently of the compilation environment.
- Dynamic masking shares correlated lexer/parser recognizer states during a
  vocabulary-trie walk. Compiler, boundary linking, exact bounded-terminal
  synthesis, automaton minimization, and runtime storage have been improved.
  Exact recognition, token masks, commit behavior, and completion remain the
  correctness contract.
- Serialization retains exact tokenizer transitions and liveness metadata,
  bounds decompression, and preserves packed runtime data. Constraints prepare
  runtime caches during compilation/loading rather than hiding that work in
  the first state operation.
- Python uses mimalloc with delayed automatic purging and reset-based purges.
  Pages remain OS-reclaimable; set `MIMALLOC_PURGE_DECOMMITS=1` before import
  when immediate RSS reduction is preferred.

### Compatibility and evidence

- This release changes the Rust and Python APIs from 0.1.1. Use the examples and
  guides at the `v0.2.0` tag; integrations written for the older API must adapt.
  Serialized artifacts are pre-release formats: rebuild old artifacts when the
  current loader rejects them. No cross-release artifact compatibility is promised.
- Python wheels target CPython 3.9–3.13 on manylinux x86_64/aarch64, macOS
  x86_64/arm64, and Windows x86_64. Source installation requires Rust and native
  build tools. Python 3.14 and other platforms are outside this wheel matrix.
- The root Rust crate and Python distribution are 0.2.0. The extracted helper
  crates make their first registry publications at their existing 0.1.1 versions;
  root dependencies pin those exact versions.
- The README's corrected 20 August 2026, official-9,558-schema engineering run
  remains an interim historical benchmark, not a measurement of this release.
  Later reports under `docs/performance/` retain their own source, workload,
  machine, and evidence provenance. Do not combine their timings into an
  unqualified full-corpus or cross-platform performance claim.

## 0.1.1 — 2026-07-19 — runtime, integration, and tail-latency update

### Added

- Grammar-level end-token IDs for JSON Schema, EBNF, Lark, and GLRM constructors. End tokens are exact parser terminals rather than byte spellings or metadata stored on `Vocab`.
- Bounded token-level rollback for speculative decoding, with zero retained history by default.
- Non-mutating proposal validation that returns the longest admissible token prefix.
- Explicit failed-state inspection for recovery after an invalid commit.
- A llama.cpp-oriented vocabulary construction path and expanded integration examples.

### Improved

- Dynamic masking now precompiles and caches exact residual token programs, selects overlays by structural family, and avoids redundant parser simulation and continuation-partition construction.
- Dynamic mask and artifact paths received additional indexing, cache, serialization, and tail-latency work.
- README performance figures, dark-mode assets, runtime-mode documentation, and full-corpus benchmark links were revised.

### Changed

- `Vocab` no longer owns a distinguished EOS field. Consumers pass one or more `end_token_ids` when compiling a constraint; those tokens may also retain ordinary byte semantics if present in the byte vocabulary.
- Dynamic constraint artifacts use a new format version. Older artifacts without Vocab-level EOS metadata are migrated; artifacts that depended on the removed EOS metadata fail explicitly and must be rebuilt.
- Importer-level complex anchored-pattern splitting is available through `GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS=1` but is disabled by default.

### Integration compatibility

- The frozen vLLM backend requires `glrmask >= 0.1.1` for bounded rollback, non-mutating validation, failed-state inspection, and grammar-level end-token support.
- Public `glrmask 0.1.0` remains installable but is not compatible with that backend.

## 0.1.0 — 2026-07-15 — Shingleback initial release

### Highlights

- Public project brand: Shingleback; the Rust crate, PyPI distribution, and Python import remain `glrmask`.
- Vocabulary-specific grammar-constrained decoding for EBNF, Lark, and a documented pragmatic subset of JSON Schema.
- Reusable compiled `Constraint` objects with incremental mask, commit, completion, and forced-prefix operations.
- GLR-based parsing for ambiguous and genuinely context-free grammars, including tokenizations that cross grammar-terminal boundaries.
- Rust and Python APIs for incremental mask, commit, completion, and forced-prefix operations.
- Constraint serialization for compile-once, load-and-run deployments, plus a smaller execution-only runtime crate for serving artifacts.
- A build-only Python wheel workflow covering Python 3.9–3.13 across manylinux x86_64/aarch64, macOS x86_64/arm64, and Windows x86_64.

### Release evidence and caveats

- The bounded v0.1 `make example-slow-all` comparison is documented in [`docs/benchmark-0.1.md`](docs/benchmark-0.1.md), including exact scope, environment, backend versions, methodology, and caveats.
- JSON Schema support is not full specification conformance; see [`docs/json-schema-semantic-deviations.md`](docs/json-schema-semantic-deviations.md).
