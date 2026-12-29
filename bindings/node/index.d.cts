/// <reference lib="esnext.disposable" />
export declare const version: string;

/** Each token ID and its bytes. */
export declare class Vocab implements Disposable {
  private readonly __vocabBrand: void;

  /** Hugging Face tokenizers don't expose token bytes ([#2719](https://github.com/huggingface/tokenizers/issues/2719)). Converting their tokens to bytes is outside GLRMask's scope. */
  constructor(entries: Iterable<readonly [number, Uint8Array]>);

  clone(): Vocab;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** Options for compiling a grammar or module. */
export interface CompileOptions {
  /** Defaults to `MaskStrategy.Auto`. */
  maskStrategy?: MaskStrategy;
  /** Stops the build with a `resource_limit` error when its tables need more than about this many bytes. No limit by default. */
  memoryLimit?: number;
  /** Stops the build with a `resource_limit` error when it runs longer than this many milliseconds. No limit by default. */
  timeLimitMs?: number;
}

/** A grammar, written as source text or built from an expression. */
export declare class Grammar implements Disposable {
  private constructor();
  private readonly __grammarBrand: void;
  /** Parses [GLRM](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/docs/glrm-format.md) source. */
  static fromGlrm(source: string): Grammar;
  /** Parses [Lark](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats) source. */
  static fromLark(source: string): Grammar;
  /** Parses a [JSON Schema](https://github.com/IsaacBreen/glrmask/blob/v1.0.0-rc.5/GUIDE.md#grammar-formats), given as JSON text, a boolean or an object. */
  static fromJsonSchema(schema: string | boolean | object): Grammar;
  /** Builds a grammar from an `Expr`. */
  static fromExpr(expr: Expr): Grammar;
  /** All extern declarations. */
  readonly externs: Externs;


  /** Compiles the grammar into a constraint. */
  compile(vocab: Vocab, options?: CompileOptions): Promise<Constraint>;
  /** Shares the immutable grammar data. */
  clone(): Grammar;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}



/** A value that can be part of an `Expr`. */
export type ExprPart = Grammar | Module | Constraint | Expr | TokenSet;

/** A grammar expression. */
export declare class Expr implements Disposable {
  private constructor();
  private readonly __exprBrand: void;
  /** Matches any one of `parts`. */
  static choice(...parts: ExprPart[]): Expr;
  /** Matches `parts` in order. */
  static sequence(...parts: ExprPart[]): Expr;
  /** Matches `value` exactly. */
  static literal(value: string | Uint8Array): Expr;

  clone(): Expr;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** A range of token IDs from `start` up to, but not including, `end`. */
export interface TokenRange {
  readonly start: number;
  /** The ID just past the range. */
  readonly end: number;
}

/** A set of token IDs. */
export declare class TokenSet implements Disposable {
  private readonly __tokenSetBrand: void;

  /** Throws `RangeError` for an ID of 2^24 or more. */
  constructor(ids: Iterable<number>);
  static fromRanges(ranges: Iterable<TokenRange>): TokenSet;
  equals(other: unknown): boolean;
  toString(): string;

  clone(): TokenSet;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** A partially compiled grammar. */
export declare class Module implements Disposable {
  private readonly __moduleBrand: void;

  /** Creates a module from a grammar, with all its externs unbound, or from an `Expr`. */
  constructor(source: Grammar | Expr);
  /** All extern declarations, including bound externs. */
  readonly externs: Externs;

  /** Binds an extern by name. */
  bind(name: string, value: ExprPart): void;
  /** Compiles as much of the module as possible and ties it to `vocab`. Later `precompile` and `compile` calls must use the same `vocab`. */
  precompile(vocab: Vocab, options?: CompileOptions): Promise<void>;
  /** Finishes compiling the module and returns the constraint. A module that isn't tied to a vocabulary stays untied. */
  compile(vocab: Vocab, options?: CompileOptions): Promise<Constraint>;
  /** Serializes the module, including any precompiled work. */
  save(): Promise<Uint8Array>;
  /** Loads a saved module. A module with compiled work needs the `vocab` it was compiled with. May fail if saved by a different GLRMask version. */
  static load(data: Uint8Array, vocab?: Vocab): Promise<Module>;

  /** Creates a snapshot with independent bindings. */
  clone(): Module;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** A compiled grammar, ready to compute masks. */
export declare class Constraint implements Disposable {
  private constructor();
  private readonly __constraintBrand: void;
  /** Starts a new sequence. */
  start(): ConstraintState;
  /** The mask's length in bits (max token ID plus one). */
  readonly maskBitLength: number;
  /** About how many bytes the constraint takes in memory, without the vocabulary. */
  readonly memorySize: number;

  /** Serializes the constraint. */
  save(): Promise<Uint8Array>;

  /** Loads a saved constraint. May fail if saved by a different GLRMask version. Fails if `vocab` differs from the one it was compiled with. */
  static load(data: Uint8Array, vocab: Vocab): Promise<Constraint>;
  clone(): Constraint;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** The state of one generated sequence. */
export declare class ConstraintState implements Disposable {
  private constructor();
  private readonly __stateBrand: void;

  /** The allowed tokens, as packed uint32 words: token i is bit i % 32 of word Math.floor(i / 32). */
  mask(): Uint32Array;
  /** Like `mask()`, but writes the words into `output`. A longer one is fine: the extra words are set to 0. */
  fillMask(output: Uint32Array): void;
  /** The mask's length in bits (max token ID plus one). */
  readonly maskBitLength: number;
  /** Advances the state by the token. If it isn't allowed, returns `false` and terminates the state. */
  commitToken(id: number): boolean;

  /** Advances the state by the bytes. If they aren't allowed, returns `false` and terminates the state. */
  commitBytes(bytes: Uint8Array): boolean;
  /** The bytes that must come next. */
  forcedBytes(): Uint8Array;
  /** Whether the output so far could end here. */
  isAccepting(): boolean;
  /** Whether nothing more can be committed. */
  isTerminated(): boolean;
  /** Creates an independent state at the same position. */
  clone(): ConstraintState;
  /** Frees the native handle now instead of at garbage collection. */
  dispose(): void;
  [Symbol.dispose](): void;
}

/** How masks are computed. */
export declare const MaskStrategy: Readonly<{
  /** The default. Currently resolves to `FastMasks`. */
  Auto: 'auto';
  /** Faster compilation, slower masks. */
  FastCompile: 'fast_compile';
  /** Faster masks, slower compilation. */
  FastMasks: 'fast_masks';
}>;
export type MaskStrategy = typeof MaskStrategy[keyof typeof MaskStrategy];

/** A read-only mapping of extern names to `Extern`. */
export interface Externs extends ReadonlyMap<string, Extern> {
  /** Only externs that still need bindings. */
  readonly unbound: Externs;
}

/** A named placeholder in a grammar. */
export interface Extern {
  readonly name: string;
  /** More kinds may be added. */
  readonly kind: 'token' | 'grammar';
}

/** What kind of error happened. More kinds may be added. */
export type ErrorKind =
  /** The grammar source (GLRM or Lark) or JSON Schema is malformed. */
  | 'syntax'
  /** An invalid argument, binding or token ID. */
  | 'invalid_input'
  /** An extern is still unbound. */
  | 'unbound_extern'
  /** A valid grammar that GLRMask can't compile, including unsupported JSON Schema features and rules that can never finish. */
  | 'compilation'
  /** A resource limit, such as a size, memory or work budget, was exceeded. */
  | 'resource_limit'
  /** The chosen strategy can't handle this grammar; another strategy may work. */
  | 'strategy_unsupported'
  /** Saved bytes are damaged or from another GLRMask version. */
  | 'serialization'
  /** A compiled artifact or module belongs to another vocabulary. */
  | 'vocab_mismatch'
  /** The supplied output buffer is too small. */
  | 'buffer_too_small'
  /** A bug in GLRMask. */
  | 'internal';
/** An error from GLRMask. */
export declare class GLRMaskError extends Error {
  /** The category of this error. */
  readonly kind: ErrorKind;
  constructor(kind: ErrorKind, message: string, options?: ErrorOptions);
}
