import initWasm, {
  WasmVocab,
  WasmTokenSet,
  WasmGrammar,
  WasmExpr,
  WasmExprBuilder,
  WasmModule,
  WasmConstraint,
  WasmState,
  version as wasmVersion,
  takePanicMessage,
} from './pkg/glrmask_wasm.js';

let initPromise = null;
let initialized = false;

export let version = '';

export async function init(moduleOrPath) {
  if (initialized) return initPromise;
  if (!initPromise) {
    initPromise = Promise.resolve(initWasm({ module_or_path: moduleOrPath })).then(
      (res) => {
        initialized = true;
        version = wasmVersion();
        return res;
      },
      (err) => {
        initPromise = null;
        throw err;
      },
    );
  }
  return initPromise;
}

// Set when a GLRMask bug stopped the WebAssembly module; it can't be used again.
let stopped = null;

function requireInit() {
  if (!initialized) {
    throw new Error('GLRMask WebAssembly is not initialized; call await init() before using @glrmask/web/manual');
  }
  if (stopped) {
    throw new GLRMaskError('internal', `GLRMask stopped after an internal error; reload the page or process: ${stopped}`);
  }
}

const key = Symbol('GLRMask owning wasm handle');
const handles = new WeakMap();
const textEncoder = new TextEncoder();
const registry =
  typeof FinalizationRegistry === 'function'
    ? new FinalizationRegistry((wasmHandle) => {
        try {
          wasmHandle.free();
        } catch {
          // Ignore errors during finalization cleanup.
        }
      })
    : null;

export class GLRMaskError extends Error {
  constructor(kind, message, options) {
    super(message, options);
    this.name = 'GLRMaskError';
    this.kind = kind;
  }
}

function normalize(error) {
  if (typeof WebAssembly !== 'undefined' && error instanceof WebAssembly.RuntimeError) {
    // A Rust panic aborts the module: report it as a catchable internal error.
    let panic = null;
    try {
      panic = takePanicMessage();
    } catch {
      // The module may be unusable; keep the trap's own message.
    }
    stopped = panic ?? error.message;
    return new GLRMaskError('internal', stopped, { cause: error });
  }
  const match = error instanceof Error && /^glrmask:([a-z_]+): ([\s\S]*)$/.exec(error.message);
  return match ? new GLRMaskError(match[1], match[2].replaceAll('MaskStrategy::FAST_COMPILE', 'MaskStrategy.FastCompile'), { cause: error }) : error;
}

function invoke(fn) {
  requireInit();
  try {
    return fn();
  } catch (error) {
    throw normalize(error);
  }
}

async function invokeAsync(fn) {
  requireInit();
  try {
    return await fn();
  } catch (error) {
    throw normalize(error);
  }
}

function handle(value, Type) {
  if (!(value instanceof Type)) {
    throw new TypeError(`Expected a ${Type.name}`);
  }
  if (!handles.has(value)) throw new GLRMaskError('invalid_input', 'object has been disposed');
  return handles.get(value);
}

function wrap(Type, value) {
  return new Type(key, value);
}

function string(value, name = 'source') {
  if (typeof value !== 'string') throw new TypeError(`${name} must be a string`);
  return value;
}

const MAX_TOKEN_ID = 0xffffff;

function tokenId(value) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value > MAX_TOKEN_ID) {
    throw new RangeError('Token IDs must be integers in the supported range');
  }
  return value;
}

function iterable(value, name) {
  if (value == null || typeof value[Symbol.iterator] !== 'function') {
    throw new TypeError(`${name} must be iterable`);
  }
  return Array.from(value);
}

function ids(value) {
  return iterable(value, 'token IDs').map(tokenId);
}

function bytes(value) {
  if (!(value instanceof Uint8Array)) throw new TypeError('Expected a Uint8Array');
  return value;
}

function checkedOptions(value, allowed) {
  if (value === undefined) return {};
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError('Options must be an object');
  }
  for (const name of Object.keys(value)) {
    if (!allowed.includes(name)) throw new TypeError(`Unknown option: ${name}`);
  }
  return value;
}

export const MaskStrategy = Object.freeze({
  Auto: 'auto',
  FastCompile: 'fast_compile',
  FastMasks: 'fast_masks',
});

function parseStrategy(value, field) {
  if (value === undefined || value === 'auto') return 0;
  if (value === 'fast_compile') return 1;
  if (value === 'fast_masks') return 2;
  throw new TypeError(field + " must be 'auto', 'fast_compile' or 'fast_masks'");
}

function parseExternsFlat(flat) {
  const items = [];
  for (let i = 0; i + 1 < flat.length; i += 2) {
    items.push(Object.freeze({ name: flat[i], kind: flat[i + 1] }));
  }
  return items;
}

class ExternsMap {
  #map;
  #unbound;
  constructor(items, unbound) {
    this.#map = new Map(items.map((item) => [item.name, item]));
    this.#unbound = unbound;
    Object.freeze(this);
  }
  get(name) { return this.#map.get(name); }
  has(name) { return this.#map.has(name); }
  get size() { return this.#map.size; }
  keys() { return this.#map.keys(); }
  values() { return this.#map.values(); }
  entries() { return this.#map.entries(); }
  [Symbol.iterator]() { return this.#map.entries(); }
  forEach(callback, thisArg) { this.#map.forEach((v, k) => callback.call(thisArg, v, k, this)); }
  get unbound() { return this.#unbound ?? this; }
}

function formatExterns(rawFlat, rawUnboundFlat) {
  const items = parseExternsFlat(rawFlat);
  const unbound = rawUnboundFlat === null ? null : new ExternsMap(parseExternsFlat(rawUnboundFlat), null);
  return new ExternsMap(items, unbound);
}

class Owned {
  constructor(secret, value) {
    if (secret !== key) throw new TypeError('Create this object through its documented factory');
    handles.set(this, value);
    if (registry) registry.register(this, value, this);
  }
  dispose() {
    invoke(() => {
      const h = handles.get(this);
      if (h) {
        if (registry) registry.unregister(this);
        handles.delete(this);
        h.free();
      }
    });
  }
  [Symbol.dispose]() { this.dispose(); }
}

export class Vocab extends Owned {
  constructor(entries) {
    if (entries === key) { super(key, arguments[1]); return; }
    const input = iterable(entries, 'vocabulary entries');
    const tokenIds = new Uint32Array(input.length);
    const lengths = new Uint32Array(input.length);
    let totalBytes = 0;
    const chunks = [];
    for (let i = 0; i < input.length; i++) {
      const entry = input[i];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError('Each vocabulary entry must be [id, Uint8Array]');
      }
      tokenIds[i] = tokenId(entry[0]);
      const b = bytes(entry[1]);
      lengths[i] = b.length;
      totalBytes += b.length;
      chunks.push(b);
    }
    const flatBytes = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      flatBytes.set(chunk, offset);
      offset += chunk.length;
    }
    super(key, invoke(() => WasmVocab.fromFlat(tokenIds, flatBytes, lengths)));
  }
  clone() { return wrap(Vocab, invoke(() => handle(this, Vocab).clone())); }
}

export class TokenSet extends Owned {
  constructor(values) {
    if (values === key) { super(key, arguments[1]); return; }
    const parsed = new Float64Array(ids(values));
    super(key, invoke(() => WasmTokenSet.fromIds(parsed)));
  }
  static fromRanges(values) {
    const ranges = iterable(values, 'token ranges');
    const starts = new Float64Array(ranges.length);
    const ends = new Float64Array(ranges.length);
    for (let i = 0; i < ranges.length; i++) {
      const r = ranges[i];
      if (r === null || typeof r !== 'object') throw new TypeError('A token range must have start and end');
      const { start, end } = r;
      if (![start, end].every((v) => Number.isInteger(v) && v >= 0 && v <= MAX_TOKEN_ID + 1)) {
        throw new RangeError('Invalid half-open token range');
      }
      if (start > end) throw new GLRMaskError('invalid_input', 'range start exceeds end');
      starts[i] = start;
      ends[i] = end;
    }
    return wrap(TokenSet, invoke(() => WasmTokenSet.fromRanges(starts, ends)));
  }
  clone() { return wrap(TokenSet, invoke(() => handle(this, TokenSet).clone())); }
  equals(other) {
    if (!(other instanceof TokenSet) || !handles.has(other)) return false;
    return invoke(() => handle(this, TokenSet).equals(handle(other, TokenSet)));
  }
  toString() { return invoke(() => handle(this, TokenSet).toString()); }
}

function compileSettings(options) {
  const o = checkedOptions(options, ['maskStrategy']);
  return {
    mode: parseStrategy(o.maskStrategy, 'maskStrategy'),
  };
}

export class Grammar extends Owned {
  static fromGlrm(source) {
    return wrap(Grammar, invoke(() => WasmGrammar.fromSource('glrm', string(source))));
  }
  static fromJsonSchema(schema) {
    if (
      typeof schema !== 'string' &&
      typeof schema !== 'boolean' &&
      (schema === null || typeof schema !== 'object' || Array.isArray(schema))
    ) {
      throw new TypeError('JSON Schema must be a string, boolean or object');
    }
    const source = typeof schema === 'string' ? schema : JSON.stringify(schema);
    return wrap(Grammar, invoke(() => WasmGrammar.fromSource('json_schema', string(source, 'JSON Schema'))));
  }
  static fromLark(source) {
    return wrap(Grammar, invoke(() => WasmGrammar.fromSource('lark', string(source))));
  }
  static fromExpr(value) {
    return wrap(Grammar, invoke(() => WasmGrammar.fromExpr(handle(value, Expr))));
  }
  get externs() {
    const target = handle(this, Grammar);
    const rawAll = invoke(() => target.externs());
    return formatExterns(rawAll, invoke(() => target.unboundExterns()));
  }
  clone() { return wrap(Grammar, invoke(() => handle(this, Grammar).clone())); }
  async compile(vocab, options) {
    const s = compileSettings(options);
    return wrap(Constraint, await invokeAsync(() => handle(this, Grammar).compile(handle(vocab, Vocab), s.mode)));
  }
}

export class Expr extends Owned {
  static _make(values, finishMethod) {
    requireInit();
    const builder = new WasmExprBuilder();
    const temp = [];
    let consumed = false;
    try {
      for (const value of values) {
        if (typeof value === 'string') {
          throw new TypeError('plain strings are not Expr parts; wrap them in a literal expression');
        }
        const e = invoke(() => {
          if (value instanceof Grammar) return WasmExpr.fromGrammar(handle(value, Grammar));
          if (value instanceof Module) return WasmExpr.fromModule(handle(value, Module));
          if (value instanceof Constraint) return WasmExpr.fromConstraint(handle(value, Constraint));
          if (value instanceof Expr) return handle(value, Expr).clone();
          if (value instanceof TokenSet) return WasmExpr.fromTokenSet(handle(value, TokenSet));
          throw new TypeError('Expr parts must be a Grammar, Module, Constraint, Expr or TokenSet');
        });
        temp.push(e);
        builder.push(e);
      }
      consumed = true;
      return wrap(Expr, invoke(() => builder[finishMethod]()));
    } finally {
      for (const part of temp) part.free();
      if (!consumed) builder.free();
    }
  }
  static choice(...parts) { return Expr._make(parts, 'finishChoice'); }
  static sequence(...parts) { return Expr._make(parts, 'finishSequence'); }
  static literal(stringOrBytes) {
    const buf = typeof stringOrBytes === 'string' ? textEncoder.encode(stringOrBytes) : bytes(stringOrBytes);
    return wrap(Expr, invoke(() => WasmExpr.literal(buf)));
  }
  clone() { return wrap(Expr, invoke(() => handle(this, Expr).clone())); }
}

export class Module extends Owned {
  constructor(value, nativeHandle) {
    if (value === key) { super(key, nativeHandle); return; }
    if (!(value instanceof Grammar || value instanceof Expr)) throw new TypeError('Module expects a Grammar or an Expr');
    super(key, invoke(() => value instanceof Expr
      ? WasmModule.fromExpr(handle(value, Expr))
      : WasmModule.fromGrammar(handle(value, Grammar))));
  }
  clone() { return wrap(Module, invoke(() => handle(this, Module).clone())); }
  bind(name, value) {
    string(name, 'binding name');
    if (name.includes('::')) {
      throw new GLRMaskError('invalid_input', `there is no extern named ${JSON.stringify(name)}`);
    }
    return wrap(Module, invoke(() => {
      const target = handle(this, Module);
      if (value instanceof Grammar) return target.bindGrammar(name, handle(value, Grammar));
      else if (value instanceof Module) {
        if (value.externs.unbound.size > 0) {
          const names = Array.from(value.externs.unbound.keys()).map((n) => `"${n}"`).join(', ');
          throw new GLRMaskError('invalid_input', `cannot bind "${name}": the value has unbound externs [${names}]`);
        }
        return target.bindModule(name, handle(value, Module));
      } else if (value instanceof Constraint) return target.bindConstraint(name, handle(value, Constraint));
      else if (value instanceof Expr) return target.bindExpr(name, handle(value, Expr));
      else if (value instanceof TokenSet) return target.bindTokens(name, handle(value, TokenSet));
      else throw new TypeError('Module.bind requires a Grammar, Module, Constraint, Expr, or TokenSet');
    }));
  }
  get externs() {
    const target = handle(this, Module);
    const rawAll = invoke(() => target.externs());
    return formatExterns(rawAll, invoke(() => target.unboundExterns()));
  }
  async precompile(vocab, options) {
    const s = compileSettings(options);
    return wrap(Module, await invokeAsync(() => handle(this, Module).precompile(handle(vocab, Vocab), s.mode)));
  }
  async compile(vocab, options) {
    const s = compileSettings(options);
    return wrap(Constraint, await invokeAsync(() => handle(this, Module).compile(handle(vocab, Vocab), s.mode)));
  }
  async save() { return invokeAsync(() => handle(this, Module).save()); }
  static async load(data, vocab) {
    bytes(data);
    return wrap(Module, await invokeAsync(() => vocab === undefined
      ? WasmModule.load(data)
      : WasmModule.loadFor(data, handle(vocab, Vocab))));
  }
}

export class Constraint extends Owned {
  get maskBitLength() { return invoke(() => handle(this, Constraint).maskBitLen); }
  clone() { return wrap(Constraint, invoke(() => handle(this, Constraint).clone())); }
  start() { return wrap(ConstraintState, invoke(() => handle(this, Constraint).start())); }
  async save() { return invokeAsync(() => handle(this, Constraint).save()); }
  static async load(data, vocab) {
    bytes(data);
    return wrap(Constraint, await invokeAsync(() => WasmConstraint.load(data, handle(vocab, Vocab))));
  }
}

export class ConstraintState extends Owned {
  get maskBitLength() { return invoke(() => handle(this, ConstraintState).maskBitLen); }
  clone() { return wrap(ConstraintState, invoke(() => handle(this, ConstraintState).clone())); }
  mask() { return invoke(() => handle(this, ConstraintState).mask()); }
  fillMask(output) {
    if (!(output instanceof Uint32Array)) {
      throw new TypeError('fillMask needs a Uint32Array; for an Int32Array pass new Uint32Array(a.buffer, a.byteOffset, a.length)');
    }
    invoke(() => handle(this, ConstraintState).fillMask(output));
  }
  commitToken(id) {
    if (typeof id !== 'number') throw new TypeError('Token IDs must be numbers');
    if (!Number.isInteger(id) || id < 0 || id > 0xffffffff) {
      throw new RangeError('Token ID is outside the u32 range');
    }
    return invoke(() => handle(this, ConstraintState).commitToken(id));
  }
  commitBytes(data) {
    bytes(data);
    return invoke(() => handle(this, ConstraintState).commitBytes(data));
  }
  isAccepting() { return invoke(() => handle(this, ConstraintState).isAccepting()); }
  isTerminated() { return invoke(() => handle(this, ConstraintState).isTerminated()); }
  forcedBytes() { return invoke(() => handle(this, ConstraintState).forcedBytes()); }
}
