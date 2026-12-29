'use strict';
const {types, inspect} = require('node:util');
const native = require('./loader.cjs');
const key = Symbol('GLRMask owning native handle');
const handles = new WeakMap();

class GLRMaskError extends Error {
  constructor(kind, message, options) { super(message, options); this.name = 'GLRMaskError'; this.kind = kind; }
}
function normalize(error) {
  const match = error instanceof Error && /^GLRMASK_ERROR:([a-z_]+): ([\s\S]*)$/.exec(error.message);
  if (!match) return error;
  const message = match[2]
    .replaceAll('MaskStrategy::FAST_COMPILE', 'MaskStrategy.FastCompile')
    .replace(/the build reached memory_limit/, 'the build reached memoryLimit')
    .replace(/the build reached time_limit/, 'the build reached timeLimitMs');
  return new GLRMaskError(match[1], message, {cause: error});
}
function invoke(fn) { try { return fn(); } catch (error) { throw normalize(error); } }
async function invokeAsync(fn) {
  try { return await fn(); } catch (error) { throw normalize(error); }
}
function handle(value, Type) {
  if (!(value instanceof Type) || !handles.has(value)) throw new TypeError(`Expected a ${Type.name}`);
  return handles.get(value);
}
function wrap(Type, value) { return new Type(key, value); }
function string(value, name = 'source') {
  if (typeof value !== 'string') throw new TypeError(`${name} must be a string`);
  return value;
}
// The largest token ID GLRMask accepts, 2 ** 24 - 1, as in every language.
const MAX_TOKEN_ID = 0xffffff;
function tokenId(value) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value > MAX_TOKEN_ID) {
    throw new RangeError("Token IDs must be integers in the supported range");
  }
  return value;
}
function iterable(value, name) {
  if (value == null || typeof value[Symbol.iterator] !== 'function') throw new TypeError(`${name} must be iterable`);
  return Array.from(value);
}
function ids(value) { return iterable(value, 'token IDs').map(tokenId); }
function bytes(value) {
  if (!types.isUint8Array(value)) throw new TypeError('Expected a Uint8Array or Buffer');
  return value;
}
function checkedOptions(value, allowed) {
  if (value === undefined) return {};
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new TypeError('Options must be an object');
  for (const name of Object.keys(value)) if (!allowed.includes(name)) throw new TypeError(`Unknown option: ${name}`);
  return value;
}

const MaskStrategy = Object.freeze({
  Auto: 'auto', FastCompile: 'fast_compile', FastMasks: 'fast_masks',
});
function parseStrategy(value, field) {
  if (value === undefined || value === 'auto') return 0;
  if (value === 'fast_compile') return 1;
  if (value === 'fast_masks') return 2;
  throw new TypeError(field + " must be 'auto', 'fast_compile' or 'fast_masks'");
}

class ExternsMap {
  #map;
  #unbound;
  constructor(items, unbound) {
    this.#map = new Map(items.map(item => [item.name, item]));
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
  [inspect.custom](depth, options) {
    return `Externs(${inspect(this.#map, {...options, depth: depth - 1})}, unbound=${inspect([...this.unbound.keys()], options)})`;
  }
}

function formatExterns(raw, rawUnbound) {
  const items = raw.map(e => Object.freeze({name: e.name, kind: e.kind}));
  return new ExternsMap(items, rawUnbound === null ? null : formatExterns(rawUnbound, null));
}

class Owned {
  constructor(secret, value) {
    if (secret !== key) throw new TypeError('Create this object through its documented factory');
    handles.set(this, value);
  }
  dispose() { invoke(() => handles.get(this).dispose()); }
  [Symbol.dispose]() { this.dispose(); }
}

class Vocab extends Owned {
  constructor(entries) {
    if (entries === key) { super(key, arguments[1]); return; }
    const input = iterable(entries, 'vocabulary entries');
    const tokenIds = [], tokenBytes = [];
    for (const entry of input) {
      if (!Array.isArray(entry) || entry.length !== 2) throw new TypeError('Each vocabulary entry must be [id, Uint8Array]');
      tokenIds.push(tokenId(entry[0])); tokenBytes.push(bytes(entry[1]));
    }
    super(key, invoke(() => native.NativeVocab.fromEntries(tokenIds, tokenBytes)));
  }
  clone() { return wrap(Vocab, invoke(() => handle(this, Vocab).clone())); }
}

class TokenSet extends Owned {
  constructor(values) {
    if (values === key) { super(key, arguments[1]); return; }
    super(key, invoke(() => native.NativeTokenSet.fromIds(ids(values))));
  }
  static fromRanges(values) {
    const ranges = iterable(values, 'token ranges').map(r => {
      if (r === null || typeof r !== 'object') throw new TypeError('A token range must have start and end');
      const {start, end} = r;
      if (![start,end].every(v => Number.isInteger(v) && v >= 0 && v <= MAX_TOKEN_ID + 1)) throw new RangeError('Invalid half-open token range');
      if (start > end) throw new GLRMaskError('invalid_input','range start exceeds end');
      return {start, end};
    });
    return wrap(TokenSet, invoke(() => native.NativeTokenSet.fromRanges(ranges)));
  }
  clone() { return wrap(TokenSet, invoke(() => handle(this, TokenSet).clone())); }
  equals(other) {
    if (!(other instanceof TokenSet) || !handles.has(other)) return false;
    return invoke(() => handle(this, TokenSet).equals(handle(other, TokenSet)));
  }
  toString() { return invoke(() => handle(this, TokenSet).toString()); }
  [inspect.custom]() { return this.toString(); }
}

class Grammar extends Owned {
  static fromGlrm(source) { return wrap(Grammar, invoke(() => native.NativeGrammar.fromSource('glrm', string(source)))); }
  static fromJsonSchema(schema) {
    if (typeof schema !== 'string' && typeof schema !== 'boolean' && (schema === null || typeof schema !== 'object' || Array.isArray(schema))) throw new TypeError('JSON Schema must be a string, boolean or object');
    const source = typeof schema === 'string' ? schema : JSON.stringify(schema);
    return wrap(Grammar, invoke(() => native.NativeGrammar.fromSource('json_schema', string(source, 'JSON Schema'))));
  }
  static fromLark(source) {
    return wrap(Grammar, invoke(() => native.NativeGrammar.fromSource('lark', string(source))));
  }
  get externs() {
    const target = handle(this, Grammar);
    const rawAll = invoke(() => target.externs());
    return formatExterns(rawAll, invoke(() => target.unboundExterns()));
  }
  clone() { return wrap(Grammar, invoke(() => handle(this, Grammar).clone())); }
  static fromExpr(value) {
    return wrap(Grammar, invoke(() => native.NativeGrammar.fromExpr(handle(value, Expr))));
  }
  async compile(vocab, options) {
    const s = compileSettings(options);
    const mod = new Module(this);
    try {
      return wrap(Constraint, await invokeAsync(() => handle(mod, Module).compile(handle(vocab, Vocab), ...s)));
    } finally {
      mod.dispose();
    }
  }
}

function compileSettings(options) {
  const o = checkedOptions(options, ['maskStrategy', 'memoryLimit', 'timeLimitMs']);
  return [parseStrategy(o.maskStrategy, 'maskStrategy'), parseLimit(o, 'memoryLimit'), parseLimit(o, 'timeLimitMs')];
}

function parseLimit(options, name) {
  const value = options[name];
  if (value === undefined) return undefined;
  if (typeof value !== 'number') throw new TypeError(`${name} must be a number`);
  if (value > 0) return value;
  throw new GLRMaskError('invalid_input', `${name} must be more than zero`);
}

class Expr extends Owned {
  static _make(values, operator) {
    const parts = [];
    try {
      for (const value of values) {
        if (typeof value === 'string') {
          throw new TypeError('plain strings are not Expr parts; wrap them in a literal expression');
        }
        parts.push(invoke(() => {
          if (value instanceof Grammar) return native.NativeExpr.fromGrammar(handle(value, Grammar));
          if (value instanceof Module) return native.NativeExpr.fromModule(handle(value, Module));
          if (value instanceof Constraint) return native.NativeExpr.fromConstraint(handle(value, Constraint));
          if (value instanceof Expr) return handle(value, Expr).clone();
          if (value instanceof TokenSet) return native.NativeExpr.fromTokenSet(handle(value, TokenSet));
          throw new TypeError('Expr parts must be a Grammar, Module, Constraint, Expr or TokenSet');
        }));
      }
      return wrap(Expr, invoke(() => native.NativeExpr[operator](parts)));
    } finally {
      for (const part of parts) part.dispose();
    }
  }
  static choice(...parts) {
    return Expr._make(parts, 'choice');
  }
  static sequence(...parts) {
    return Expr._make(parts, 'sequence');
  }
  static literal(stringOrBytes) {
    let buf;
    if (typeof stringOrBytes === 'string') {
      buf = Buffer.from(stringOrBytes, 'utf8');
    } else {
      buf = bytes(stringOrBytes);
    }
    return wrap(Expr, invoke(() => native.NativeExpr.literal(buf)));
  }
  clone() { return wrap(Expr, invoke(() => handle(this, Expr).clone())); }
}

class Module extends Owned {
  constructor(value, nativeHandle) {
    if (value === key) { super(key, nativeHandle); return; }
    if (!(value instanceof Grammar || value instanceof Expr)) throw new TypeError('Module expects a Grammar or an Expr');
    super(key, invoke(() => value instanceof Expr
      ? native.NativeModule.fromExpr(handle(value, Expr))
      : native.NativeModule.fromGrammar(handle(value, Grammar))));
  }

  clone() { return wrap(Module, invoke(() => handle(this, Module).clone())); }

  bind(name, value) {
    string(name, 'binding name');
    if (name.includes('::')) throw new GLRMaskError('invalid_input', `there is no extern named ${JSON.stringify(name)}`);
    invoke(() => {
      const target = handle(this, Module);
      if (value instanceof Grammar) target.bindGrammar(name, handle(value, Grammar));
      else if (value instanceof Module) {
        if (value.externs.unbound.size > 0) {
          const names = Array.from(value.externs.unbound.keys()).map(n => `"${n}"`).join(', ');
          throw new GLRMaskError('invalid_input', `cannot bind "${name}": the value has unbound externs [${names}]`);
        }
        target.bindModule(name, handle(value, Module));
      }
      else if (value instanceof Constraint) target.bindConstraint(name, handle(value, Constraint));
      else if (value instanceof Expr) target.bindExpr(name, handle(value, Expr));
      else if (value instanceof TokenSet) target.bindTokens(name, handle(value, TokenSet));
      else throw new TypeError('Module.bind requires a Grammar, Module, Constraint, Expr, or TokenSet');
    });
  }


  get externs() {
    const target = handle(this, Module);
    const rawAll = invoke(() => target.externs());
    return formatExterns(rawAll, invoke(() => target.unboundExterns()));
  }

  async precompile(vocab, options) {
    const s = compileSettings(options);
    await invokeAsync(() => handle(this, Module).precompile(handle(vocab, Vocab), ...s));
  }

  async compile(vocab, options) {
    const s = compileSettings(options);
    return wrap(Constraint, await invokeAsync(() => handle(this, Module).compile(handle(vocab, Vocab), ...s)));
  }

  async save() { return invokeAsync(() => handle(this, Module).save()); }

  static async load(data, vocab) {
    bytes(data);
    return wrap(Module, await invokeAsync(() => vocab === undefined
      ? native.loadModule(data)
      : native.loadModuleFor(data, handle(vocab, Vocab))));
  }
}

class Constraint extends Owned {
  [inspect.custom]() { return `<glrmask.Constraint mask_bit_len=${this.maskBitLength}>`; }
  get maskBitLength() { return invoke(() => handle(this, Constraint).maskBitLen); }
  get memorySize() { return invoke(() => handle(this, Constraint).memorySize); }
  clone() { return wrap(Constraint, invoke(() => handle(this, Constraint).clone())); }
  start() { return wrap(ConstraintState, invoke(() => handle(this, Constraint).start())); }
  async save() { return invokeAsync(() => handle(this, Constraint).save()); }
  static async load(data, vocab) {
    bytes(data); const copy = Uint8Array.from(data);
    return wrap(Constraint, await invokeAsync(() => native.loadConstraint(copy, handle(vocab, Vocab))));
  }
}

class ConstraintState extends Owned {
  [inspect.custom]() { return `<glrmask.ConstraintState accepting=${this.isAccepting()} terminated=${this.isTerminated()}>`; }
  get maskBitLength() { return invoke(() => handle(this, ConstraintState).maskBitLen); }
  clone() { return wrap(ConstraintState, invoke(() => handle(this, ConstraintState).clone())); }
  mask() {
    return invoke(() => {
      const state = handle(this, ConstraintState);
      const words = new Uint32Array(Math.ceil(state.maskBitLen / 32));
      state.fillMask(words);
      return words;
    });
  }
  fillMask(output) {
    if (!types.isUint32Array(output)) throw new TypeError('fillMask needs a Uint32Array; for an Int32Array pass new Uint32Array(a.buffer, a.byteOffset, a.length)');
    invoke(() => handle(this, ConstraintState).fillMask(output));
  }
  commitToken(id) {
    if (typeof id !== 'number') throw new TypeError('Token IDs must be numbers');
    if (!Number.isInteger(id) || id < 0 || id > 0xffffffff) throw new RangeError('Token ID is outside the u32 range');
    return invoke(() => handle(this, ConstraintState).commitToken(id));
  }
  commitBytes(data) { bytes(data); return invoke(() => handle(this, ConstraintState).commitBytes(data)); }
  isAccepting() { return invoke(() => handle(this, ConstraintState).isAccepting()); }
  isTerminated() { return invoke(() => handle(this, ConstraintState).isTerminated()); }
  forcedBytes() {
    return invoke(() => new Uint8Array(handle(this, ConstraintState).forcedBytes()));
  }
}

module.exports = Object.freeze({
  Vocab, TokenSet, Grammar, Module, Expr, Constraint, ConstraintState,
  MaskStrategy, GLRMaskError, version: native.version(),
});
