import api = require('@glrmask/node');
async function checkTypes() {
const v = new api.Vocab([[0,Buffer.from('a')],[1,Buffer.from('b')]]);
const mapVocab = new api.Vocab(new Map([[0,Buffer.from("a")]]));
// @ts-expect-error Vocab requires iterable pairs, not a record.
new api.Vocab({0:Buffer.from("a")});
const exact: api.TokenSet = api.TokenSet.fromRanges([{start:0,end:2}]);
const range: api.TokenRange = {start:0,end:2};
const g: api.Grammar = api.Grammar.fromLark('start: "a"');
const trie: api.MaskStrategy = api.MaskStrategy.FastCompile;
let endModule = new api.Module(api.Grammar.fromGlrm('extern grammar VALUE start root nt root = VALUE'));
endModule = endModule.bind('VALUE',api.Expr.sequence(g, new api.TokenSet([99])));
const c = await endModule.compile(v, {maskStrategy: trie});
let direct = new api.Module(api.Grammar.fromGlrm('extern grammar VALUE start root nt root = VALUE'));
direct = direct.bind('VALUE', c);
const s = c.start(); const words: Uint32Array = s.mask(); s.fillMask(words); s.commitToken(0);
const accepted: boolean = s.isAccepting();
const saved: Uint8Array = await c.save(); await api.Constraint.load(saved, v);

// @ts-expect-error Mask words must be unsigned 32-bit values.
s.fillMask(new Int32Array(1));
// @ts-expect-error Mask words must be unsigned 32-bit values.
s.fillMask(new Float32Array(1));
// @ts-expect-error Grammar has no bind method.
g.bind("slot", exact);
// @ts-expect-error Token sets are constructed from an iterable of IDs.
new api.TokenSet('invalid');
// @ts-expect-error Invalid option spelling must not be accepted by declarations.
g.compile(v, {optimisation: 'auto'});
// @ts-expect-error States are obtained from a compiled Constraint, not constructed.
new api.ConstraintState();
s[Symbol.dispose](); c.dispose();
const err = new api.GLRMaskError('syntax', 'bad');
const kind: api.ErrorKind = err.kind;
// @ts-expect-error GLRMaskError uses kind, not code.
void err.code;
void [range, accepted, kind];

let precompiled = new api.Module(g); precompiled = await precompiled.precompile(v, {maskStrategy: api.MaskStrategy.FastMasks});
const precompiledAsync: Promise<api.Module> = precompiled.precompile(v);
// @ts-expect-error Grammar no longer has precompile.
g.precompile(v);
void [precompiled, precompiledAsync];

let module = new api.Module(g);
const expr = api.Expr.sequence(g, module, api.Expr.choice(g));
const entry: api.Extern|undefined = module.externs.get('slot');
module = await module.precompile(v, {maskStrategy: api.MaskStrategy.FastCompile});
const independent: api.Module = module.clone();
const result: api.Constraint = await independent.compile(v, {maskStrategy: api.MaskStrategy.FastCompile});
const savedModule: Uint8Array = await module.save(); await api.Module.load(savedModule, v);
// @ts-expect-error Strings are not valid parts in Expr.choice.
api.Expr.choice('invalid');
// @ts-expect-error Token IDs must be wrapped in TokenSet.
api.Expr.choice(5);
void [entry, result, expr];

// @ts-expect-error Plain token IDs are not valid bind values.
g.bind("slot", 1);
// @ts-expect-error Plain token IDs are not valid bind values.
module.bind("slot", 1);

// @ts-expect-error Removed hard algorithm selector.
g.compile(v, {maskStrategy: 'parser-dwa'});
// @ts-expect-error No tuning object in stable API.
g.compile(v, {maskStrategy: {kind:'token-trie'}});


// @ts-expect-error Removed batch commitment.
s.commitTokens([1]);
// @ts-expect-error Removed record binding.
module.bind({slot:g});
// @ts-expect-error Removed record binding.
g.bind({slot:g});
// @ts-expect-error null is not a mask strategy.
g.compile(v,{maskStrategy:null});

}
void checkTypes;
