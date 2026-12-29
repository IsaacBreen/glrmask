'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {types}=require('node:util');
const {Vocab,TokenSet,Grammar,Module,Expr,Constraint,ConstraintState,MaskStrategy,GLRMaskError,version}=require('../index.cjs');
const raw=require('../loader.cjs');
const strategies=[
  {label:'auto',options:{maskStrategy:MaskStrategy.Auto}},
  {label:'fast_compile',options:{maskStrategy:MaskStrategy.FastCompile}},
  {label:'fast_masks',options:{maskStrategy:MaskStrategy.FastMasks}},
];
const b=s=>Buffer.from(s);
const vocab=()=>new Vocab([[0,b('a')],[1,b('b')],[31,b('ab')],[32,b('a')],[65,b('z')]]);
const simple=()=>Grammar.fromLark('start: "a" "b"');
const allowed=(m,id)=>(m[Math.floor(id/32)] & (1<<(id%32)))!==0;
const closed=fn=>assert.throws(fn,e=>e instanceof GLRMaskError && e.kind==='invalid_input');

for(const {label:maskStrategy,options} of strategies) {
  test(`${maskStrategy}: packed masks, sparse IDs, aliases, forcing, clone and owner disposal`,async()=>{
    const v=vocab(),g=simple(),c=(await g.compile(v,{...options})),s=c.start();
    assert.equal(version,require('../package.json').version);assert.equal(c.maskBitLength,66);assert.equal(s.maskBitLength,66);
    const initial=s.mask();assert.ok(types.isUint32Array(initial));
    assert.ok(allowed(initial,0));assert.ok(allowed(initial,31));assert.ok(allowed(initial,32));
    assert.ok(!allowed(initial,1));assert.ok(!allowed(initial,65));
    const backing=new Uint32Array(7).fill(123),view=backing.subarray(1,6);
    assert.equal(s.fillMask(view),undefined);assert.deepEqual(view.slice(0,3),initial);
    assert.deepEqual(Array.from(backing),[123,...initial,0,0,123]);
    const backingSigned = new Int32Array(7).fill(123);
    const signed = backingSigned.subarray(1,6);
    assert.throws(()=>s.fillMask(signed), {name:'TypeError',message:'fillMask needs a Uint32Array; for an Int32Array pass new Uint32Array(a.buffer, a.byteOffset, a.length)'});
    const unsigned = new Uint32Array(signed.buffer,signed.byteOffset,signed.length);
    s.fillMask(unsigned);
    assert.deepEqual(unsigned, new Uint32Array([...initial,0,0]));
    assert.ok(signed[0] < 0);
    assert.equal(backingSigned[0],123); assert.equal(backingSigned[6],123);
    assert.equal(require("node:util").inspect(c), "<glrmask.Constraint mask_bit_len=66>");
    assert.equal(require("node:util").inspect(s), "<glrmask.ConstraintState accepting=false terminated=false>");
    const short=new Uint32Array([123]);
    assert.throws(()=>s.fillMask(short),e=>e.kind==='buffer_too_small');assert.equal(short[0],123);
    const copy=s.clone();c.dispose();g.dispose();v.dispose();closed(()=>c.start());
    assert.ok(s.commitToken(31));assert.ok(s.isAccepting());assert.ok(!copy.isAccepting());
    assert.ok(copy.commitToken(0));const before=copy.mask();assert.deepEqual(copy.forcedBytes(),new Uint8Array([98]));assert.deepEqual(copy.mask(),before);assert.ok(!copy.isAccepting());
    assert.ok(copy.commitToken(1));assert.ok(copy.isAccepting());
    s.dispose();s.dispose();closed(()=>s.mask());closed(()=>s.commitToken(0));
    copy[Symbol.dispose]();closed(()=>copy.isAccepting());
  });
  test(`${maskStrategy}: raw bytes, partial UTF-8 and exact-only events`,async()=>{
    const v=new Vocab([[0,Buffer.from([0xc3])],[1,Buffer.from([0xa9])],[31,b('é')],[32,b('é')],[40,Buffer.from([0,255])]],);
    const c=(await Grammar.fromLark('start: "é"').compile(v,{...options})),s=c.start();
    assert.ok(allowed(s.mask(),0));assert.ok(allowed(s.mask(),31));assert.ok(s.commitBytes(Buffer.from([0xc3])));
    assert.ok(!s.isAccepting());assert.ok(allowed(s.mask(),1));assert.ok(s.commitBytes(Buffer.from([0xa9])));assert.ok(s.isAccepting());
    const host=Grammar.fromGlrm('glrm 1; start root; extern token T; nt root = T;');
    for(const id of [31,40,99]) {
      const m=new Module(host);
      m.bind('T',new TokenSet([id]));
      const e=(await m.compile(v,{...options})).start();
      assert.ok(allowed(e.mask(),id));assert.ok(!allowed(e.mask(),32));assert.ok(e.commitToken(id));assert.ok(e.isAccepting());
    }
  });
  test(`${maskStrategy}: end-token policy is separate from acceptance`,async()=>{
    const v=new Vocab([[0,b('a')]]);
    const m=new Module(Grammar.fromGlrm('extern grammar VALUE start root nt root = VALUE'));
    m.bind('VALUE',Expr.sequence(Grammar.fromLark('start: "a"'),new TokenSet([99])));
    const s=(await m.compile(v,{...options})).start();
    assert.ok(!allowed(s.mask(),99));assert.ok(s.commitToken(0));assert.ok(!s.isAccepting());assert.ok(allowed(s.mask(),99));
    assert.ok(s.commitToken(99));assert.ok(s.isAccepting());assert.ok(s.mask().every(w=>w===0));
    assert.ok(s.clone().isAccepting());assert.equal(s.commitToken(99),false);
  });
  test(`${maskStrategy}: asynchronous persistence`,async()=>{
    const v=vocab(),c=await simple().compile(v,{...options});
    const expected=c.start().mask();
    const bytes=await c.save();assert.ok(types.isUint8Array(bytes));
    const copied=Buffer.from(bytes);const pending=Constraint.load(bytes,v);bytes.fill(0);
    assert.deepEqual((await pending).start().mask(),expected);
    assert.deepEqual((await Constraint.load(copied,v)).start().mask(),expected);
    const wrong=new Vocab([[0,b('WRONG')],[1,b('b')],[31,b('ab')],[32,b('a')],[65,b('z')]]);
    await assert.rejects(Constraint.load(copied,wrong));
    await assert.rejects(async()=>(await Constraint.load(bytes)));
    const saving=c.save();c.dispose();assert.ok((await saving).length>0);
    await assert.rejects(async()=>(await Constraint.load(Buffer.from('not an artifact'))));
  });
}

test('token sets normalize ranges and expose no inspection accessors',async()=>{
  const v=vocab(),t=TokenSet.fromRanges([{start:31,end:33},{start:32,end:33}]);
  assert.equal(t.toString(),'TokenSet[31..=32]');
  assert.ok(t.equals(TokenSet.fromRanges([{start:31,end:33}])));
  const copy=t.clone();t.dispose();assert.equal(copy.toString(),'TokenSet[31..=32]');
  const empty=new TokenSet([]);assert.equal(empty.toString(),'TokenSet[]');
  assert.ok(new TokenSet([7,7,3]).equals(new TokenSet([3,7])));
  assert.throws(()=>TokenSet.fromRanges([{start:32,end:31}]),e=>e.kind==='invalid_input');
  assert.ok(TokenSet.fromRanges([{start:5,end:5}]).equals(new TokenSet([])));
  assert.ok(TokenSet.fromRanges([{start:0x1000000,end:0x1000000}]).equals(new TokenSet([])));
  assert.equal(TokenSet.fromRanges([{start:0xffffff,end:0x1000000}]).toString(),'TokenSet[16777215..=16777215]');
  for(const bad of [2**32-1,4e9,2**24]) {
    assert.throws(()=>new TokenSet([bad]),RangeError);
    assert.throws(()=>TokenSet.fromRanges([{start:bad,end:bad+1}]),RangeError);
    assert.throws(()=>new Vocab([[bad,Buffer.from('a')]]),RangeError);
  }
});

test('async work snapshots sources and vocabulary before disposal',async()=>{
  const v=vocab(),g=simple();const p=g.compile(v);g.dispose();v.dispose();
  const c=await p;assert.ok(allowed(c.start().mask(),31));
  const v2=vocab(),m2=new Module(simple());const p2=m2.compile(v2);m2.dispose();v2.dispose();
  assert.ok(allowed((await p2).start().mask(),31));
});

test('an active JS timer continues during native compilation',{timeout:60000},async()=>{
  const values=Array.from({length:2000},(_,i)=>JSON.stringify(`prefix_${i.toString().padStart(4,'0')}_suffix`));
  const g=Grammar.fromLark('start: '+values.join(' | '));
  const v=new Vocab(Array.from({length:128},(_,i)=>[i,Buffer.from([i])]));
  let beats=0;const interval=setInterval(()=>beats++,1);
  try {await g.compile(v,{maskStrategy:MaskStrategy.FastMasks});} finally {clearInterval(interval);}
  assert.ok(beats>0,'native compilation blocked the JavaScript event loop');
});

test('frontends and input validation preserve the public contracts',async()=>{
  const v=vocab();
  {
    const c=await Grammar.fromLark('start: "a" "b"').compile(v);const s=c.start();assert.ok(s.commitToken(31));assert.ok(s.isAccepting());
  }
  const j=new Vocab([[0,b('null')],[1,b('true')]]);
  const s=(await Grammar.fromJsonSchema({type:'null'}).compile(j)).start();assert.ok(allowed(s.mask(),0));assert.ok(!allowed(s.mask(),1));
  assert.throws(()=>new Vocab({0:b('a')}),TypeError);
  assert.ok((await simple().compile(new Vocab(new Map([[0,b('a')]])))).start().commitToken(0));
  assert.throws(()=>new Vocab([[0,'a']]),TypeError);assert.throws(()=>new Vocab([[0,b('a')],[0,b('b')]]),GLRMaskError);
  for(const bad of [-1,0.5,NaN,Infinity,4294967296,'1',1n,null]) assert.throws(()=>new TokenSet([bad]),RangeError);
  for(const bad of [-1,0.5,NaN,Infinity,4294967296]) {
    const state = (await Grammar.fromLark('start: "a" "b"').compile(v)).start();
    assert.throws(()=>state.commitToken(bad),RangeError);
  }
  for(const bad of ['1',1n,null]) {
    assert.throws(()=>s.commitToken(bad),TypeError);
  }
  for(const Class of [Constraint,ConstraintState,Grammar,Module]) assert.throws(()=>new Class(),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{optimisation:'auto'})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:'bogus'})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{boundaryMaskStrategy:'bogus'})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:'token_class_trie'})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:'TokenTrie'})),TypeError);
  // The TokenTrie object form validates its own keys and values.
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:{kind:'token-trie',parserBackend:'nope'}})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:{kind:'token-trie',mergeEquivalentTokens:'yes'}})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:{kind:'lr-table'}})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:{kind:'token-trie',bogus:true}})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{parserBackend:'lr-table'})),TypeError);
  await assert.rejects(async()=>(await simple().compile(v,{mergeEquivalentTokens:true})),TypeError);
  for(const obsolete of ['parser-dwa','token-trie',1,2,{kind:'token-trie',mergeEquivalentTokens:true}])
    await assert.rejects(async()=>(await simple().compile(v,{maskStrategy:obsolete})),TypeError);
  assert.equal(Object.keys(MaskStrategy).length,3);
  assert.equal(new Set(Object.values(MaskStrategy)).size,3);
  assert.equal(require("../index.cjs").BoundaryMaskStrategy,undefined);
  assert.equal(require('../index.cjs').ParserBackend,undefined);
  for(const maskStrategy of Object.values(MaskStrategy)){
    const c=(await simple().compile(v,{maskStrategy})), state=c.start();
    assert.equal(state.mask().length,Math.ceil(state.maskBitLength/32));
    assert.equal(state.maskBitLength,c.maskBitLength);
    const words=new Uint32Array(Math.ceil(state.maskBitLength/32));
    state.fillMask(words); assert.deepEqual(words,state.mask());
  }
  await assert.rejects(async()=>(await simple().compile(v,{endTokens:[-1]})),TypeError);
  assert.throws(()=>s.fillMask(new Float32Array(3)),TypeError);
  assert.throws(()=>s.commitBytes('a'),TypeError);
  assert.throws(()=>Grammar.fromLark('this is not a grammar'),GLRMaskError);
});

test('raw native arguments reject truncation and unsafe typed-array backing',async()=>{
  const v=raw.NativeVocab.fromEntries([0,1,31],[b('a'),b('b'),b('ab')],[]);
  const g=raw.NativeGrammar.fromSource('lark','start: "a" "b"');const s=(await g.compile(v,0)).start();
  const mask=()=>{const words=new Uint32Array(Math.ceil(s.maskBitLen/32));s.fillMask(words);return words;};
  const initial=mask();
  const c=(await g.compile(v,0));
  for(const bad of [-1,0.1,NaN,Infinity,4294967296]) {
    const badArg=e=>e instanceof RangeError || /GLRMASK_ERROR:invalid_input/.test(String(e));
    assert.throws(()=>c.start().commitToken(bad),badArg);
    assert.throws(()=>new TokenSet([bad]),badArg);
    await assert.rejects(async()=>(await g.compile(v,bad)),badArg);
  }
  assert.deepEqual(mask(),initial);
  const sharedWords=new Uint32Array(new SharedArrayBuffer(16));
  assert.throws(()=>s.fillMask(sharedWords),/SharedArrayBuffer/);
  assert.throws(()=>s.fillMask(new Int32Array(new SharedArrayBuffer(16))),/incorrect typed array element type/);
  const sharedBytes=new Uint8Array(new SharedArrayBuffer(4));
  assert.throws(()=>s.commitBytes(sharedBytes),/SharedArrayBuffer/);
  assert.throws(()=>raw.NativeVocab.fromEntries([0],[sharedBytes],[]),/SharedArrayBuffer/);
  const words=new Uint32Array(4);structuredClone(words.buffer,{transfer:[words.buffer]});
  assert.throws(()=>s.fillMask(words),/detached|typed array/);
  const bytes=new Uint8Array([97]);structuredClone(bytes.buffer,{transfer:[bytes.buffer]});
  assert.throws(()=>s.commitBytes(bytes),/detached|typed array/);
  assert.throws(()=>s.fillMask(new DataView(new ArrayBuffer(16))),/typed array/);
  assert.deepEqual(mask(),initial);
});

test('garbage collection cannot invalidate a retained state or materialized mask',async()=>{
  assert.equal(typeof global.gc,'function','run tests with --expose-gc');
  async function stateOnly(){const v=vocab(),g=simple(),c=(await g.compile(v));return c.start();}
  const s=await stateOnly(),mask=s.mask();global.gc();global.gc();
  assert.ok(allowed(mask,31));assert.ok(s.commitToken(31));assert.ok(s.isAccepting());
  const kept=s.clone();s.dispose();global.gc();assert.ok(kept.isAccepting());assert.ok(allowed(mask,31));
});

test('isTerminated tracks commit admission',async()=>{
  const v=new Vocab([[0,b('a')]]);
  const s=(await Grammar.fromLark('start: "a"').compile(v)).start();
  assert.equal(s.isTerminated(),false);
  assert.equal(s.commitToken(0),true);assert.equal(s.isTerminated(),true);
  assert.equal(s.commitToken(0),false);assert.equal(s.isTerminated(),true);
  v.dispose();s.dispose();
});

test('ESM and CommonJS share constructor identities',async()=>{
  const esm=await import('../index.mjs');assert.equal(esm.Vocab,Vocab);assert.equal(esm.Grammar,Grammar);assert.equal(esm.version,version);
});

test('named Lark special tokens use explicit mappings, not byte aliases',async()=>{
  const v=new Vocab([[0,b('a')],[1,b('a')]]);
  for(const {label:maskStrategy,options} of strategies) {
    const g=Grammar.fromLark('start: <|begin|> <|body|>');
    const m=new Module(g);
    m.bind('begin',new TokenSet([99]));m.bind('body',new TokenSet([1]));
    const s=(await m.compile(v,{...options})).start();assert.ok(allowed(s.mask(),99));assert.ok(s.commitToken(99));
    assert.ok(allowed(s.mask(),1));assert.ok(!allowed(s.mask(),0));assert.ok(s.commitToken(1));assert.ok(s.isAccepting());
    assert.deepEqual(Array.from(g.externs.keys()),['begin','body']);
    assert.equal(g.externs.get('begin').kind,'token');
  }
  await assert.rejects(Grammar.fromLark('start: <|missing|>').compile(v));
});

test('source constructors reject invalid source',async()=>{
  assert.throws(()=>Grammar.fromLark('start: ('));
  for (const atom of ['<[1]>', '<[1,3-8]>', '<[]>', '<[^0]>', '<[*]>', '@token(7)']) {
    assert.throws(()=>Grammar.fromLark('start: '+atom), /token IDs can't appear in grammar source/);
  }
  assert.throws(()=>Grammar.fromJsonSchema('{'));
  assert.throws(()=>Grammar.fromGlrm('invalid source'));
});

test('out-of-range token IDs throw without mutating state',async()=>{
  const v=vocab();
  for(const bad of [-1,2**32,1.5,NaN,Infinity]) {
    const s=(await simple().compile(v)).start();
    const initial=s.mask();
    assert.throws(()=>s.commitToken(bad),RangeError);
    assert.deepEqual(s.mask(),initial);
    assert.equal(s.isTerminated(),false);
    assert.equal(s.commitToken(0),true);
    const list=(await simple().compile(v)).start();
    assert.equal(list.commitToken(0),true);
    const next=list.mask();
    assert.throws(()=>list.commitToken(bad),RangeError);
    assert.deepEqual(list.mask(),next);
    assert.equal(list.commitToken(1),true);
    assert.equal(list.isAccepting(),true);
  }
  const s=(await simple().compile(v)).start();
  assert.throws(()=>s.commitToken('0'),TypeError);
  assert.equal(s.commitTokens,undefined);
  const ok=(await simple().compile(v)).start();
  assert.equal(ok.commitToken(0),true);
  assert.equal(ok.commitToken(1),true);
  assert.equal(ok.isAccepting(),true);
});

test('mask bit extent includes gaps, empty and non-word-aligned domains',async()=>{
  for(const n of [0,33,63,64]){
    const v=new Vocab(n?[[n-1,b('a')]]:[]);
    const c=(await Grammar.fromLark('start: "a"').compile(v));
    const s=c.start(), w=Math.ceil(n/32);
    assert.equal(c.maskBitLength,n);assert.equal(s.maskBitLength,n);
    assert.ok(c.memorySize>1000);
    const packed=s.mask();
    assert.equal(packed.length,w);
    if(n)assert.ok(allowed(packed,n-1));
    for(const len of [w,w+2]){
      const out=new Uint32Array(len).fill(0xffffffff);
      s.fillMask(out);
      assert.deepEqual(out.slice(0,w),packed);
      assert.ok(out.slice(w).every(x=>x===0));
    }
    if(w){
      const out=new Uint32Array(w-1).fill(123);
      assert.throws(()=>s.fillMask(out),e=>e instanceof GLRMaskError && e.kind==='buffer_too_small');
      assert.ok(out.every(x=>x===123));
    }
    if(n){assert.ok(s.commitToken(n-1));s.fillMask(packed);assert.deepEqual(packed,s.mask());}
    s.dispose();c.dispose();v.dispose();
  }
});

test('forced byte query stops at choices, acceptance and exact events',async()=>{
  const v=new Vocab([[0,b('a')],[1,b('b')],[2,b('c')],[9,b('')]]);
  const m=new Module(Grammar.fromGlrm('extern token MARK start r nt r="a" MARK ("b"|"c")'));
  m.bind('MARK',new TokenSet([9]));
  const s=(await m.compile(v)).start();
  const before=s.mask();
  assert.deepEqual(s.forcedBytes(),new Uint8Array([97]));
  assert.deepEqual(s.mask(),before);
  assert.ok(s.commitBytes(s.forcedBytes()));
  assert.equal(s.forcedBytes().length,0);
  assert.ok(s.commitToken(9));
  assert.equal(s.forcedBytes().length,0);
  assert.ok(s.commitToken(1));
  assert.ok(s.isAccepting());
  assert.equal(s.forcedBytes().length,0);
  assert.equal(s.commitForcedTokens,undefined);
});


test('rejected commits terminate live states for every strategy',async()=>{
  for(const {options} of strategies) {
    const c=(await simple().compile(vocab(),options));
    for(const [reject,expected] of [[s=>s.commitToken(65),false],
                                   [s=>{assert.ok(s.commitToken(0));return s.commitToken(65);},false],
                                   [s=>s.commitBytes(b('az')),false]]) {
      const s=c.start();
      assert.equal(s.isTerminated(),false);
      assert.equal(reject(s),expected);
      assert.equal(s.isTerminated(),true);
      assert.equal(s.isAccepting(),false);
      assert.ok(s.mask().every(w=>w===0));
      assert.equal(s.forcedBytes().length,0);
      assert.equal(s.commitToken(1),false);
    }
  }
});


test('removed record bind and null mask strategy are rejected',async()=>{
  const g=Grammar.fromGlrm('extern grammar A start r nt r=A');
  const m=new Module(g);
  for(const obj of [g,m]) assert.throws(()=>obj.bind({A:simple()}),TypeError);
  await assert.rejects(async()=>simple().compile(vocab(),{maskStrategy:null}),TypeError);
});


test('commit outcome reports post-state viability',async()=>{
  const v=new Vocab([[0,b('a')],[1,b('b')],[2,b('z')],[3,b('')]]);
  const empty=new Module(Grammar.fromGlrm('extern token T start root nt root=T'));
  empty.bind('T',new TokenSet([]));
  for(const {options} of strategies){
    for(const [m,isEmpty] of [[new Module(simple()),false],[empty,true]]){
      const c=(await m.compile(v,options));
      assert.equal(c.start().isTerminated(),isEmpty);
      for(const prefix of ['','a','ab','z']){
        for(const [method,inputs] of [['commitToken',[0,1,2,3,999,0xffffffff]],['commitBytes',['','a','b','z','ab'].map(b)]]){
          for(const data of inputs){
            const s=c.start();s.commitBytes(b(prefix));
            const result=s[method](data);
            assert.equal(result,!(s.isTerminated()&&!s.isAccepting()));
            s.dispose();
          }
        }
      }
      c.dispose();
    }
  }
});

// Node on Windows can crash while it exits if memory that an addon has lent it is freed then
// (nodejs/node#67417). `arrayBuffers` only counts memory that Node owns.
test('Node owns the memory of masks and saved bytes', async () => {
  assert.equal(typeof global.gc, 'function', 'needs --expose-gc');
  const vocab = new Vocab(Array.from({length: 8192}, (_, id) => [id, Buffer.from(`t${id}`)]));
  const constraint = await Grammar.fromLark('start: "t1" "t2"').compile(vocab);
  const state = constraint.start();
  const count = () => process.memoryUsage().arrayBuffers;
  const kept = [];
  for (const make of [() => state.mask(), () => constraint.save()]) {
    // Old arrays are freed some time after gc() has returned.
    global.gc();
    let before = count();
    for (let same = 0; same < 3;) {
      await new Promise((done) => setTimeout(done, 20));
      same = count() === before ? same + 1 : 0;
      before = count();
    }
    let bytes = 0;
    for (let i = 0; i < 100; i++) {
      const array = await make();
      bytes += array.byteLength;
      kept.push(array);
    }
    const grown = count() - before;
    assert.ok(bytes >= 100 * 1024 && grown >= 0.9 * bytes, `${make}: ${grown} of ${bytes} bytes`);
  }
  assert.equal(kept.length, 200);
});

test('canonical quickstart and composition run with hidden setup', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const { execFileSync } = require('node:child_process');
  for (const example of ['quickstart', 'composition']) {
    const doc = path.resolve(__dirname, '../../../docs/content/javascript-' + example + '.md');
    const lines = fs.readFileSync(doc, 'utf8').trim().split(/\r?\n/);
    assert.equal(lines.shift(), '```js');
    assert.equal(lines.pop(), '```');
    execFileSync(process.execPath, ['--input-type=module', '-e', lines.join('\n')], {
      cwd: path.resolve(__dirname, '..'), stdio: 'pipe',
    });
  }
});

test('error categories match cross-binding table', async () => {
  const v1 = new Vocab([[0, b('a')]]);
  const v2 = new Vocab([[0, b('z')]]);
  const isKind = (kind) => (e) => e instanceof GLRMaskError && e.kind === kind && e.code === undefined;
  assert.throws(() => Grammar.fromGlrm('start s nt s = )'), isKind('syntax'));
  {
    const g = Grammar.fromGlrm('start s extern token E nt s = E');
    assert.throws(() => new Module(g).bind('missing', new TokenSet([0])), isKind('invalid_input'));
    await assert.rejects(() => g.compile(v1), isKind('unbound_extern'));
  }
  {
    let expr = Expr.literal(b('a'));
    for (let i = 0; i < 70; i++) expr = Expr.sequence(expr);
    assert.throws(() => Grammar.fromExpr(expr), isKind('resource_limit'));
  }
  {
    const vocab = new Vocab([[0, b('a')], [1, b('b')]]);
    const nasty = Grammar.fromLark('start: R\nR: /(a|b)*a(a|b){24}/');
    for (const maskStrategy of Object.values(MaskStrategy)) {
      for (const [limit, message] of [
        [{ memoryLimit: 64 * 2 ** 20 }, 'resource limit exceeded: the build reached memoryLimit (64 MiB) while building the lexer'],
        // How far a build gets in this time depends on the machine.
        [{ timeLimitMs: 50 }, 'resource limit exceeded: the build reached timeLimitMs (50 ms) while '],
      ]) {
        const module = new Module(nasty);
        const builds = [nasty.compile.bind(nasty), module.compile.bind(module)];
        // `precompile` does no dynamic work.
        if (maskStrategy !== MaskStrategy.FastCompile) builds.push(module.precompile.bind(module));
        for (const build of builds) {
          await assert.rejects(() => build(vocab, { maskStrategy, ...limit }), (e) => isKind('resource_limit')(e) && e.message.startsWith(message));
        }
      }
    }
    const simple = Grammar.fromLark('start: "a"');
    assert.ok((await simple.compile(vocab, { memoryLimit: 2 ** 30, timeLimitMs: 60000 })).start().commitToken(0));
    for (const wrong of [{ memoryLimit: 0 }, { memoryLimit: -1 }, { memoryLimit: NaN }, { timeLimitMs: 0 }, { timeLimitMs: -5 }]) {
      await assert.rejects(() => simple.compile(vocab, wrong), isKind('invalid_input'));
    }
    await assert.rejects(() => simple.compile(vocab, { memoryLimit: '1 GiB' }), TypeError);
  }
  await assert.rejects(() => Module.load(b('bad')), isKind('serialization'));
  {
    const m = new Module(Grammar.fromLark('start: "a"'));
    await m.precompile(v1);
    await assert.rejects(() => m.compile(v2), isKind('vocab_mismatch'));
    const s = (await m.compile(v1)).start();
    assert.throws(() => s.fillMask(new Uint32Array(0)), isKind('buffer_too_small'));
  }
});
