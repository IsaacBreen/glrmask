'use strict';
// A Module is created for one vocabulary.
const test=require('node:test');
const assert=require('node:assert/strict');
const {Vocab,TokenSet,Grammar,Module,Expr,GLRMaskError}=require('../index.cjs');
const vocab=()=>new Vocab([[0,Buffer.from('a')],[1,Buffer.from('b')],[2,Buffer.from('ab')]]);
// Same IDs, one token's bytes differ.
const otherVocab=()=>new Vocab([[0,Buffer.from('a')],[1,Buffer.from('b')],[2,Buffer.from('ba')]]);
const host=v=>new Module(Grammar.fromGlrm('glrm 1; start s; extern grammar child; nt s = "a" child;'),v);
const child=()=>Grammar.fromLark('start: "b"');
const mismatch=e=>e instanceof GLRMaskError && e.kind==='vocab_mismatch';

test('bind rejects a constraint for another vocabulary, also inside an Expr',async()=>{
  const constraint=await child().compile(otherVocab());
  assert.throws(()=>host(vocab()).bind('child',constraint),e=>mismatch(e)&&e.message.includes('"child"'));
  assert.throws(()=>host(vocab()).bind('child',Expr.sequence(Expr.literal('b'),constraint)),mismatch);
});

test('bind rejects a module for another vocabulary, also inside an Expr',()=>{
  const other=new Module(child(),otherVocab());
  assert.throws(()=>host(vocab()).bind('child',other),mismatch);
  assert.throws(()=>host(vocab()).bind('child',Expr.choice(other,Expr.literal('b'))),mismatch);
});

test('bind accepts an equal vocabulary; token sets are not checked',async()=>{
  const m=host(vocab());
  m.bind('child',await child().compile(vocab()));
  await m.compile();
  const t=new Module(Grammar.fromGlrm('glrm 1; start s; extern token end; nt s = "a" end;'),vocab());
  t.bind('end',new TokenSet([7]));
});

test('load checks the vocabulary and keeps the precompiled work',async()=>{
  const m=host(vocab());
  m.bind('child',child());
  await m.precompile();
  const data=await m.save();
  await assert.rejects(Module.load(data,otherVocab()),mismatch);
  const loaded=await Module.load(data,vocab());
  assert.deepEqual([...(await loaded.compile()).start().mask()],[...(await m.compile()).start().mask()]);
});

test('save without precompile records the vocabulary',async()=>{
  const data=await host(vocab()).save();
  await assert.rejects(Module.load(data,otherVocab()),mismatch);
  const loaded=await Module.load(data,vocab());
  loaded.bind('child',child());
  await loaded.compile();
});

test('a copy keeps the vocabulary',async()=>{
  const base=host(vocab());
  await base.precompile();
  const copy=base.clone();
  assert.throws(()=>copy.bind('child',Expr.sequence(new Module(child(),otherVocab()))),mismatch);
  copy.bind('child',child());
  await copy.compile();
});

test('the vocabulary is required',async()=>{
  assert.throws(()=>new Module(child()),TypeError);
  assert.throws(()=>new Module(child(),'not a vocab'),TypeError);
  await assert.rejects(async()=>Module.load(await host(vocab()).save()),TypeError);
});

test('precompile and compile take options, not a vocabulary',async()=>{
  await assert.rejects(host(vocab()).precompile(vocab()),TypeError);
  await assert.rejects(host(vocab()).compile(vocab()),TypeError);
});
