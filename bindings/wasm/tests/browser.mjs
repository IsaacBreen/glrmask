import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import http from 'node:http';
import {execFileSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import {chromium,firefox,webkit} from 'playwright';
import {build as viteBuild} from 'vite';
import {build as esbuild} from 'esbuild';
import webpack from 'webpack';
const dir=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const work=path.join(dir,'test-work');
const require=createRequire(import.meta.url);
const native=require(process.env.GLRMASK_NATIVE_NODE||path.join(dir,'../node/index.cjs'));
function npm(args,cwd){return execFileSync(process.platform==='win32'?'npm.cmd':'npm',args,{cwd,encoding:'utf8',shell:process.platform==='win32'});}
await fs.rm(work,{recursive:true,force:true});await fs.mkdir(work,{recursive:true});
const put=(name,data)=>fs.writeFile(path.join(work,name),data);
await put('package.json','{"private":true,"type":"module"}');
const pack=JSON.parse(npm(['pack','--json','--pack-destination',work],dir))[0];
assert(pack.files.some(f=>f.path==='pkg/glrmask_wasm_bg.wasm'));
npm(['install','--ignore-scripts','--no-audit','--no-fund','--no-save','./'+pack.filename],work);
const entries=Array.from({length:256},(_,i)=>[i,Uint8Array.of(i)]);
const schema={type:'object',properties:{ok:{type:'boolean'}},required:['ok'],additionalProperties:false};
const vocab=new native.Vocab(entries),grammar=native.Grammar.fromJsonSchema(schema),constraint=await grammar.compile(vocab);
let nativeModule=new native.Module(native.Grammar.fromGlrm('extern token T start s nt s = T'));
nativeModule = nativeModule.bind('T',new native.TokenSet([97]));
await put('native.constraint',await constraint.save());await put('native.module',await nativeModule.save());
const b=new TextEncoder().encode('{"ok": true}'),state=constraint.start(),expected=[];
for(const id of b){expected.push(Array.from(state.mask()));assert(state.commitToken(id));}assert(state.isAccepting());
function smoke(w){
 return (async()=>{
 const check=(x,msg)=>{if(!x)throw Error(msg)};
 const enc=new TextEncoder(),v=new w.Vocab(Array.from({length:256},(_,i)=>[i,Uint8Array.of(i)]));
 const g=w.Grammar.fromJsonSchema({type:'object',properties:{ok:{type:'boolean'}},required:['ok'],additionalProperties:false});
 const c=await g.compile(v),s=c.start();
 for(const id of enc.encode('{"ok": true}'))check(s.commitToken(id),'commit');
 check(s.isAccepting(),'accept');
 const xm=new w.Module(w.Grammar.fromGlrm('extern grammar E start s nt s = E')).bind('E',w.Expr.sequence(new w.TokenSet([97]),w.Expr.literal('b')));
 const xs=(await xm.compile(v)).start();check(xs.commitToken(97)&&xs.commitToken(98)&&xs.isAccepting(),'token set in an expression');
 const clone=s.clone();clone.dispose();clone.dispose();
 try{clone.mask();throw Error('disposed did not throw')}catch(e){check(e.kind==='invalid_input','disposed kind '+e)}
 const a=w.Expr.literal('a'),z=w.Expr.literal('b'),e=w.Expr.choice(a,z),cg=w.Grammar.fromExpr(e),cc=await cg.compile(v),cs=cc.start();check(cs.commitToken(97),'choice');
 let mg=w.Grammar.fromGlrm('extern token T start s nt s = T'),m=new w.Module(mg),t=new w.TokenSet([97]);m=m.bind('T',t);
 const mc=await m.compile(v),ms=mc.start();check(ms.commitToken(97),'module');
 const em=new w.Module(w.Expr.sequence(t,z)),es=(await em.compile(v)).start();check(es.commitToken(97)&&es.commitToken(98)&&es.isAccepting(),'module from expression');
 for(const x of [ms,mc,t,m,mg,cs,cc,cg,e,a,z,s,c,g,v])x.dispose();
 return w.version;
 })();
}
await put('smoke.js','export '+smoke.toString());
await put('auto.js',"import * as w from '@glrmask/web';import {smoke} from './smoke.js';window.result=await smoke(w);");
await put('manual.js',"import * as w from '@glrmask/web/manual';import {smoke} from './smoke.js';(async()=>{await w.init('/node_modules/@glrmask/web/pkg/glrmask_wasm_bg.wasm');window.result=await smoke(w)})().catch(e=>window.error=String(e));");
await put('plain.html','<script type="module">import * as w from "/node_modules/@glrmask/web/index.js";import {smoke} from "/smoke.js";window.result=await smoke(w);window.w=w;</script>');
await put('worker.js',"import * as w from './node_modules/@glrmask/web/index.js';import {smoke} from './smoke.js';postMessage(await smoke(w));");
await viteBuild({root:work,configFile:false,logLevel:'warn',base:'/vite-out/',build:{target:'esnext',outDir:'vite-out',rollupOptions:{input:path.join(work,'auto.js')}}});
const vf=(await fs.readdir(path.join(work,'vite-out/assets'))).find(x=>x.endsWith('.js'));
await put('vite.html','<script type="module" src="/vite-out/assets/'+vf+'"></script>');
await esbuild({entryPoints:[path.join(work,'manual.js')],bundle:true,format:'esm',target:'es2022',outfile:path.join(work,'esbuild-out.js')});
await put('esbuild.html','<script type="module" src="/esbuild-out.js"></script>');
await new Promise((resolve,reject)=>webpack({mode:'production',context:work,entry:'./auto.js',target:['web','es2022'],output:{path:path.join(work,'webpack-out'),filename:'bundle.js',publicPath:'/webpack-out/'},experiments:{topLevelAwait:true}},(err,stats)=>err?reject(err):stats.hasErrors()?reject(Error(stats.toString({all:false,errors:true}))):resolve()));
await put('webpack.html','<script src="/webpack-out/bundle.js"></script>');
const mime={'.js':'text/javascript','.wasm':'application/wasm','.html':'text/html'};
const server=http.createServer(async(req,res)=>{try{
 const f=path.resolve(work,'.'+decodeURIComponent(new URL(req.url,'http://localhost').pathname));
 if(!f.startsWith(work+path.sep))throw Error('outside test root');
 const data=await fs.readFile(f);
 res.writeHead(200,{'Content-Type':mime[path.extname(f)]||'application/octet-stream','Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'});res.end(data);
}catch{res.writeHead(404);res.end()}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const url='http://127.0.0.1:'+server.address().port;
try{
 for(const [name,engine,opts] of [['chromium',chromium,process.env.GLRMASK_CHROME?{channel:'chrome'}:{}],['firefox',firefox,{}],['webkit',webkit,{}]]){
 const browser=await engine.launch(opts);
 try{
 const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
 for(const kind of ['plain','vite','webpack','esbuild']){
 await page.goto(url+'/'+kind+'.html');await page.waitForFunction(()=>window.result||window.error,undefined,{timeout:60000}).catch(e=>{throw Error([...errors,String(e)].join('\n'))});
 assert.equal(await page.evaluate(()=>window.error),undefined);assert.equal(await page.evaluate(()=>window.result),native.version);console.log(name,kind,'PASS');
 }
 await page.goto(url+'/plain.html');await page.waitForFunction(()=>window.w);
 const result=await page.evaluate(async({expected,b,schema})=>{
 const w=window.w,v=new w.Vocab(Array.from({length:256},(_,i)=>[i,Uint8Array.of(i)]));
 const c=await w.Constraint.load(new Uint8Array(await(await fetch('/native.constraint')).arrayBuffer()),v),s=c.start();
 for(let i=0;i<b.length;i++){if(JSON.stringify(Array.from(s.mask()))!==JSON.stringify(expected[i])||!s.commitToken(b[i]))throw Error('native parity')}
 if(!s.isAccepting())throw Error('native accept');
 const nm=await w.Module.load(new Uint8Array(await(await fetch('/native.module')).arrayBuffer()),v);
 if(!(await nm.compile(v)).start().commitToken(97))throw Error('native module');
 const fresh=await w.Grammar.fromJsonSchema(schema).compile(v);
 let mod=new w.Module(w.Grammar.fromGlrm('extern token T start s nt s = T'));mod=mod.bind('T',new w.TokenSet([97]));
 const worker=await new Promise((resolve,reject)=>{const worker=new Worker('/worker.js',{type:'module'});worker.onmessage=e=>{worker.terminate();resolve(e.data)};worker.onerror=reject});
 const large=new w.Module(w.Grammar.fromExpr(w.Expr.literal(new Uint8Array(150000).fill(97)))); return {constraint:Array.from(await fresh.save()),module:Array.from(await mod.save()),large:Array.from(await large.save()),worker};
 },{expected,b:Array.from(b),schema});
 assert.equal(result.worker,native.version); assert(result.large.length>131072); assert(await native.Module.load(Uint8Array.from(result.large),vocab));
 const back=await native.Constraint.load(Uint8Array.from(result.constraint),vocab),bs=back.start();assert(bs.commitBytes(new TextEncoder().encode('{"ok": false}'))&&bs.isAccepting());
 const bm=await native.Module.load(Uint8Array.from(result.module),vocab);assert((await bm.compile(vocab)).start().commitToken(97));
 assert.deepEqual(errors,[]);console.log(name,'worker + native/WASM bidirectional serialization PASS');
 }finally{await browser.close()}
 }
}finally{server.close()}
