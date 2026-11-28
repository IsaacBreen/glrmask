import fs from 'node:fs';
import {brotliCompressSync} from 'node:zlib';
const bytes=fs.readFileSync(new URL('../pkg/glrmask_wasm_bg.wasm',import.meta.url));
const brotli=brotliCompressSync(bytes);
const limit={raw:14_000_000,brotli:3_400_000};
console.log(JSON.stringify({raw:bytes.length,brotli:brotli.length,limit}));
if(bytes.length>limit.raw||brotli.length>limit.brotli)throw Error('WebAssembly size budget exceeded');
