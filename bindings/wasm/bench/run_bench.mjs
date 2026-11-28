import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium, firefox, webkit } = require('playwright');
const nativeGlrmask = require(process.env.GLRMASK_NATIVE_NODE || '../../node/index.cjs');

const wasmDir = path.resolve(import.meta.dirname, '..');
const repoRoot = path.resolve(wasmDir, '../..');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};

function startServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
      const rel = urlPath === '/' ? '/demo/index.html' : urlPath;
      const fullPath = path.join(rootDir, rel);
      if (!fullPath.startsWith(rootDir) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(fullPath);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
      fs.createReadStream(fullPath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

function stats(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const sum = sorted.reduce((a, b) => a + b, 0);
  return {
    count: sorted.length,
    mean: sum / sorted.length,
    p50: percentile(sorted, 50),
    p90: percentile(sorted, 90),
    p99: percentile(sorted, 99),
    max: sorted[sorted.length - 1],
  };
}

// Build a 1024-token vocab: 256 byte tokens + common JSON tokens + padding tokens.
const encoder = new TextEncoder();
const vocabEntries = [];
for (let i = 0; i < 256; i++) vocabEntries.push([i, [i]]);
const jsonTokens = [
  '{"', '":', '",', '": "', '", "', '"}', '[]', '{}', 'true', 'false', 'null',
  'color', 'red', 'green', 'blue', 'name', 'id', 'items', 'count', 'active',
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '42', '100',
  '   ', '\n  ', '  "', '": [', '], ', '}]', '[{',
];
for (const tok of jsonTokens) {
  vocabEntries.push([vocabEntries.length, Array.from(encoder.encode(tok))]);
}
while (vocabEntries.length < 1024) {
  const idx = vocabEntries.length;
  vocabEntries.push([idx, Array.from(encoder.encode(`tok_${idx}`))]);
}

const schemas = [
  JSON.stringify({
    type: 'object',
    properties: {
      color: { enum: ['red', 'green', 'blue'] },
    },
    required: ['color'],
    additionalProperties: false,
  }),
  JSON.stringify({
    type: 'object',
    properties: {
      id: { type: 'integer', minimum: 0, maximum: 1000 },
      name: { type: 'string', minLength: 1, maxLength: 32 },
      active: { type: 'boolean' },
      tags: { type: 'array', items: { type: 'string', maxLength: 16 }, minItems: 1, maxItems: 5 },
    },
    required: ['id', 'name', 'active', 'tags'],
    additionalProperties: false,
  }),
  fs.readFileSync(path.join(repoRoot, 'benches/data/github_hard_o21074.schema.json'), 'utf8'),
  fs.readFileSync(path.join(repoRoot, 'benches/data/o9838_problem_schema.json'), 'utf8'),
];

// Generate valid deterministic trajectories using native GLRMask.
async function generateTrajectories() {
  const vocab = new nativeGlrmask.Vocab(vocabEntries.map(([id, arr]) => [id, Uint8Array.from(arr)]));
  const trajectories = [];
  const nativeCompileMs = [];
  const nativeTbmUs = [];

  for (let sIdx = 0; sIdx < schemas.length; sIdx++) {
    const tc0 = performance.now();
    const g = nativeGlrmask.Grammar.fromJsonSchema(schemas[sIdx]);
    const c = await g.compile(vocab);
    const tc1 = performance.now();
    nativeCompileMs.push(tc1 - tc0);
    g.dispose();

    const state = c.start();
    const traj = [];
    let seed = 1337 + sIdx * 97;
    for (let step = 0; step < 80; step++) {
      if (state.isAccepting() && step > 12) break;
      const mask = state.mask();
      const allowed = [];
      for (let id = 0; id < vocabEntries.length; id++) {
        if ((mask[id >>> 5] >>> (id & 31)) & 1) allowed.push(id);
      }
      if (!allowed.length) break;
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const chosen = allowed[seed % allowed.length];
      if (!state.commitToken(chosen)) break;
      traj.push(chosen);
    }
    state.dispose();

    // Measure replay cleanly
    const replay = c.start();
    const maskBuf = new Uint32Array(Math.ceil(c.maskBitLength / 32));
    for (const id of traj) {
      const tm0 = performance.now();
      replay.fillMask(maskBuf);
      const ok = replay.commitToken(id);
      const tm1 = performance.now();
      nativeTbmUs.push((tm1 - tm0) * 1000);
      if (!ok) throw new Error('Native replay failed');
    }
    const tm0 = performance.now();
    replay.fillMask(maskBuf);
    const tm1 = performance.now();
    nativeTbmUs.push((tm1 - tm0) * 1000);

    replay.dispose();
    c.dispose();
    trajectories.push(traj);
  }
  vocab.dispose();
  return {
    trajectories,
    native: {
      compileMs: stats(nativeCompileMs),
      tbmUs: stats(nativeTbmUs),
    },
  };
}

const wasmPath = path.join(wasmDir, 'pkg/glrmask_wasm_bg.wasm');
const wasmBytes = fs.readFileSync(wasmPath);
const wasmBrotli = zlib.brotliCompressSync(wasmBytes);

const { trajectories, native } = await generateTrajectories();
const { server, url } = await startServer(wasmDir);

async function runBrowser(name, launchFn) {
  const browser = await launchFn();
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });

  // Verify demo page first
  await page.goto(`${url}/demo/index.html`, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.getElementById('status')?.textContent?.startsWith('Ready'));
  await page.click('#autoStepBtn');
  const demoOutput = await page.textContent('#output');

  // Run benchmark page
  await page.goto(`${url}/demo/bench.html`, { waitUntil: 'networkidle' });
  const result = await page.evaluate(
    (payload) => window.runWasmBench(payload),
    { vocabEntries, schemas, trajectories }
  );

  await browser.close();
  return { name, errors, demoOutput, result };
}

try {
  const chromeRes = await runBrowser('Chrome', () =>
    chromium.launch(process.env.GLRMASK_CHROME ? { channel: 'chrome' } : {})
  );
  const firefoxRes = await runBrowser('Firefox', () => firefox.launch());
  let webkitRes;
  try {
    webkitRes = await runBrowser('WebKit', () =>
      webkit.launch({ headless: true })
    );
  } catch (err) {
    webkitRes = { name: 'WebKit', error: err.message };
  }

  const report = {
    wasmSize: {
      rawBytes: wasmBytes.length,
      brotliBytes: wasmBrotli.length,
    },
    vocabSize: vocabEntries.length,
    schemaCount: schemas.length,
    trajectorySteps: trajectories.map((t) => t.length),
    native,
    chrome: chromeRes,
    firefox: firefoxRes,
    webkit: webkitRes,
  };
  console.log(JSON.stringify(report, null, 2));
} finally {
  server.close();
}
