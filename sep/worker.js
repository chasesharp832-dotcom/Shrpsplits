// AI stem separation worker: runs Meta's Hybrid Transformer Demucs (htdemucs, 4 stems)
// in the browser with ONNX Runtime Web (WebGPU when available, WebAssembly otherwise).
import * as ort from '../ort/ort.webgpu.min.mjs';
import { separateTracks } from './apply.js';

ort.env.wasm.wasmPaths = new URL('../ort/', import.meta.url).href;

const PARTS = 8;
let model = null;

class HTDemucs {
  sources = ['drums', 'bass', 'other', 'vocals'];
  audioChannels = 2;
  samplerate = 44100;
  segment = 7.8;
  validLength(length) {
    const t = Math.floor(this.segment * this.samplerate);
    if (t < length) throw new Error('chunk too long');
    return t;
  }
  async forward(mix, magspec) {
    const feeds = {};
    feeds[this.session.inputNames[0]] = new ort.Tensor('float32', mix.data, mix.shape);
    feeds[this.session.inputNames[1]] = new ort.Tensor('float32', magspec.data, magspec.shape);
    const r = await this.session.run(feeds);
    const a = r[this.session.outputNames[0]], b = r[this.session.outputNames[1]];
    return { outX: { data: a.data, shape: a.dims }, outXt: { data: b.data, shape: b.dims } };
  }
}

const post = (m) => self.postMessage(m);

async function loadModel() {
  if (model) return model;
  const total = 174263526;
  const all = new Uint8Array(total);
  let o = 0, fetched = 0;
  const approx = Math.ceil(total / 3) * 4;
  for (let i = 0; i < PARTS; i++) {
    const res = await fetch(new URL(`../model/htdemucs.part${i}.txt`, import.meta.url));
    if (!res.ok) throw new Error(`Model download failed (part ${i + 1}, HTTP ${res.status})`);
    const reader = res.body.getReader();
    const chunks = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      fetched += value.length;
      post({ type: 'status', phase: 'download', done: Math.min(fetched / approx, 1) * total, total });
    }
    const text = new TextDecoder().decode(await new Blob(chunks).arrayBuffer());
    const bin = atob(text.trim());
    for (let j = 0; j < bin.length; j++) all[o + j] = bin.charCodeAt(j);
    o += bin.length;
  }
  if (o !== total) throw new Error('Model download was incomplete');
  post({ type: 'status', phase: 'init' });
  const m = new HTDemucs();
  let provider = 'webgpu';
  try {
    if (!self.navigator.gpu) throw new Error('no webgpu');
    m.session = await ort.InferenceSession.create(all, { executionProviders: ['webgpu'] });
  } catch (e) {
    provider = 'wasm';
    m.session = await ort.InferenceSession.create(all, { executionProviders: ['wasm'] });
  }
  m.provider = provider;
  model = m;
  return m;
}

self.onmessage = async (e) => {
  const { type, id, left, right } = e.data;
  if (type !== 'separate') return;
  try {
    const m = await loadModel();
    post({ type: 'status', phase: 'run', done: 0, total: 1, provider: m.provider });
    const out = await separateTracks(m, { channelData: [left, right], sampleRate: 44100 }, (d, t) => {
      post({ type: 'status', phase: 'run', done: d, total: t, provider: m.provider });
    });
    const stems = {};
    const transfer = [];
    for (const [name, tr] of Object.entries(out)) {
      const l = tr.channelData[0].slice(), r = tr.channelData[1].slice();
      stems[name] = [l, r];
      transfer.push(l.buffer, r.buffer);
    }
    self.postMessage({ type: 'done', id, stems, provider: m.provider }, transfer);
  } catch (err) {
    post({ type: 'error', id, message: String(err && err.message || err) });
  }
};
