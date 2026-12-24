import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.bundle.min.mjs';

// Made by training/export_onnx.py. Bump the version when model.onnx changes, or returning visitors keep the old one.
const MODEL_URL = 'model.onnx?v=2';
const MODEL_BYTES = 56426331; // progress only: GitHub Pages compresses the file, so content-length is too small
const SIZE = 512; // fixed model input
const VIVID = 1.2; // the fine-tuned model is more accurate but a little pale, this brings the color back

ort.env.logLevel = 'error';

let session;

async function fetchModel() {
  const cache = await caches.open('colorizer-model');
  const hit = await cache.match(MODEL_URL);
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed (${res.status})`);
  const chunks = [];
  let loaded = 0;
  const reader = res.body.getReader();
  for (let r = await reader.read(); !r.done; r = await reader.read()) {
    chunks.push(r.value);
    loaded += r.value.length;
    postMessage({ type: 'download', loaded, total: MODEL_BYTES });
  }
  const model = new Blob(chunks);
  for (const old of await cache.keys()) await cache.delete(old);
  // Private windows can have too little storage. The photo still works, the next visit downloads again.
  await cache.put(MODEL_URL, new Response(model)).catch(() => {});
  return new Uint8Array(await model.arrayBuffer());
}

async function loadSession() {
  const model = await fetchModel();
  const gpu = await navigator.gpu?.requestAdapter();
  const backend = gpu ? 'webgpu' : 'wasm';
  postMessage({ type: 'prepare', backend });
  return { backend, run: await ort.InferenceSession.create(model, { executionProviders: [backend] }) };
}

// --- color math: sRGB <-> CIE Lab (D65), the space DDColor was trained in ---

const toLinear = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const encode = (v) => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
const STEPS = 8192;
const toSrgb8 = Uint8ClampedArray.from({ length: STEPS + 1 }, (_, i) => encode(i / STEPS) * 255);
const srgb8 = (v) => toSrgb8[v <= 0 ? 0 : v >= 1 ? STEPS : (v * STEPS + 0.5) | 0];
const labInverse = (t) => (t > 6 / 29 ? t * t * t : (t - 4 / 29) * (108 / 841));

function pixels(bitmap, w, h) {
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#fff'; // transparent PNGs get a white backing
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bitmap, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

const luminance = (px, i) => 0.2126729 * toLinear[px[i]] + 0.7151522 * toLinear[px[i + 1]] + 0.072175 * toLinear[px[i + 2]];

function modelInput(bitmap) {
  const px = pixels(bitmap, SIZE, SIZE);
  const n = SIZE * SIZE;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    input[i] = input[i + n] = input[i + 2 * n] = encode(luminance(px, i * 4));
  }
  return new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]);
}

// Keeps the photo's own full-resolution lightness and adds the upscaled 512x512 color prediction.
function compose(bitmap, ab) {
  const { width: w, height: h } = bitmap;
  const px = pixels(bitmap, w, h);
  const grey = new ImageData(w, h);
  const color = new ImageData(w, h);
  const n = SIZE * SIZE;

  const xs = Array.from({ length: w }, (_, x) => Math.min(Math.max(((x + 0.5) * SIZE) / w - 0.5, 0), SIZE - 1));
  for (let y = 0; y < h; y++) {
    const sy = Math.min(Math.max(((y + 0.5) * SIZE) / h - 0.5, 0), SIZE - 1);
    const row0 = (sy | 0) * SIZE;
    const row1 = Math.min((sy | 0) + 1, SIZE - 1) * SIZE;
    const ty = sy - (sy | 0);
    for (let x = 0; x < w; x++) {
      const x0 = xs[x] | 0;
      const x1 = Math.min(x0 + 1, SIZE - 1);
      const tx = xs[x] - x0;
      const w00 = (1 - tx) * (1 - ty), w01 = tx * (1 - ty), w10 = (1 - tx) * ty, w11 = tx * ty;
      const a = VIVID * (ab[row0 + x0] * w00 + ab[row0 + x1] * w01 + ab[row1 + x0] * w10 + ab[row1 + x1] * w11);
      const b = VIVID * (ab[n + row0 + x0] * w00 + ab[n + row0 + x1] * w01 + ab[n + row1 + x0] * w10 + ab[n + row1 + x1] * w11);

      const i = (y * w + x) * 4;
      const Y = luminance(px, i);
      const fy = Y > 216 / 24389 ? Math.cbrt(Y) : (841 / 108) * Y + 4 / 29;
      const X = 0.95047 * labInverse(fy + a / 500);
      const Z = 1.08883 * labInverse(fy - b / 200);
      color.data[i] = srgb8(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
      color.data[i + 1] = srgb8(-0.969266 * X + 1.8760108 * Y + 0.041556 * Z);
      color.data[i + 2] = srgb8(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
      grey.data[i] = grey.data[i + 1] = grey.data[i + 2] = srgb8(Y);
      color.data[i + 3] = grey.data[i + 3] = 255;
    }
  }
  return Promise.all([createImageBitmap(grey), createImageBitmap(color)]);
}

onmessage = async ({ data: { id, bitmap } }) => {
  try {
    session ??= loadSession();
    const { backend, run } = await session;
    postMessage({ type: 'colorize', backend });
    const started = performance.now();
    const output = await run.run({ [run.inputNames[0]]: modelInput(bitmap) });
    const [grey, color] = await compose(bitmap, output[run.outputNames[0]].data);
    postMessage({ type: 'done', id, grey, color, backend, ms: performance.now() - started }, [grey, color]);
  } catch (error) {
    session = undefined; // let the next photo retry the download
    postMessage({ type: 'error', id, message: error.message });
  }
};
