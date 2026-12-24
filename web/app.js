const MAX_EDGE = 4096;
const SAMPLES = [
  { id: 'tetons', title: 'The Tetons and the Snake River, Ansel Adams, 1942' },
  { id: 'store', title: 'Variety store in Greenbelt, Maryland, Marjory Collins, 1942' },
  { id: 'flatiron', title: 'Flatiron Building, New York, Detroit Publishing Co., about 1905' },
  { id: 'dog', title: 'Alex, a police dog, Harris & Ewing, 1924' },
];

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const worker = new Worker('worker.js', { type: 'module' });
let job = 0; // the photo on screen; results for any older one are dropped
let fileName;

// --- stage ---

function setSplit(percent) {
  $('split').value = percent;
  stage.style.setProperty('--split', `${percent}%`);
}

// The color develops across the photo once, then the handle rests where it can be dragged both ways.
function develop() {
  const rest = 35;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return setSplit(rest);
  const started = performance.now();
  const current = job;
  const frame = (now) => {
    if (current !== job || stage.dataset.touched) return;
    const t = Math.min((now - started) / 1100, 1);
    setSplit(100 - (100 - rest) * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function draw(id, image) {
  const canvas = $(id);
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext('2d').drawImage(image, 0, 0);
}

function showBefore(image) {
  draw('before', image);
  $('viewer').style.setProperty('--ratio', image.width / image.height);
  setSplit(100);
}

function showResult(grey, color) {
  draw('grey', grey);
  draw('color', color);
  setBusy(false);
  delete stage.dataset.touched;
  develop();
}

function setBusy(busy) {
  document.body.classList.toggle('busy', busy);
  $('save').disabled = busy;
}

function setStatus(text, fraction) {
  $('status').textContent = text;
  $('progress').hidden = fraction === undefined;
  if (fraction !== undefined) $('progress').value = fraction;
}

function markSample(id) {
  for (const button of $('samples').children) button.setAttribute('aria-pressed', button.dataset.id === id);
}

// --- examples, colorized ahead of time so the page works before the model is downloaded ---

async function loadImage(src) {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
}

async function openSample({ id, title }) {
  const current = ++job;
  markSample(id);
  const [before, color] = await Promise.all([loadImage(`samples/${id}.jpg`), loadImage(`samples/${id}-color.jpg`)]);
  if (current !== job) return;
  fileName = id;
  showBefore(before);
  setStatus(title);
  showResult(before, color);
}

// --- your own photo ---

async function openFile(file) {
  let photo;
  try {
    photo = await createImageBitmap(file);
  } catch {
    setStatus("Can't open that file. Try a JPEG, PNG or WebP.");
    return;
  }
  const scale = MAX_EDGE / Math.max(photo.width, photo.height);
  if (scale < 1) {
    photo = await createImageBitmap(photo, {
      resizeWidth: Math.round(photo.width * scale),
      resizeHeight: Math.round(photo.height * scale),
      resizeQuality: 'high',
    });
  }
  const current = ++job; // only now, so an unreadable file doesn't cancel the photo being colored
  fileName = file.name.replace(/\.[^.]+$/, '');
  markSample(null);
  setBusy(true);
  setStatus('Getting ready');
  showBefore(photo);
  worker.postMessage({ id: current, bitmap: photo }, [photo]);
}

worker.onmessage = ({ data }) => {
  if (data.type === 'done') {
    if (data.id !== job) return;
    setStatus(`Colored in ${(data.ms / 1000).toFixed(1)} seconds. Drag to compare.`);
    showResult(data.grey, data.color);
  } else if (data.type === 'error') {
    if (data.id !== job) return;
    setBusy(false);
    $('save').disabled = true;
    setStatus(`That didn't work: ${data.message}. Choose the photo again.`);
  } else if (document.body.classList.contains('busy')) {
    if (data.type === 'download') {
      const done = data.loaded / data.total;
      setStatus(`Downloading the model, ${Math.round(done * 100)}% of ${Math.round(data.total / 1e6)} MB`, done);
    }
    if (data.type === 'prepare') setStatus('Starting the model');
    if (data.type === 'colorize') {
      setStatus(data.backend === 'webgpu' ? 'Coloring your photo' : "Coloring your photo. This can take a minute.");
    }
  }
};

// --- controls ---

$('split').addEventListener('input', (event) => {
  stage.dataset.touched = true;
  setSplit(event.target.value);
});

$('strength').addEventListener('input', ({ target }) => {
  stage.style.setProperty('--strength', target.value / 100);
  $('strength-value').textContent = `${target.value}%`;
});

$('choose').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', ({ target }) => {
  if (target.files[0]) openFile(target.files[0]);
  target.value = ''; // picking the same file again should still fire
});

$('save').addEventListener('click', () => {
  const canvas = document.createElement('canvas');
  canvas.width = $('color').width;
  canvas.height = $('color').height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage($('grey'), 0, 0);
  ctx.globalAlpha = $('strength').value / 100;
  ctx.drawImage($('color'), 0, 0);
  canvas.toBlob((blob) => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `${fileName}-color.jpg`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, 'image/jpeg', 0.95);
});

addEventListener('dragover', (event) => {
  event.preventDefault();
  document.body.classList.add('dropping');
});
addEventListener('dragleave', (event) => {
  if (!event.relatedTarget) document.body.classList.remove('dropping');
});
addEventListener('drop', (event) => {
  event.preventDefault();
  document.body.classList.remove('dropping');
  if (event.dataTransfer.files[0]) openFile(event.dataTransfer.files[0]);
});
addEventListener('paste', (event) => {
  if (event.clipboardData.files[0]) openFile(event.clipboardData.files[0]);
});

for (const sample of SAMPLES) {
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.id = sample.id;
  const thumb = new Image();
  thumb.src = `samples/${sample.id}.jpg`;
  thumb.alt = sample.title;
  button.append(thumb);
  button.addEventListener('click', () => openSample(sample));
  $('samples').append(button);
}
openSample(SAMPLES[0]);
