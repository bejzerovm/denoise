// Document Denoiser frontend.
// Backend URL comes from window.API_URL, which nginx injects at container start
// (see frontend/entrypoint.sh + nginx.conf.template). Fallback: same origin /api.
(function () {
  const API_BASE = (window.API_URL || '/api').replace(/\/+$/, '');

  const fileInput = document.getElementById('fileInput');
  const fileName = document.getElementById('fileName');
  const denoiseBtn = document.getElementById('denoiseBtn');
  const resetBtn = document.getElementById('resetBtn');
  const statusEl = document.getElementById('status');
  const origImg = document.getElementById('origImg');
  const resImg = document.getElementById('resImg');
  const metaEl = document.getElementById('meta');

  const MAX_MB = 10;
  let currentFile = null;

  function setStatus(msg, kind) {
    statusEl.textContent = msg || '';
    statusEl.className = 'status' + (kind ? ' ' + kind : '');
  }

  function showImage(img, src) {
    img.src = src;
    img.classList.add('loaded');
    img.parentElement.classList.add('has-img');
  }

  function clearImages() {
    [origImg, resImg].forEach(i => { i.removeAttribute('src'); i.classList.remove('loaded'); });
    document.querySelectorAll('.imgbox').forEach(b => b.classList.remove('has-img'));
  }

  fileInput.addEventListener('change', () => {
    const f = fileInput.files[0];
    resetBtn.disabled = true;
    metaEl.classList.add('hidden');
    if (!f) { currentFile = null; denoiseBtn.disabled = true; clearImages(); fileName.textContent = 'Choose an image…'; return; }
    const ext = (f.name.split('.').pop() || '').toLowerCase();
    if (!['png','jpg','jpeg','bmp','webp','tif','tiff'].includes(ext)) {
      setStatus(`Unsupported file type ".${ext}". Use PNG, JPG, BMP, WEBP or TIFF.`, 'error');
      currentFile = null; denoiseBtn.disabled = true; return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setStatus(`File is too large (${(f.size/1e6).toFixed(1)} MB). Limit: ${MAX_MB} MB.`, 'error');
      currentFile = null; denoiseBtn.disabled = true; return;
    }
    currentFile = f;
    fileName.textContent = f.name;
    denoiseBtn.disabled = false;
    setStatus('');
    clearImages();
    showImage(origImg, URL.createObjectURL(f));
  });

  // Drag & drop onto the page
  ['dragover', 'drop'].forEach(ev => document.body.addEventListener(ev, e => {
    e.preventDefault();
    if (ev === 'drop' && e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      fileInput.dispatchEvent(new Event('change'));
    }
  }));

  denoiseBtn.addEventListener('click', async () => {
    if (!currentFile) return;
    denoiseBtn.disabled = true;
    resetBtn.disabled = true;
    setStatus('Processing… this may take a few seconds', 'busy');
    metaEl.classList.add('hidden');

    const fd = new FormData();
    fd.append('file', currentFile, currentFile.name);
    const t0 = performance.now();

    try {
      const resp = await fetch(`${API_BASE}/denoise?format=json`, { method: 'POST', body: fd });
      const dt = ((performance.now() - t0) / 1000).toFixed(2);

      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try { const j = await resp.json(); detail = j.detail || JSON.stringify(j); } catch (_) {}
        throw new Error(detail);
      }
      const data = await resp.json();
      showImage(resImg, 'data:image/png;base64,' + data.image_base64);
      setStatus(`Done in ${dt}s (${data.processing_time_s}s on server)`, 'ok');
      renderMeta(data);
    } catch (err) {
      setStatus('Error: ' + err.message, 'error');
    } finally {
      denoiseBtn.disabled = !currentFile;
      resetBtn.disabled = false;
    }
  });

  resetBtn.addEventListener('click', () => {
    fileInput.value = '';
    currentFile = null;
    fileName.textContent = 'Choose an image…';
    denoiseBtn.disabled = true;
    resetBtn.disabled = true;
    clearImages();
    setStatus('');
    metaEl.classList.add('hidden');
  });

  function renderMeta(d) {
    const rows = [
      ['Model device', d.device],
      ['Fed to model', (d.input_size || []).join(' × ') + ' px'],
      ['Output size', (d.output_size || []).join(' × ') + ' px'],
      ['Server time', d.processing_time_s + ' s'],
      ['Upload size', (d.original_size_bytes / 1024).toFixed(1) + ' KB'],
      ['Result size', (d.result_size_bytes / 1024).toFixed(1) + ' KB'],
    ];
    metaEl.innerHTML = '<h3>Response metadata</h3><dl>' +
      rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('') + '</dl>';
    metaEl.classList.remove('hidden');
  }

  // Health ping on load — nice UX hint if backend/weights are down
  fetch(`${API_BASE}/health`).then(r => r.json()).then(h => {
    if (!h.model_loaded) setStatus('⚠ Backend is up but model weights are not loaded.', 'error');
  }).catch(() => setStatus('⚠ Cannot reach the backend API.', 'error'));
})();
