// Document Denoiser frontend — multi-file batches, async jobs, downloads.
// Backend URL comes from window.API_URL, which nginx injects at container start
// (see frontend/entrypoint.sh + nginx.conf.template). Fallback: same origin /api.
(function () {
  const API_BASE = (window.API_URL || '/api').replace(/\/+$/, '');

  const fileInput = document.getElementById('fileInput');
  const dropzone = document.getElementById('dropzone');
  const denoiseBtn = document.getElementById('denoiseBtn');
  const resetBtn = document.getElementById('resetBtn');
  const zipBtn = document.getElementById('zipBtn');
  const modeSel = document.getElementById('modeSel');
  const statusEl = document.getElementById('status');
  const queueEl = document.getElementById('queue');
  const selCount = document.getElementById('selCount');
  const progressEl = document.getElementById('progress');
  const progressBar = progressEl.querySelector('.bar');
  const progressLabel = progressEl.querySelector('.plabel');
  const deviceBadge = document.getElementById('deviceBadge');

  const MAX_MB = 10;
  const SYNC_LIMIT = 4;        // <= this many files: wait synchronously
  const ALLOWED = ['png', 'jpg', 'jpeg', 'bmp', 'webp', 'tif', 'tiff'];

  let items = [];              // {id, file, url, el, imgEls, status, result}
  let lastJobId = null;
  let lbIndex = -1;

  // ------------------------------------------------------------------ utils
  function setStatus(msg, kind) {
    statusEl.textContent = msg || '';
    statusEl.className = 'status' + (kind ? ' ' + kind : '');
  }

  function setProgress(done, total) {
    if (total <= 0) { progressEl.classList.add('hidden'); return; }
    progressEl.classList.remove('hidden');
    const pct = Math.round((done / total) * 100);
    progressBar.style.width = pct + '%';
    progressLabel.textContent = `${done}/${total} processed (${pct}%)`;
  }

  const fmtKB = b => b == null ? '—' : (b / 1024).toFixed(1) + ' KB';

  // ------------------------------------------------------------- selection UI
  function addFiles(files) {
    const accepted = [];
    for (const f of files) {
      const ext = (f.name.split('.').pop() || '').toLowerCase();
      if (!ALLOWED.includes(ext)) {
        setStatus(`Skipped "${f.name}": unsupported type .${ext}`, 'error');
        continue;
      }
      if (f.size > MAX_MB * 1024 * 1024) {
        setStatus(`Skipped "${f.name}": ${(f.size / 1e6).toFixed(1)} MB > ${MAX_MB} MB`, 'error');
        continue;
      }
      accepted.push(f);
    }
    if (!accepted.length) return;
    for (const f of accepted) queueEl.appendChild(makeCard(f));
    updateButtons();
    setStatus(`${items.length} image(s) selected. Press Denoise.`);
  }

  function makeCard(file) {
    const id = 'it' + Math.random().toString(36).slice(2, 9);
    const el = document.createElement('article');
    el.className = 'card item pending';
    el.innerHTML = `
      <div class="item-head">
        <span class="fname" title="${file.name}">${file.name}</span>
        <button class="rm" title="Remove">✕</button>
      </div>
      <div class="pair">
        <figure><figcaption>original</figcaption>
          <img class="orig" alt=""></figure>
        <figure><figcaption>result</figcaption>
          <div class="resbox"><img class="res hidden" alt="">
            <span class="spinner hidden"></span>
            <span class="ph">waiting…</span></div>
        </figure>
      </div>
      <div class="item-meta"></div>
      <div class="item-actions">
        <button class="btn small ghost view" disabled>🔍 Compare</button>
        <a class="btn small primary dl hidden" download>⬇ Download PNG</a>
      </div>`;
    const origImg = el.querySelector('.orig');
    const url = URL.createObjectURL(file);
    origImg.src = url;
    el.querySelector('.rm').addEventListener('click', () => {
      URL.revokeObjectURL(url);
      items = items.filter(i => i.id !== id);
      el.remove();
      updateButtons();
    });
    const it = {
      id, file, url, el,
      origUrl: url,
      resImg: el.querySelector('.res'),
      ph: el.querySelector('.ph'),
      spinner: el.querySelector('.spinner'),
      meta: el.querySelector('.item-meta'),
      viewBtn: el.querySelector('.view'),
      dlBtn: el.querySelector('.dl'),
      status: 'pending', result: null,
    };
    it.viewBtn.addEventListener('click', () => openLightbox(id));
    items.push(it);
    return el;
  }

  function updateButtons() {
    denoiseBtn.disabled = items.length === 0 ||
      items.some(i => i.status === 'running');
    resetBtn.disabled = items.length === 0;
    selCount.textContent = items.length > 1 ? ` (${items.length})` : '';
    zipBtn.disabled = !items.some(i => i.status === 'done');
  }

  function markRunning(it) {
    it.status = 'running';
    it.el.classList.remove('pending', 'done', 'error');
    it.el.classList.add('running');
    it.ph.textContent = 'processing…';
    it.spinner.classList.remove('hidden');
  }

  function markDone(it, r) {
    it.status = 'done';
    it.result = r;
    it.el.classList.remove('pending', 'running', 'error');
    it.el.classList.add('done');
    it.spinner.classList.add('hidden');
    it.ph.classList.add('hidden');
    it.resImg.src = 'data:image/png;base64,' + r.image_base64;
    it.resImg.classList.remove('hidden');
    it.meta.textContent =
      `${(r.output_size || []).join('×')} px · ${r.patches || 1} patch(es) · ` +
      `${r.processing_time_s ?? r.time_s ?? '?'} s · ${fmtKB(r.result_size_bytes)}`;
    if (r.download_url) {
      it.dlBtn.href = apiHref(r.download_url);
    } else {
      // fall back to a client-side blob built from base64
      const bin = atob(r.image_base64);
      const bytes = Uint8Array.from(bin, c => c.charCodeAt(0));
      it.dlBtn.href = URL.createObjectURL(
        new Blob([bytes], { type: 'image/png' }));
    }
    it.dlBtn.download = it.file.name.replace(/\.[^.]+$/, '') + '_denoised.png';
    it.dlBtn.classList.remove('hidden');
    it.viewBtn.disabled = false;
  }

  function markError(it, msg) {
    it.status = 'error';
    it.el.classList.remove('pending', 'running', 'done');
    it.el.classList.add('error');
    it.spinner.classList.add('hidden');
    it.ph.textContent = 'failed';
    it.meta.textContent = '⚠ ' + msg;
  }

  function apiHref(path) {
    return path.startsWith('/') ? API_BASE + path : path;
  }

  // ------------------------------------------------------------ upload flows
  denoiseBtn.addEventListener('click', async () => {
    const pending = items.filter(i => i.status === 'pending' || i.status === 'error');
    if (!pending.length) return;
    denoiseBtn.disabled = true;
    resetBtn.disabled = true;
    zipBtn.disabled = true;
    pending.forEach(markRunning);
    setProgress(0, pending.length);
    const mode = modeSel.value;
    try {
      if (pending.length <= SYNC_LIMIT) {
        await runSyncBatch(pending, mode);
      } else {
        await runAsyncJob(pending, mode);
      }
      const ok = pending.filter(i => i.status === 'done').length;
      setStatus(`Finished: ${ok}/${pending.length} images denoised`, ok ? 'ok' : 'error');
    } catch (err) {
      setStatus('Error: ' + err.message, 'error');
      pending.forEach(i => { if (i.status === 'running') markError(i, err.message); });
    } finally {
      setProgress(0, 0);
      updateButtons();
    }
  });

  async function buildForm(list) {
    const fd = new FormData();
    for (const it of list) fd.append('files', it.file, it.file.name);
    return fd;
  }

  async function runSyncBatch(list, mode) {
    const fd = await buildForm(list);
    const resp = await fetch(`${API_BASE}/denoise/batch?mode=${mode}`,
      { method: 'POST', body: fd });
    if (!resp.ok) throw new Error(await errorText(resp));
    const data = await resp.json();
    if (data.job_id) lastJobId = data.job_id;
    let done = 0;
    for (const [i, r] of data.results.entries()) {
      const it = list[i];
      if (r.status === 'ok') {
        r.processing_time_s = r.processing_time_s ?? null;
        markDone(it, r);
      } else {
        markError(it, r.detail || 'unknown error');
      }
      setProgress(++done, list.length);
    }
  }

  async function runAsyncJob(list, mode) {
    const fd = await buildForm(list);
    const resp = await fetch(`${API_BASE}/jobs?mode=${mode}`,
      { method: 'POST', body: fd });
    if (!resp.ok) throw new Error(await errorText(resp));
    const { job_id } = await resp.json();
    lastJobId = job_id;

    // poll until the job completes (results stay server-side for downloads)
    const started = Date.now();
    while (true) {
      await sleep(700);
      const r = await fetch(`${API_BASE}/jobs/${job_id}?include_base64=false`);
      if (!r.ok) throw new Error(await errorText(r));
      const job = await r.json();
      const byName = {};
      job.items.forEach(x => { byName[x.filename] = x; });
      let done = 0;
      for (const it of list) {
        const x = byName[it.file.name];
        if (!x) continue;
        if (x.status === 'done' && it.status === 'running') {
          // fetch the base64 payload lazily per finished item
          const full = await fetch(`${API_BASE}/jobs/${job_id}?include_base64=true`);
          const fj = await full.json();
          const fx = fj.items.find(y => y.id === x.id);
          markDone(it, fx);
        } else if (x.status === 'error' && it.status === 'running') {
          markError(it, x.error || 'server error');
        }
        if (it.status === 'done' || it.status === 'error') done++;
      }
      setProgress(done, list.length);
      if (['done', 'partial', 'failed'].includes(job.status)) break;
      if (Date.now() - started > 10 * 60 * 1000) throw new Error('Timed out waiting for job');
    }
  }

  async function errorText(resp) {
    try {
      const j = await resp.json();
      return j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail))
                      : `HTTP ${resp.status}`;
    } catch (_) { return `HTTP ${resp.status}`; }
  }

  const sleep = ms => new Promise(res => setTimeout(res, ms));

  // --------------------------------------------------------------- downloads
  zipBtn.addEventListener('click', async () => {
    if (!lastJobId) return;
    window.open(apiHref(`/jobs/${lastJobId}/zip`), '_blank');
  });

  // ---------------------------------------------------------- lightbox viewer
  const lb = document.getElementById('lightbox');
  const lbOrig = document.getElementById('lbOrig');
  const lbRes = document.getElementById('lbRes');
  const lbTitle = document.getElementById('lbTitle');
  const lbPos = document.getElementById('lbPos');
  const lbDl = document.getElementById('lbDl');

  function openLightbox(itemId) {
    const idx = items.findIndex(i => i.id === itemId);
    if (idx < 0) return;
    lbIndex = idx;
    renderLightbox();
    lb.showModal();
  }

  function renderLightbox() {
    const done = items.map((i, n) => [i, n]).filter(([i]) => i.status === 'done');
    if (!done.length) { lb.close(); return; }
    let pos = done.findIndex(([i]) => i.id === items[lbIndex]?.id);
    if (pos < 0) pos = 0;
    const [it] = done[pos];
    lbTitle.textContent = it.file.name;
    lbPos.textContent = `${pos + 1} / ${done.length}`;
    lbOrig.src = it.origUrl;
    lbRes.src = it.resImg.src;
    lbDl.onclick = () => { it.dlBtn.click(); };
    document.getElementById('lbPrev').onclick = () => {
      lbIndex = items.indexOf(done[(pos - 1 + done.length) % done.length][0]);
      renderLightbox();
    };
    document.getElementById('lbNext').onclick = () => {
      lbIndex = items.indexOf(done[(pos + 1) % done.length][0]);
      renderLightbox();
    };
  }

  document.getElementById('lbClose').addEventListener('click', () => lb.close());
  lb.addEventListener('click', e => { if (e.target === lb) lb.close(); });
  document.addEventListener('keydown', e => {
    if (!lb.open) return;
    if (e.key === 'Escape') lb.close();
    if (e.key === 'ArrowRight') document.getElementById('lbNext').click();
    if (e.key === 'ArrowLeft') document.getElementById('lbPrev').click();
  });

  // ------------------------------------------------------------- input wiring
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') fileInput.click();
  });
  fileInput.addEventListener('change', () => {
    addFiles([...fileInput.files]);
    fileInput.value = '';
  });

  ['dragenter', 'dragover'].forEach(ev =>
    dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add('hover'); }));
  ['dragleave', 'drop'].forEach(ev =>
    dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove('hover'); }));
  dropzone.addEventListener('drop', e => {
    if (e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]);
  });

  resetBtn.addEventListener('click', () => {
    items.forEach(i => URL.revokeObjectURL(i.origUrl));
    items = [];
    queueEl.innerHTML = '';
    lastJobId = null;
    setStatus('');
    setProgress(0, 0);
    updateButtons();
  });

  // ----------------------------------------------------- health / device badge
  fetch(`${API_BASE}/health`).then(r => r.json()).then(h => {
    deviceBadge.textContent = `device: ${h.device}`;
    deviceBadge.title = `workers: ${h.workers ?? '?'}, patch: ${h.defaults?.patch_size ?? '?'}px`;
    if (!h.model_loaded) setStatus('⚠ Backend is up but model weights are not loaded.', 'error');
  }).catch(() => {
    deviceBadge.textContent = 'device: offline';
    setStatus('⚠ Cannot reach the backend API.', 'error');
  });
})();
