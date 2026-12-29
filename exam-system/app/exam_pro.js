'use strict';
(function(){
  const $ = id => document.getElementById(id);
  let attachedDataUrl = '';
  let lastOcrText = '';
  let camStream = null;
  let tplTimer = null;

  // Batch exam state
  let uploadBatchId = '';
  let uploadedPages = [];
  let draftGroups = [];
  let draftQuestions = [];
  let activeRunBatchId = '';
  let lastBatchSnap = null;
  let batchCamStream = null;
  let batchTableCollapsed = false;
  let batchPollBusy = false;

  const natSort = new Intl.Collator(undefined, {numeric: true, sensitivity: 'base'});

  function escHtml(s){
    return String(s ?? '').replace(/[<>&"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
  }

  function toast(msg){
    if (typeof tell === 'function') tell(msg);
  }

  // Expose helper for main.js single-question task submission
  window.getAttachedExamImage = function(){
    if (!attachedDataUrl) return '';
    const chk = $('useVlmImg');
    return (!chk || chk.checked) ? attachedDataUrl : '';
  };

  // ---- 1. Dual-Engine & Thinking Gear Live Switcher ----
  async function refreshEngineStatus(){
    if (location.protocol === 'file:') return;
    try {
      const st = await fetch('/api/exam_status').then(r => r.json());
      const sel = $('profileSelect');
      if (sel && st.selected && document.activeElement !== sel) {
        sel.value = st.selected;
      }
      const dot = $('engineDot');
      if (dot) {
        if (st.selected !== 'QWEN_4B' && st.omlxState === 'ready' && st.omlxAlive) {
          dot.style.color = '#10b981';
          dot.title = 'Inkling 2 Mini (oMLX Metal) 已驻留内存就绪';
        } else if (st.selected !== 'QWEN_4B' && (st.omlxState === 'starting' || st.omlxState === 'warming')) {
          dot.style.color = '#f59e0b';
          dot.title = '正在预热加载 Inkling 2 Mini 权重至统一内存…';
        } else if (st.hasQwen4B) {
          dot.style.color = '#3b82f6';
          dot.title = '本地推理引擎就绪';
        } else {
          dot.style.color = '#94a3b8';
        }
      }
    } catch {}
  }

  const profSel = $('profileSelect');
  if (profSel) {
    profSel.addEventListener('change', async () => {
      const val = profSel.value;
      try {
        const res = await fetch('/api/exam_profile', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({profile: val})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '切换失败');
        toast('已切换为：' + (data.profile?.label || val));
        refreshEngineStatus();
      } catch (err) {
        toast(err.message || '切换模型档位失败');
        refreshEngineStatus();
      }
    });
  }

  // ---- 2. Paper-Exam 0.05s Fuzzy Code Mother-Template Search ----
  const tplInput = $('tplInput');
  const tplDrop = $('tplDropdown');

  async function queryTemplates(q){
    if (location.protocol === 'file:' || !tplDrop) return;
    try {
      const res = await fetch('/api/templates?' + new URLSearchParams({q})).then(r => r.json());
      const items = res.items || [];
      if (!items.length) {
        tplDrop.innerHTML = '<div class="tpl-empty">未匹配到代码母本，请换个函数名或关键字（如 softmax / Gelu / Kernel / Picture）</div>';
        tplDrop.hidden = false;
        return;
      }
      tplDrop.innerHTML = items.map((it, idx) => {
        const preview = String(it.code || '').split('\n').slice(0, 3).join('  ').slice(0, 110);
        return `<button type="button" class="tpl-row" data-idx="${idx}">
          <div class="tpl-head"><span class="tag blue">${escHtml(it.category)}</span><strong>${escHtml(it.title)}</strong></div>
          <code>${escHtml(preview)}</code>
        </button>`;
      }).join('');
      tplDrop.hidden = false;
      tplDrop.querySelectorAll('.tpl-row').forEach(btn => {
        btn.onclick = () => {
          const picked = items[Number(btn.dataset.idx)];
          if (picked && $('sharedCtx')) {
            $('sharedCtx').value = picked.code;
            if ($('ctxWrap')) $('ctxWrap').open = true;
            $('sharedCtx').dispatchEvent(new Event('input'));
            $('sharedCtx').focus();
            tplDrop.hidden = true;
            toast('已一键填入代码母本：' + picked.title + '（若有参数变化请直接修改数字）');
          }
        };
      });
    } catch {}
  }

  if (tplInput && tplDrop) {
    tplInput.addEventListener('focus', () => queryTemplates(tplInput.value.trim()));
    tplInput.addEventListener('input', () => {
      clearTimeout(tplTimer);
      tplTimer = setTimeout(() => queryTemplates(tplInput.value.trim()), 90);
    });
    document.addEventListener('click', e => {
      if (!e.target.closest('.pro-tpl-search')) tplDrop.hidden = true;
    });
  }

  // ---- 3. Image Resize + Raw DataURL Helpers ----
  function fileToRawDataUrl(blob){
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result || ''));
      fr.onerror = () => reject(new Error('读取文件失败'));
      fr.readAsDataURL(blob);
    });
  }

  function downscaleImageFile(blob, maxSide = 1600){
    return new Promise((resolve, reject) => {
      const name = String(blob.name || '').toLowerCase();
      const type = String(blob.type || '').toLowerCase();
      if (type.includes('pdf') || name.endsWith('.pdf') || name.endsWith('.heic') || name.endsWith('.heif')) {
        fileToRawDataUrl(blob).then(resolve, reject);
        return;
      }
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        let w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
        if (w > maxSide || h > maxSide) {
          const r = maxSide / Math.max(w, h);
          w = Math.round(w * r);
          h = Math.round(h * r);
        }
        const cv = document.createElement('canvas');
        cv.width = w; cv.height = h;
        const ctx = cv.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        resolve(cv.toDataURL('image/jpeg', 0.85));
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        // Fallback to raw bytes so macOS ImageIO / Vision decodes native formats (e.g. TIFF/HEIC)
        fileToRawDataUrl(blob).then(resolve, reject);
      };
      img.src = url;
    });
  }

  async function handleImageDataUrl(dataUrl, targetBox = 'auto'){
    attachedDataUrl = dataUrl;
    lastOcrText = '';
    if ($('imgThumb')) $('imgThumb').src = dataUrl;
    if ($('imgAttachment')) $('imgAttachment').hidden = false;
    toast('正在调用本机 Apple Vision 离线识别图中文字与代码…');
    try {
      const res = await fetch('/api/ocr', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({image: dataUrl})
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'OCR 失败');
      lastOcrText = (data.text || '').trim();
      if (!lastOcrText) {
        toast('未提取到明显文字，已保留原图供 Inkling 多模态直接看图解答');
        return;
      }
      if (targetBox === 'ctx' && $('sharedCtx')) {
        $('sharedCtx').value = ($('sharedCtx').value ? $('sharedCtx').value + '\n' : '') + lastOcrText;
        if ($('ctxWrap')) $('ctxWrap').open = true;
        $('sharedCtx').dispatchEvent(new Event('input'));
        toast('离线 OCR 完成，已填入【公共代码框】并挂载原图');
      } else if (targetBox === 'q' || (targetBox === 'auto' && !$('q').value.trim())) {
        $('q').value = lastOcrText;
        $('q').dispatchEvent(new Event('input'));
        $('q').focus();
        toast('离线 OCR 完成，已填入【题干框】（请核对符号后按 Enter 解答）');
      } else {
        toast('离线 OCR 已完成，可点「OCR→题干」或「OCR→代码框」插入');
      }
    } catch (err) {
      toast('OCR 提示：' + (err.message || '请直接使用原图多模态解答'));
    }
  }

  if ($('btnUploadImg') && $('imgFileInput')) {
    $('btnUploadImg').onclick = () => $('imgFileInput').click();
    $('imgFileInput').onchange = async e => {
      const files = Array.from(e.target.files || []);
      e.target.value = '';
      if (!files.length) return;
      const hasPdf = files.some(f => f.type === 'application/pdf' || /\.pdf$/i.test(f.name || ''));
      if (files.length > 1 || hasPdf) {
        await openBatchModal();
        await importFilesIntoBatch(files);
        return;
      }
      const durl = await downscaleImageFile(files[0]);
      await handleImageDataUrl(durl, 'auto');
    };
  }

  // Cmd+V Clipboard Image Paste directly into #q or #sharedCtx
  document.addEventListener('paste', async e => {
    if ($('batchModal')?.open) return;
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const it of items) {
      if (it.type && it.type.startsWith('image/')) {
        e.preventDefault();
        const blob = it.getAsFile();
        if (!blob) return;
        const target = (document.activeElement === $('sharedCtx')) ? 'ctx' : 'auto';
        const durl = await downscaleImageFile(blob);
        await handleImageDataUrl(durl, target);
        return;
      }
    }
  });

  if ($('ocrToQ')) $('ocrToQ').onclick = () => {
    if (!lastOcrText) return toast('暂无识别文本');
    $('q').value = ($('q').value.trim() ? $('q').value.trim() + '\n' : '') + lastOcrText;
    $('q').dispatchEvent(new Event('input'));
    $('q').focus();
  };
  if ($('ocrToCtx')) $('ocrToCtx').onclick = () => {
    if (!lastOcrText) return toast('暂无识别文本');
    $('sharedCtx').value = ($('sharedCtx').value.trim() ? $('sharedCtx').value.trim() + '\n' : '') + lastOcrText;
    if ($('ctxWrap')) $('ctxWrap').open = true;
    $('sharedCtx').dispatchEvent(new Event('input'));
  };
  if ($('clearImg')) $('clearImg').onclick = () => {
    attachedDataUrl = '';
    lastOcrText = '';
    if ($('imgAttachment')) $('imgAttachment').hidden = true;
    toast('已移除附图');
  };

  // Detect accidental multi-question / full-exam paste into #q
  function checkMultiQuestionPaste(){
    const tip = $('multiPasteTip');
    const qEl = $('q');
    if (!tip || !qEl) return;
    const txt = qEl.value || '';
    const qHeaders = (txt.match(/^\s*(?:\d{1,3}\s*[.、．]|第\s*\d{1,3}\s*题|(?:Question|Q)\s*\d{1,3}\b)/gim) || []).length;
    tip.hidden = !(qHeaders >= 3 || txt.length > 2200);
  }
  if ($('q')) {
    $('q').addEventListener('input', checkMultiQuestionPaste);
  }
  if ($('btnSplitPasted')) {
    $('btnSplitPasted').onclick = async () => {
      const txt = ($('q')?.value || '').trim();
      if (!txt) return;
      await openBatchModal();
      if ($('batchRawBox')) $('batchRawBox').hidden = false;
      if ($('batchRawText')) $('batchRawText').value = txt;
      $('q').value = '';
      checkMultiQuestionPaste();
      syncSplitButtonState();
      await runBatchSplit();
    };
  }

  // ---- 4. MacBook Built-in Camera Single-Question Snap ----
  function stopCamera(){
    if (camStream) {
      camStream.getTracks().forEach(t => t.stop());
      camStream = null;
    }
    if ($('camVideo')) $('camVideo').srcObject = null;
  }

  if ($('btnCamera') && $('camModal')) {
    $('btnCamera').onclick = async () => {
      try {
        camStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false
        });
        $('camVideo').srcObject = camStream;
        $('camModal').showModal();
      } catch {
        toast('无法打开摄像头（请检查浏览器相机权限，或改用截图粘贴/传图）');
      }
    };
    $('closeCam').onclick = () => { stopCamera(); $('camModal').close(); };
    $('camModal').addEventListener('close', stopCamera);

    const snap = async (dest) => {
      const vid = $('camVideo');
      if (!vid || !vid.videoWidth) return;
      const cv = document.createElement('canvas');
      const r = Math.min(1, 1600 / Math.max(vid.videoWidth, vid.videoHeight));
      cv.width = Math.round(vid.videoWidth * r);
      cv.height = Math.round(vid.videoHeight * r);
      cv.getContext('2d').drawImage(vid, 0, 0, cv.width, cv.height);
      const durl = cv.toDataURL('image/jpeg', 0.88);
      stopCamera();
      $('camModal').close();
      await handleImageDataUrl(durl, dest);
    };
    if ($('snapToQ')) $('snapToQ').onclick = () => snap('q');
    if ($('snapToCtx')) $('snapToCtx').onclick = () => snap('ctx');
  }

  // =========================================================================
  // 5. Solution B: 30-Page Paper-Exam Batch Split & Isolated-Context Queue
  // =========================================================================
  async function batchApi(path, body = null){
    const opts = body !== null
      ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}
      : {};
    const res = await fetch('/api/batch/' + path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || '批量处理请求失败');
    return data;
  }

  async function ensureUploadSession(){
    if (uploadBatchId) return uploadBatchId;
    const res = await batchApi('init', {});
    uploadBatchId = res.batch_id;
    uploadedPages = [];
    return uploadBatchId;
  }

  function stopBatchCamera(){
    if (batchCamStream) {
      batchCamStream.getTracks().forEach(t => t.stop());
      batchCamStream = null;
    }
    if ($('batchCamVideo')) $('batchCamVideo').srcObject = null;
    if ($('batchCamBox')) $('batchCamBox').hidden = true;
  }

  function syncSplitButtonState(){
    const hasPages = uploadedPages.length > 0;
    const hasRaw = Boolean(($('batchRawText')?.value || '').trim());
    if ($('btnRunSplit')) $('btnRunSplit').disabled = !(hasPages || hasRaw);
    if ($('btnBatchReset')) $('btnBatchReset').hidden = !hasPages;
  }

  function renderPagesStrip(){
    const strip = $('batchPagesStrip');
    if (!strip) return;
    if (!uploadedPages.length) {
      strip.hidden = true;
      strip.innerHTML = '';
      syncSplitButtonState();
      return;
    }
    strip.hidden = false;
    strip.innerHTML = uploadedPages.map(p => `
      <div class="bpage-card" title="${escHtml(p.source_name || '')} · 识别 ${p.char_count || 0} 字">
        ${p.image_url ? `<img src="${escHtml(p.image_url)}" alt="P${p.page_num}" data-zoom-src="${escHtml(p.image_url)}">` : '<div style="height:74px;display:flex;align-items:center;justify-content:center;background:#f1f5f9">文本页</div>'}
        <button type="button" class="bpage-del" data-del-page="${p.page_num}" title="移除此页">×</button>
        <div class="bpage-meta"><span>P${p.page_num}</span><span>${p.char_count || 0}字</span></div>
      </div>
    `).join('');

    strip.querySelectorAll('[data-zoom-src]').forEach(img => {
      img.onclick = () => {
        if ($('large') && $('zoom')) {
          $('large').classList.remove('full');
          $('large').src = img.dataset.zoomSrc;
          $('zoom').showModal();
        }
      };
    });
    strip.querySelectorAll('[data-del-page]').forEach(btn => {
      btn.onclick = async () => {
        const pnum = Number(btn.dataset.delPage);
        if (!uploadBatchId || !pnum) return;
        const res = await batchApi('delete_page', {batch_id: uploadBatchId, page_num: pnum});
        uploadedPages = res.pages || [];
        if ($('batchOcrProgress')) $('batchOcrProgress').textContent = uploadedPages.length ? `已就绪 ${uploadedPages.length} 页试卷` : '尚未导入试卷页';
        renderPagesStrip();
      };
    });
    syncSplitButtonState();
  }

  async function openBatchModal(){
    if (location.protocol === 'file:' || !$('batchModal')) return;
    if ($('profileSelect') && $('batchProfileSelect')) {
      $('batchProfileSelect').value = $('profileSelect').value;
    }
    syncSplitButtonState();
    if (!$('batchModal').open) $('batchModal').showModal();
  }

  async function importFilesIntoBatch(fileList){
    const files = Array.from(fileList || []).sort((a, b) => natSort.compare(a.name || '', b.name || ''));
    if (!files.length) return;
    const bid = await ensureUploadSession();
    const statEl = $('batchOcrProgress');
    if ($('btnRunSplit')) $('btnRunSplit').disabled = true;

    try {
      const pdfs = files.filter(f => f.type === 'application/pdf' || /\.pdf$/i.test(f.name || ''));
      const imgs = files.filter(f => !pdfs.includes(f));

      for (let i = 0; i < pdfs.length; i++) {
        const f = pdfs[i];
        if (statEl) statEl.textContent = `正在离线并行识图 PDF (${f.name})…`;
        const durl = await fileToRawDataUrl(f);
        const res = await batchApi('add_file', {
          batch_id: bid,
          files: [{name: f.name, data_url: durl}]
        });
        uploadedPages.push(...(res.added_pages || []));
        renderPagesStrip();
      }

      const CHUNK = 4;
      for (let i = 0; i < imgs.length; i += CHUNK) {
        const slice = imgs.slice(i, i + CHUNK);
        if (statEl) statEl.textContent = `正在离线 Apple Vision 识图：第 ${Math.min(i + 1, imgs.length)}~${Math.min(i + slice.length, imgs.length)} / ${imgs.length} 张…`;
        const payloadFiles = await Promise.all(slice.map(async f => ({
          name: f.name,
          data_url: await downscaleImageFile(f, 1600)
        })));
        const res = await batchApi('add_file', {batch_id: bid, files: payloadFiles});
        uploadedPages.push(...(res.added_pages || []));
        renderPagesStrip();
      }

      if (statEl) statEl.textContent = `✅ 已离线识别 ${uploadedPages.length} 页试卷（0 大模型显存消耗）`;
      syncSplitButtonState();
      // Auto-run split right after upload finishes so user sees split questions immediately!
      await runBatchSplit();
    } catch (err) {
      if (statEl) statEl.textContent = '⚠️ 识图中断：' + (err.message || '请重试');
      toast(err.message || '批量识图失败');
      syncSplitButtonState();
    }
  }

  async function runBatchSplit(){
    const rawTxt = (!$('batchRawBox')?.hidden ? ($('batchRawText')?.value || '').trim() : '');
    if (!rawTxt && !uploadedPages.length) {
      toast('请先上传试卷照片/PDF，或粘贴整卷文本');
      return;
    }
    const btn = $('btnRunSplit');
    if (btn) { btn.disabled = true; btn.textContent = '正在跨页拆题与比对真题库…'; }
    try {
      const res = await batchApi('parse', rawTxt ? {raw_text: rawTxt} : {batch_id: uploadBatchId});
      draftGroups = (res.groups || []).map(g => ({...g}));
      draftQuestions = (res.questions || []).map(q => ({...q, enabled: true}));
      renderBatchReview(res);
      if ($('batchReviewWrap')) $('batchReviewWrap').hidden = false;
    } catch (err) {
      toast(err.message || '自动拆题失败');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = '✂️ 重新拆题 & 绑定公共代码 →'; }
    }
  }

  function renderBatchReview(){
    const enabledCnt = draftQuestions.filter(q => q.enabled !== false).length;
    const pastCnt = draftQuestions.filter(q => q.past_match).length;
    const figCnt = draftQuestions.filter(q => q.attach_page_image).length;

    if ($('batchSplitSummary')) {
      $('batchSplitSummary').innerHTML = `
        <div>
          <strong>✅ 已拆分为 ${draftQuestions.length} 道独立单题</strong>
          <span> · 公共代码/材料 <b>${draftGroups.length}</b> 组</span>
          <span> · 🎯 秒级预命中往年真题 <b>${pastCnt}</b> 道</span>
          <span> · 🖼️ 附图题 <b>${figCnt}</b> 道</span>
        </div>
        <small>后台入队后每题独立使用 ~3K Token 上下文，绝不累积撑爆</small>
      `;
    }
    if ($('batchGroupCountBadge')) {
      $('batchGroupCountBadge').textContent = `${draftGroups.length} 组`;
    }
    if ($('btnSubmitBatch')) {
      $('btnSubmitBatch').textContent = `🚀 启动后台独立上下文逐题解答（已选 ${enabledCnt} 题）`;
      $('btnSubmitBatch').disabled = enabledCnt === 0;
    }

    renderDraftGroups();
    renderDraftQuestions();
  }

  function renderDraftGroups(){
    const box = $('batchGroupsList');
    if (!box) return;
    if (!draftGroups.length) {
      box.innerHTML = '<div class="muted" style="font-size:13px">当前卷面未检测到独立跨题公共代码块（如有需要可点下方按钮手动新增并按题号范围绑定）。</div>';
      return;
    }
    box.innerHTML = draftGroups.map((g, gIdx) => {
      const bound = draftQuestions.filter(q => q.group_id === g.group_id).map(q => '#' + q.label);
      const tpl = g.matched_template;
      const rStart = g.range_start ?? '';
      const rEnd = g.range_end ?? '';
      return `
        <div class="bgrp-card" data-gidx="${gIdx}">
          <div class="apart">
            <div class="line">
              <span class="tag blue">${escHtml(g.group_id)}</span>
              <strong>${escHtml(g.title || '公共代码组')}</strong>
              <small class="muted">${bound.length ? '已绑定 ' + escHtml(bound.join(', ')) : '暂未绑定题目'}</small>
            </div>
            <div class="line tight">
              <span class="muted" style="font-size:12px">绑定题号范围:</span>
              <input type="number" class="bgrp-range-input" data-rstart="${gIdx}" value="${escHtml(rStart)}" placeholder="起"> ~
              <input type="number" class="bgrp-range-input" data-rend="${gIdx}" value="${escHtml(rEnd)}" placeholder="止">
              <button type="button" class="mini-btn" data-apply-range="${gIdx}">应用范围</button>
            </div>
          </div>
          ${tpl ? `<div class="line" style="margin-top:6px;font-size:12.5px;color:#047857">
            <span>✨ 匹配到课程干净代码母本：<b>${escHtml(tpl.title)}</b> (相似度 ${Math.round((tpl.score || 0) * 100)}%)</span>
            <button type="button" class="mini-btn" data-use-tpl="${gIdx}">一键替换为干净母本代码（请核对常数是否改字）</button>
          </div>` : ''}
          <textarea data-gcode="${gIdx}" rows="4">${escHtml(g.code || '')}</textarea>
        </div>
      `;
    }).join('');

    box.querySelectorAll('[data-gcode]').forEach(ta => {
      ta.oninput = () => {
        const g = draftGroups[Number(ta.dataset.gcode)];
        if (g) g.code = ta.value;
      };
    });
    box.querySelectorAll('[data-use-tpl]').forEach(btn => {
      btn.onclick = () => {
        const idx = Number(btn.dataset.useTpl);
        const g = draftGroups[idx];
        if (g && g.matched_template?.code) {
          g.code = g.matched_template.code;
          renderDraftGroups();
          toast('已替换为原版干净代码母本，请扫一眼卷面常数是否有改动');
        }
      };
    });
    box.querySelectorAll('[data-apply-range]').forEach(btn => {
      btn.onclick = () => {
        const idx = Number(btn.dataset.applyRange);
        const g = draftGroups[idx];
        if (!g) return;
        const sVal = Number(box.querySelector(`[data-rstart="${idx}"]`)?.value);
        const eVal = Number(box.querySelector(`[data-rend="${idx}"]`)?.value);
        if (!Number.isFinite(sVal) || !Number.isFinite(eVal) || sVal < 1 || eVal < sVal) {
          toast('请输入有效的起始与结束题号（例如 14 ~ 22）');
          return;
        }
        g.range_start = sVal;
        g.range_end = eVal;
        let hit = 0;
        draftQuestions.forEach(q => {
          const num = parseInt(String(q.label).split('.')[0], 10);
          if (Number.isFinite(num) && num >= sVal && num <= eVal) {
            q.group_id = g.group_id;
            hit++;
          } else if (q.group_id === g.group_id && Number.isFinite(num) && (num < sVal || num > eVal)) {
            q.group_id = '';
          }
        });
        renderBatchReview();
        toast(`已将 ${g.group_id} 绑定至题号 ${sVal}~${eVal}（共命中 ${hit} 题）`);
      };
    });
  }

  function renderDraftQuestions(){
    const listEl = $('batchQuestionsList');
    if (!listEl) return;
    const hasUploadedImages = uploadedPages.some(p => p.image_url);
    const typeLabel = t => ({single: '单选', multi: '多选', open: '主观/代码'}[t] || '题目');
    const typeClass = t => (t === 'multi' ? 'gold' : (t === 'single' ? 'blue' : 'gray'));

    listEl.innerHTML = draftQuestions.map((q, idx) => {
      const pgStr = (q.pages && q.pages.length > 1) ? `P${q.pages[0]}-P${q.pages[q.pages.length - 1]}` : `P${q.primary_page || 1}`;
      const pm = q.past_match;
      const grpOptions = `<option value="">无公共代码</option>` + draftGroups.map(g =>
        `<option value="${escHtml(g.group_id)}" ${q.group_id === g.group_id ? 'selected' : ''}>📎 ${escHtml(g.group_id)}: ${escHtml((g.title || '').slice(0, 22))}</option>`
      ).join('');
      return `
        <div class="bq-card ${q.enabled === false ? 'disabled' : ''}" data-qidx="${idx}">
          <div class="bq-head">
            <div class="line">
              <input type="checkbox" data-qenable="${idx}" ${q.enabled !== false ? 'checked' : ''} aria-label="勾选此题">
              <span>题号</span>
              <input type="text" class="bq-label-in" data-qlabel="${idx}" value="${escHtml(q.label)}">
              <span class="tag gray">${escHtml(pgStr)}</span>
              <span class="tag ${typeClass(q.q_type)}">${typeLabel(q.q_type)}${q.option_count ? '·' + q.option_count + '项' : ''}</span>
              ${q.negative ? '<span class="tag gold">选错误项</span>' : ''}
              ${pm ? `<span class="tag" title="${escHtml(pm.source + (pm.warn ? ' · ' + pm.warn : ''))}">🎯 往年真题: ${escHtml(pm.ans_raw)}${pm.warn ? ' ⚠️需辨析' : ''}</span>` : ''}
            </div>
            <div class="line tight">
              <select class="bq-grp-sel" data-qgrp="${idx}" title="选择挂载的公共代码">${grpOptions}</select>
              ${hasUploadedImages ? `<label class="vlm-chk" style="font-size:12px" title="勾选后将第 ${q.primary_page || 1} 页原图直传 Inkling BF16 视觉编码器（仅架构图/流程图题建议勾选）">
                <input type="checkbox" data-qimg="${idx}" ${q.attach_page_image ? 'checked' : ''}> 🖼️ 附P${q.primary_page || 1}原图
              </label>` : ''}
              ${idx > 0 ? `<button type="button" class="mini-btn" data-qmerge="${idx}" title="若此段是上一题被误拆出的后半截，一键合并回上一题">↑ 合并上题</button>` : ''}
            </div>
          </div>
          <textarea data-qtext="${idx}" rows="3">${escHtml(q.text || '')}</textarea>
        </div>
      `;
    }).join('');

    listEl.querySelectorAll('[data-qenable]').forEach(chk => {
      chk.onchange = () => {
        const idx = Number(chk.dataset.qenable);
        draftQuestions[idx].enabled = chk.checked;
        renderBatchReview();
      };
    });
    listEl.querySelectorAll('[data-qlabel]').forEach(inp => {
      inp.oninput = () => { draftQuestions[Number(inp.dataset.qlabel)].label = inp.value.trim(); };
    });
    listEl.querySelectorAll('[data-qgrp]').forEach(sel => {
      sel.onchange = () => {
        draftQuestions[Number(sel.dataset.qgrp)].group_id = sel.value;
        renderDraftGroups();
      };
    });
    listEl.querySelectorAll('[data-qimg]').forEach(chk => {
      chk.onchange = () => {
        draftQuestions[Number(chk.dataset.qimg)].attach_page_image = chk.checked;
      };
    });
    listEl.querySelectorAll('[data-qtext]').forEach(ta => {
      ta.oninput = () => { draftQuestions[Number(ta.dataset.qtext)].text = ta.value; };
    });
    listEl.querySelectorAll('[data-qmerge]').forEach(btn => {
      btn.onclick = () => {
        const idx = Number(btn.dataset.qmerge);
        if (idx <= 0 || idx >= draftQuestions.length) return;
        const prev = draftQuestions[idx - 1];
        const cur = draftQuestions[idx];
        prev.text = (prev.text || '').trimEnd() + '\n' + (cur.text || '').trimStart();
        const mergedPages = Array.from(new Set([...(prev.pages || []), ...(cur.pages || [])])).sort((a, b) => a - b);
        prev.pages = mergedPages;
        if (cur.attach_page_image) prev.attach_page_image = true;
        draftQuestions.splice(idx, 1);
        renderBatchReview();
        toast('已合并到上一题');
      };
    });
  }

  // Batch Modal Controls
  if ($('btnBatchExam')) {
    $('btnBatchExam').onclick = () => openBatchModal();
  }
  if ($('closeBatchModal')) {
    $('closeBatchModal').onclick = () => { stopBatchCamera(); $('batchModal')?.close(); };
  }
  if ($('batchModal')) {
    $('batchModal').addEventListener('close', stopBatchCamera);
  }
  if ($('btnBatchFiles') && $('batchFileInput')) {
    $('btnBatchFiles').onclick = () => $('batchFileInput').click();
    $('batchFileInput').onchange = async e => {
      const files = Array.from(e.target.files || []);
      e.target.value = '';
      if (files.length) await importFilesIntoBatch(files);
    };
  }
  if ($('btnBatchTextToggle') && $('batchRawBox')) {
    $('btnBatchTextToggle').onclick = () => {
      $('batchRawBox').hidden = !$('batchRawBox').hidden;
      if (!$('batchRawBox').hidden) $('batchRawText')?.focus();
      syncSplitButtonState();
    };
  }
  if ($('batchRawText')) {
    $('batchRawText').addEventListener('input', syncSplitButtonState);
  }
  if ($('btnBatchReset')) {
    $('btnBatchReset').onclick = async () => {
      uploadBatchId = '';
      uploadedPages = [];
      draftGroups = [];
      draftQuestions = [];
      if ($('batchReviewWrap')) $('batchReviewWrap').hidden = true;
      if ($('batchOcrProgress')) $('batchOcrProgress').textContent = '已清空试卷页';
      renderPagesStrip();
    };
  }
  if ($('btnRunSplit')) {
    $('btnRunSplit').onclick = () => runBatchSplit();
  }
  if ($('btnAddCustomGroup')) {
    $('btnAddCustomGroup').onclick = () => {
      const gid = 'G' + (draftGroups.length + 1);
      draftGroups.push({
        group_id: gid,
        title: '自定义公共代码 ' + gid,
        code: '',
        pages: [],
        range_start: null,
        range_end: null,
        matched_template: null
      });
      renderBatchReview();
    };
  }
  if ($('btnSelectAllQ')) {
    $('btnSelectAllQ').onclick = () => {
      const allOn = draftQuestions.every(q => q.enabled !== false);
      draftQuestions.forEach(q => { q.enabled = !allOn; });
      renderBatchReview();
    };
  }
  if ($('btnSelectUnmatchedQ')) {
    $('btnSelectUnmatchedQ').onclick = () => {
      draftQuestions.forEach(q => { q.enabled = !q.past_match; });
      renderBatchReview();
      toast('已仅勾选未命中往年真题的题目');
    };
  }

  // Continuous Page-Flipping Camera inside Batch Modal
  if ($('btnBatchCamToggle') && $('batchCamBox')) {
    $('btnBatchCamToggle').onclick = async () => {
      if (!$('batchCamBox').hidden) {
        stopBatchCamera();
        return;
      }
      try {
        batchCamStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false
        });
        $('batchCamVideo').srcObject = batchCamStream;
        $('batchCamBox').hidden = false;
      } catch {
        toast('无法打开摄像头，请检查浏览器相机权限或改用照片/PDF 导入');
      }
    };
  }
  if ($('btnBatchCamStop')) {
    $('btnBatchCamStop').onclick = stopBatchCamera;
  }

  async function snapBatchPage(){
    const vid = $('batchCamVideo');
    if (!vid || !vid.videoWidth) return;
    const cv = document.createElement('canvas');
    const r = Math.min(1, 1600 / Math.max(vid.videoWidth, vid.videoHeight));
    cv.width = Math.round(vid.videoWidth * r);
    cv.height = Math.round(vid.videoHeight * r);
    cv.getContext('2d').drawImage(vid, 0, 0, cv.width, cv.height);
    const durl = cv.toDataURL('image/jpeg', 0.86);
    const nextIdx = uploadedPages.length + 1;
    const statEl = $('batchOcrProgress');
    if (statEl) statEl.textContent = `📸 已拍第 ${nextIdx} 页，正在后台离线识图（可继续翻下一页连拍）…`;
    try {
      const bid = await ensureUploadSession();
      const res = await batchApi('add_file', {
        batch_id: bid,
        files: [{name: `camera_page_${nextIdx}.jpg`, data_url: durl}]
      });
      uploadedPages.push(...(res.added_pages || []));
      if (statEl) statEl.textContent = `✅ 已连拍并识别 ${uploadedPages.length} 页`;
      renderPagesStrip();
    } catch (err) {
      toast(err.message || '连拍识图失败');
    }
  }
  if ($('btnBatchSnap')) {
    $('btnBatchSnap').onclick = snapBatchPage;
  }
  document.addEventListener('keydown', e => {
    if ($('batchModal')?.open && !$('batchCamBox')?.hidden && e.code === 'Space' && !/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) {
      e.preventDefault();
      snapBatchPage();
    }
  });

  // Launch Batch Queue
  if ($('btnSubmitBatch')) {
    $('btnSubmitBatch').onclick = async () => {
      const enabled = draftQuestions.filter(q => q.enabled !== false && String(q.text || '').trim());
      if (!enabled.length) return toast('请至少勾选一道题');
      const btn = $('btnSubmitBatch');
      btn.disabled = true;
      btn.textContent = '正在构建每题专属 RAG 索引并入队…';
      try {
        const profile = $('batchProfileSelect')?.value || $('profileSelect')?.value || '';
        const force_llm = Boolean($('batchForceLlm')?.checked);
        const snap = await batchApi('submit', {
          batch_id: uploadBatchId,
          profile,
          force_llm,
          groups: draftGroups,
          questions: enabled
        });
        activeRunBatchId = snap.batch_id;
        lastBatchSnap = snap;
        stopBatchCamera();
        $('batchModal').close();
        renderBatchBoard(snap);
        toast(`已启动整卷排队：共 ${snap.total} 题（其中 ${snap.done} 题已由确定性验算秒出！）`);
        syncMainTaskHistory();
      } catch (err) {
        toast(err.message || '提交批量队列失败');
      } finally {
        btn.disabled = false;
        renderBatchReview();
      }
    };
  }

  async function syncMainTaskHistory(){
    try {
      if (typeof api === 'function' && typeof accept === 'function') {
        const v = await api('tasks');
        accept(v);
      }
    } catch {}
  }

  function routeShortName(rt){
    return {
      direct_rule: '⚙️ 公式/代码秒算',
      inkling_off: '⚡ Inkling 极速',
      inkling_med: '🧠 Inkling 攻坚',
      qwen4b: '🛡️ Qwen3-4B',
      qwen4b_fallback: '🛡️ 备胎接管'
    }[rt] || (rt || '排队中');
  }

  function renderBatchBoard(snap){
    const board = $('batchBoard');
    if (!board || !snap || !snap.total) return;
    board.hidden = false;
    const pct = Math.round((snap.done / Math.max(1, snap.total)) * 100);
    const activeCnt = snap.running + snap.waiting;
    const limCnt = Number(snap.token_limited ?? snap.items.filter(x => x.state === 'done' && x.tokenLimited).length);

    const cellsHtml = snap.items.map(it => {
      const isLim = it.state === 'done' && Boolean(it.tokenLimited);
      const stCls = isLim ? 'limited' : (it.state === 'done' ? 'done' : (it.state === 'running' ? 'running' : (it.state === 'failed' ? 'failed' : '')));
      const curActive = (typeof active === 'string' && active === '@' + it.id) ? 'active' : '';
      const shortAns = it.state === 'done'
        ? (isLim ? (it.pick === '待核对' ? '⚠️超限' : it.pick + '⚠️') : (it.pick === '主观/代码' ? '✓' : it.pick))
        : (it.state === 'running' ? '🔄' : (it.state === 'waiting' ? '…' : '×'));
      const warnDot = (!isLim && it.past?.warn) ? '⚠️' : '';
      const tipExtra = isLim ? '（⚠️ 已触及首轮 Token 上限，建议二轮放开上限或用攻坚档重跑）' : '';
      return `<button type="button" class="bsheet-cell ${stCls} ${curActive}" data-bopen="${escHtml(it.id)}" title="点击查看第 ${escHtml(it.label)} 题完整解析与课件依据${tipExtra}">
        <span>#${escHtml(it.label)}</span><strong>${escHtml(shortAns)}${warnDot}</strong>
      </button>`;
    }).join('');

    const rowsHtml = snap.items.map(it => {
      const isLim = it.state === 'done' && Boolean(it.tokenLimited);
      const stateBadge = {
        done: isLim
          ? `<span class="bpick-pill limited">${escHtml(it.pick === '待核对' ? '⚠️ 达上限待重跑' : it.pick + ' · ⚠️触顶')}</span>`
          : `<span class="bpick-pill ${it.past?.warn ? 'warn' : ''}">${escHtml(it.pick || '已完成')}</span>`,
        running: '<span class="tag blue">🔄 正在推演…</span>',
        waiting: '<span class="tag gray">排队中</span>',
        failed: '<span class="tag gold">未完成</span>',
        cancelled: '<span class="tag gray">已取消</span>'
      }[it.state] || escHtml(it.state);

      const pastCol = it.past
        ? `<span class="tag" title="${escHtml(it.past.source + (it.past.warn ? '\n⚠️ ' + it.past.warn : ''))}">🎯 ${escHtml(it.past.ans_raw)}${it.past.warn ? ' ⚠️辨析' : ''}</span>`
        : '<small class="muted">—</small>';

      const timeCol = it.state === 'done' || it.state === 'running'
        ? `${escHtml(routeShortName(it.route))} · ${it.seconds || 0}s`
        : escHtml(routeShortName(it.route));

      return `<tr class="${isLim ? 'brow-limited' : ''}">
        <td><b>#${escHtml(it.label)}</b> ${it.pages ? `<small class="muted">${escHtml(it.pages)}</small>` : ''}</td>
        <td style="max-width:340px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${escHtml(it.q)}">${escHtml(it.qPreview)}</td>
        <td>${stateBadge}</td>
        <td>${pastCol}</td>
        <td><small>${timeCol}</small></td>
        <td>
          <div class="line tight">
            <button type="button" class="mini-btn" data-bopen="${escHtml(it.id)}">查看解析</button>
            ${it.state === 'waiting' ? `<button type="button" class="mini-btn" data-bprio="${escHtml(it.id)}" title="插队到下一题立即优先解答">⚡ 优先算</button>` : ''}
            ${['done', 'failed', 'cancelled'].includes(it.state) ? `<button type="button" class="mini-btn ${isLim ? 'warn-btn' : ''}" data-brerun="${escHtml(it.id)}" data-bprof="INKLING_MED" title="使用 Inkling 2 Mini 攻坚档 (Medium) 并放开 8192 Token 上限深度重跑">🧠 攻坚重跑</button>` : ''}
            ${isLim ? `<button type="button" class="mini-btn" data-brerun="${escHtml(it.id)}" data-bprof="INKLING_OFF" title="保持极速档但放开至 8192 Token 上限重跑">🔓 放开上限</button>` : ''}
          </div>
        </td>
      </tr>`;
    }).join('');

    board.innerHTML = `
      <div class="apart">
        <div>
          <b>📊 整卷独立上下文批量答题卡</b>
          <span class="tag ${activeCnt ? 'blue' : ''}" style="margin-left:6px">已完成 ${snap.done} / ${snap.total} 题 (${pct}%)</span>
          ${limCnt > 0 ? `<span class="tag warn-strong" style="margin-left:6px">⚠️ ${limCnt} 题达上限待二轮重跑</span>` : ''}
          ${snap.running ? `<small class="muted" style="margin-left:6px">正在解答 ${snap.running} 题 · 待排 ${snap.waiting} 题（每题独立上下文，点击题号即可边算边看）</small>` : '<small class="muted" style="margin-left:6px">全部队列执行完毕，点击任意题号核对完整推导与原版 PPT</small>'}
        </div>
        <div class="line tight">
          ${limCnt > 0 ? `<button type="button" class="mini-btn warn-btn" id="btnRerunAllLimited" title="一键把所有触及 Token 上限的题目切换至攻坚档并放开 8192 Token 上限重跑">🚀 二轮攻坚重跑超限题 (${limCnt})</button>` : ''}
          <button type="button" class="mini-btn" id="btnCopyBatchMd">📋 复制答案汇总</button>
          <button type="button" class="mini-btn" id="btnReopenBatchModal">📂 拆题台 / 加页</button>
          ${activeCnt ? '<button type="button" class="mini-btn danger" id="btnCancelBatchRun">⏹ 停止排队</button>' : ''}
          <button type="button" class="mini-btn" id="btnToggleBatchTable">${batchTableCollapsed ? '展开明细 ▼' : '收起明细 ▲'}</button>
        </div>
      </div>
      <div class="bprogress-track"><div class="bprogress-bar" style="width:${pct}%"></div></div>
      <div class="bsheet-grid">${cellsHtml}</div>
      <div class="btable-wrap" ${batchTableCollapsed ? 'hidden' : ''}>
        <table class="btable">
          <thead><tr><th>题号</th><th>题干摘要</th><th>本机解答</th><th>往年真题比对</th><th>引擎 / 耗时</th><th>操作</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    board.querySelectorAll('[data-bopen]').forEach(btn => {
      btn.onclick = () => {
        const tid = btn.dataset.bopen;
        if (typeof goto === 'function') goto('@' + tid);
      };
    });
    board.querySelectorAll('[data-bprio]').forEach(btn => {
      btn.onclick = async () => {
        const tid = btn.dataset.bprio;
        const nextSnap = await batchApi('prioritize', {id: tid, batch_id: activeRunBatchId});
        lastBatchSnap = nextSnap;
        renderBatchBoard(nextSnap);
        toast('已插队至队列最前，当前题完成后立即优先解答！');
      };
    });
    board.querySelectorAll('[data-brerun]').forEach(btn => {
      btn.onclick = async () => {
        const tid = btn.dataset.brerun;
        const prof = btn.dataset.bprof || 'INKLING_MED';
        const nextSnap = await batchApi('rerun_one', {id: tid, profile: prof, unlimit_tokens: true});
        lastBatchSnap = nextSnap;
        renderBatchBoard(nextSnap);
        toast(prof === 'INKLING_OFF'
          ? '已放开 Token 上限 (8192) 插队重跑本题'
          : '已切换 🧠 Inkling 2 Mini · 攻坚档 + 放开上限 (8192) 插队重跑本题');
      };
    });
    if ($('btnRerunAllLimited')) {
      $('btnRerunAllLimited').onclick = async () => {
        try {
          const nextSnap = await batchApi('rerun_limited', {batch_id: activeRunBatchId, profile: 'INKLING_MED', unlimit_tokens: true});
          lastBatchSnap = nextSnap;
          renderBatchBoard(nextSnap);
          toast('已将全部超限题切换至 🧠 攻坚档 + 放开上限 (8192) 队列重跑！');
        } catch (err) {
          toast(err.message || '批量重跑启动失败');
        }
      };
    }
    if ($('btnToggleBatchTable')) {
      $('btnToggleBatchTable').onclick = () => {
        batchTableCollapsed = !batchTableCollapsed;
        renderBatchBoard(lastBatchSnap);
      };
    }
    if ($('btnReopenBatchModal')) {
      $('btnReopenBatchModal').onclick = () => openBatchModal();
    }
    if ($('btnCancelBatchRun')) {
      $('btnCancelBatchRun').onclick = async () => {
        const nextSnap = await batchApi('cancel', {batch_id: activeRunBatchId});
        lastBatchSnap = nextSnap;
        renderBatchBoard(nextSnap);
        toast('已停止剩余排队任务');
      };
    }
    if ($('btnCopyBatchMd')) {
      $('btnCopyBatchMd').onclick = () => {
        if (!lastBatchSnap) return;
        const lines = [
          `# 整卷批量解答汇总（已完成 ${lastBatchSnap.done}/${lastBatchSnap.total}）`,
          '',
          '| 题号 | 页码 | 本机结论 | 往年真题参考 | 通道与耗时 |',
          '|---|---|---|---|---|',
          ...lastBatchSnap.items.map(it => {
            const pm = it.past ? `${it.past.ans_raw}${it.past.warn ? ' (⚠️需辨析)' : ''}` : '-';
            const pickDisp = it.tokenLimited ? `${it.pick || it.state} (⚠️达Token上限)` : (it.pick || it.state);
            return `| #${it.label} | ${it.pages || '-'} | **${pickDisp}** | ${pm} | ${routeShortName(it.route)} (${it.seconds || 0}s) |`;
          })
        ];
        const md = lines.join('\n');
        if (navigator.clipboard?.writeText) {
          navigator.clipboard.writeText(md).then(() => toast('已复制 Markdown 答案汇总表'));
        }
      };
    }
  }

  async function pollBatchStatus(){
    if (!activeRunBatchId || batchPollBusy || location.protocol === 'file:') return;
    if (lastBatchSnap && (lastBatchSnap.running + lastBatchSnap.waiting) === 0) return;
    batchPollBusy = true;
    try {
      const prevDone = lastBatchSnap ? lastBatchSnap.done : -1;
      const snap = await batchApi('status?' + new URLSearchParams({batch_id: activeRunBatchId}));
      lastBatchSnap = snap;
      renderBatchBoard(snap);
      if (snap.done !== prevDone) {
        syncMainTaskHistory();
      }
    } catch {} finally {
      batchPollBusy = false;
    }
  }

  window.refreshBatchBoard = async function(nextSnap){
    if (!activeRunBatchId) return;
    lastBatchSnap = nextSnap || await batchApi('status?' + new URLSearchParams({batch_id: activeRunBatchId}));
    renderBatchBoard(lastBatchSnap);
  };

  refreshEngineStatus();
  setInterval(refreshEngineStatus, 4000);
  setInterval(pollBatchStatus, 1300);
})();
