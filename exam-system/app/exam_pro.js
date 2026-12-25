'use strict';
(function(){
  const $ = id => document.getElementById(id);
  let attachedDataUrl = '';
  let lastOcrText = '';
  let camStream = null;
  let tplTimer = null;

  // Expose helper for main.js task submission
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
        if (typeof tell === 'function') {
          tell('已切换为：' + (data.profile?.label || val));
        }
        refreshEngineStatus();
      } catch (err) {
        if (typeof tell === 'function') tell(err.message || '切换模型档位失败');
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
            if (typeof tell === 'function') tell('已一键填入代码母本：' + picked.title + '（若有参数变化请直接修改数字）');
          }
        };
      });
    } catch {}
  }

  function escHtml(s){
    return String(s ?? '').replace(/[<>&"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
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

  // ---- 3. Image Resize + Offline Apple Vision OCR + VLM Attachment ----
  function downscaleImageFile(blob, maxSide = 1600){
    return new Promise((resolve, reject) => {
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
        resolve(cv.toDataURL('image/jpeg', 0.86));
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('无法读取图像')); };
      img.src = url;
    });
  }

  async function handleImageDataUrl(dataUrl, targetBox = 'auto'){
    attachedDataUrl = dataUrl;
    lastOcrText = '';
    if ($('imgThumb')) $('imgThumb').src = dataUrl;
    if ($('imgAttachment')) $('imgAttachment').hidden = false;
    if (typeof tell === 'function') tell('正在调用本机 Apple Vision 离线识别图中文字与代码…');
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
        if (typeof tell === 'function') tell('未提取到明显文字，已保留原图供 Inkling 多模态直接看图解答');
        return;
      }
      if (targetBox === 'ctx' && $('sharedCtx')) {
        $('sharedCtx').value = ($('sharedCtx').value ? $('sharedCtx').value + '\n' : '') + lastOcrText;
        if ($('ctxWrap')) $('ctxWrap').open = true;
        $('sharedCtx').dispatchEvent(new Event('input'));
        if (typeof tell === 'function') tell('离线 OCR 完成，已填入【公共代码框】并挂载原图');
      } else if (targetBox === 'q' || (targetBox === 'auto' && !$('q').value.trim())) {
        $('q').value = lastOcrText;
        $('q').dispatchEvent(new Event('input'));
        $('q').focus();
        if (typeof tell === 'function') tell('离线 OCR 完成，已填入【题干框】（请核对符号后按 Enter 解答）');
      } else {
        if (typeof tell === 'function') tell('离线 OCR 已完成，可点「OCR→题干」或「OCR→代码框」插入');
      }
    } catch (err) {
      if (typeof tell === 'function') tell('OCR 提示：' + (err.message || '请直接使用原图多模态解答'));
    }
  }

  if ($('btnUploadImg') && $('imgFileInput')) {
    $('btnUploadImg').onclick = () => $('imgFileInput').click();
    $('imgFileInput').onchange = async e => {
      const f = e.target.files?.[0];
      e.target.value = '';
      if (!f) return;
      const durl = await downscaleImageFile(f);
      await handleImageDataUrl(durl, 'auto');
    };
  }

  // Cmd+V Clipboard Image Paste directly into #q or #sharedCtx
  document.addEventListener('paste', async e => {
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
    if (!lastOcrText) return typeof tell === 'function' && tell('暂无识别文本');
    $('q').value = ($('q').value.trim() ? $('q').value.trim() + '\n' : '') + lastOcrText;
    $('q').dispatchEvent(new Event('input'));
    $('q').focus();
  };
  if ($('ocrToCtx')) $('ocrToCtx').onclick = () => {
    if (!lastOcrText) return typeof tell === 'function' && tell('暂无识别文本');
    $('sharedCtx').value = ($('sharedCtx').value.trim() ? $('sharedCtx').value.trim() + '\n' : '') + lastOcrText;
    if ($('ctxWrap')) $('ctxWrap').open = true;
    $('sharedCtx').dispatchEvent(new Event('input'));
  };
  if ($('clearImg')) $('clearImg').onclick = () => {
    attachedDataUrl = '';
    lastOcrText = '';
    if ($('imgAttachment')) $('imgAttachment').hidden = true;
    if (typeof tell === 'function') tell('已移除附图');
  };

  // ---- 4. MacBook Built-in Camera Offline Paper-Exam Snap ----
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
      } catch (err) {
        if (typeof tell === 'function') tell('无法打开摄像头（请检查浏览器相机权限，或改用截图粘贴/传图）');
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

  refreshEngineStatus();
  setInterval(refreshEngineStatus, 4000);
})();
