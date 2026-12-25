#!/usr/bin/env python3
"""Generate a 100% standalone, zero-server file:// emergency search & slide viewer HTML
covering all 1,422 26-Fall slides (with Retina JPEG viewer), 263 past exam questions (with rubric warnings),
and fast-copy code templates.
"""
import json
import sqlite3
from pathlib import Path

EXAM_SYS = Path(__file__).resolve().parents[1]
DB_PATH = EXAM_SYS / "data" / "knowledge.sqlite3"
TPL_PATH = EXAM_SYS / "data" / "code_templates.json"
OUT_HTML = EXAM_SYS / "离线急救速查台.html"


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id, kind, chapter, title, body, source, details FROM items").fetchall()
    conn.close()

    records = []
    for item_id, kind, chap, title, body, source, details_s in rows:
        info = json.loads(details_s) if details_s else {}
        if kind not in ("课件", "真题", "考点", "作业") and chap not in (24, 25, 26):
            # Also keep core 考点 & key notes while keeping HTML fast (<12MB)
            continue
        img = ""
        if chap == 24 and info.get("imgs"):
            img = "slides_26fall/images/" + info["imgs"][0]
        records.append({
            "id": item_id,
            "k": kind,
            "c": chap,
            "t": title,
            "b": body,
            "s": source,
            "img": img,
            "w": info.get("warn", ""),
            "ans": info.get("ans_raw") or info.get("answer", ""),
            "p": info.get("p", 0),
        })

    templates = json.loads(TPL_PATH.read_text(encoding="utf8")) if TPL_PATH.is_file() else []
    payload_json = json.dumps({"records": records, "templates": templates}, ensure_ascii=False).replace("</script>", "<\\/script>")

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU架构与编程 · 零依赖离线急救速查台 (26秋讲义原图 + 历年真题 + 代码母本)</title>
<style>
:root {{ --bg:#f5f7f9; --card:#fff; --ink:#16202a; --muted:#5b6b7c; --pri:#0b766d; --warn:#b45309; --warnbg:#fffbeb; --bd:#dde3ea; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; background:var(--bg); color:var(--ink); }}
header {{ position:sticky; top:0; z-index:10; background:#0f292f; color:#fff; padding:12px 18px; display:flex; gap:14px; align-items:center; flex-wrap:wrap; }}
header h1 {{ margin:0; font-size:17px; }}
.searchbar {{ flex:1; min-width:280px; display:flex; gap:8px; }}
.searchbar input {{ flex:1; padding:8px 12px; border-radius:8px; border:none; font-size:15px; }}
.tabs {{ display:flex; gap:6px; flex-wrap:wrap; }}
.tabs button {{ background:rgba(255,255,255,.14); color:#fff; border:none; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; }}
.tabs button.on {{ background:#14b8a6; color:#042f2e; font-weight:700; }}
.layout {{ display:grid; grid-template-columns:380px 1fr; gap:14px; padding:14px; max-width:1600px; margin:0 auto; height:calc(100vh - 62px); }}
.list {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; overflow-y:auto; padding:8px; }}
.item {{ display:block; width:100%; text-align:left; background:transparent; border:none; border-bottom:1px solid #eef2f6; padding:10px; cursor:pointer; border-radius:6px; }}
.item:hover, .item.on {{ background:#e6f7f5; }}
.item strong {{ display:block; font-size:14px; color:var(--ink); margin-bottom:4px; }}
.item small {{ color:var(--muted); font-size:12px; }}
.tag {{ display:inline-block; padding:1px 7px; border-radius:4px; font-size:11px; font-weight:600; margin-right:6px; background:#e2e8f0; color:#334155; }}
.tag.真题 {{ background:#fef3c7; color:#92400e; }}
.tag.课件 {{ background:#dbeafe; color:#1e40af; }}
.tag.代码 {{ background:#ede9fe; color:#5b21b6; }}
.tag.warn {{ background:#fee2e2; color:#991b1b; }}
.detail {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; overflow-y:auto; padding:20px; }}
.warnbox {{ background:var(--warnbg); border-left:4px solid var(--warn); padding:12px 14px; border-radius:6px; margin:12px 0; color:#78350f; white-space:pre-wrap; }}
.ansbox {{ background:#ecfdf5; border:1px solid #a7f3d0; padding:10px 14px; border-radius:8px; font-weight:700; color:#065f46; margin:10px 0; }}
.slide-img {{ max-width:100%; border:1px solid var(--bd); border-radius:8px; margin:12px 0; cursor:zoom-in; box-shadow:0 2px 10px rgba(0,0,0,.06); }}
.slide-img.zoom {{ max-width:none; width:150%; cursor:zoom-out; }}
pre {{ background:#1e293b; color:#f8fafc; padding:14px; border-radius:8px; overflow-x:auto; white-space:pre-wrap; font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }}
.bodytxt {{ white-space:pre-wrap; line-height:1.65; background:#f8fafc; padding:14px; border-radius:8px; border:1px solid var(--bd); }}
.navbtns {{ display:flex; gap:8px; align-items:center; margin:10px 0; }}
.btn {{ background:var(--pri); color:#fff; border:none; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; }}
.btn.sec {{ background:#e2e8f0; color:#1e293b; }}
</style>
</head>
<body>
<header>
  <h1>⚡ GPU架构与编程 · 零依赖急救台</h1>
  <div class="searchbar">
    <input id="q" type="search" placeholder="输入多关键词（空格分隔，如：TileLang prim_func / stackKernel / P500 / bank conflict）..." autofocus>
  </div>
  <div class="tabs" id="tabs">
    <button data-k="" class="on">全部</button>
    <button data-k="26秋">26秋讲义原图 (1422)</button>
    <button data-k="真题">历年真题与辨析 (263)</button>
    <button data-k="代码">代码母本库 ({len(templates)})</button>
    <button data-k="考点">核心考点</button>
  </div>
</header>
<div class="layout">
  <div class="list" id="list"></div>
  <div class="detail" id="detail"><h2>双击即用 · 零后台进程依赖</h2><p>本页面内嵌了 26秋 1422 张幻灯片 OCR 索引与原图路径、2023–2025 全部真题与老师讲评辨析口径、以及全部 CUDA / Ascend C / Triton / TileLang 代码母本。即使不启动任何 Python 或大模型服务，也可在飞行模式下秒级查原图、查真题、复制代码母本。</p></div>
</div>
<script>
const DATA = {payload_json};
const ALL = [
  ...DATA.records.map(r => ({{...r, _search: (r.t + ' ' + r.b + ' ' + r.s + ' ' + r.w).toLowerCase()}})),
  ...DATA.templates.map(t => ({{id: t.id, k: '代码', c: 99, t: t.title, b: t.code, s: t.source + ' · ' + t.category, img: '', w: '', ans: '', p: 0, _search: (t.title + ' ' + t.code + ' ' + t.keywords).toLowerCase()}}))
];
const BY_ID = Object.fromEntries(ALL.map(x => [x.id, x]));
let curTab = '', hits = ALL.slice(0, 120), activeId = '';

function esc(s) {{ return String(s||'').replace(/[<>&"']/g, m => ({{'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}}[m])); }}

function runSearch() {{
  const raw = document.getElementById('q').value.trim().toLowerCase();
  const pageM = raw.match(/^p(\\d+)$/);
  let pool = ALL;
  if (curTab === '26秋') pool = ALL.filter(x => x.c === 24);
  else if (curTab) pool = ALL.filter(x => x.k === curTab);

  if (pageM) {{
    const pno = Number(pageM[1]);
    hits = ALL.filter(x => x.c === 24 && (x.s.includes('第 ' + pno + ' 页') || x.p === pno));
  }} else if (!raw) {{
    hits = pool.slice(0, 150);
  }} else {{
    const terms = raw.split(/\\s+/).filter(Boolean);
    hits = pool.filter(x => terms.every(t => x._search.includes(t))).slice(0, 200);
  }}
  renderList();
  if (hits.length) showDetail(hits[0].id);
}}

function renderList() {{
  const el = document.getElementById('list');
  if (!hits.length) {{ el.innerHTML = '<p style="padding:14px;color:#64748b">无匹配项，请尝试缩短关键词。</p>'; return; }}
  el.innerHTML = hits.map(x => `
    <button class="item ${{x.id===activeId?'on':''}}" onclick="showDetail('${{x.id}}')">
      <strong><span class="tag ${{x.k}}">${{esc(x.c===24?'26秋PPT':x.k)}}</span>${{x.w?'<span class="tag warn">需辨析</span>':''}}${{esc(x.t)}}</strong>
      <small>${{esc(x.s)}}</small>
    </button>
  `).join('');
}}

function showDetail(id) {{
  activeId = id;
  const x = BY_ID[id];
  if (!x) return;
  document.querySelectorAll('.item').forEach((b, i) => b.classList.toggle('on', hits[i]?.id === id));
  let nav = '';
  if (x.c === 24) {{
    const prevId = 'p24-' + (x.p - 1), nextId = 'p24-' + (x.p + 1);
    nav = `<div class="navbtns">
      ${{BY_ID[prevId] ? `<button class="btn sec" onclick="showDetail('${{prevId}}')">← 上一张幻灯片</button>` : ''}}
      <span>Slide #${{x.p}} / 1422</span>
      ${{BY_ID[nextId] ? `<button class="btn sec" onclick="showDetail('${{nextId}}')">下一张幻灯片 →</button>` : ''}}
    </div>`;
  }}
  const copyBtn = `<button class="btn" onclick="copyText()">复制正文 / 代码</button>`;
  document.getElementById('detail').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
      <div><span class="tag ${{x.k}}">${{esc(x.c===24?'26秋讲义':x.k)}}</span><small style="color:#64748b">${{esc(x.s)}}</small></div>
      ${{copyBtn}}
    </div>
    <h2 style="margin:10px 0">${{esc(x.t)}}</h2>
    ${{x.ans ? `<div class="ansbox">参考答案：${{esc(x.ans)}}</div>` : ''}}
    ${{x.w ? `<div class="warnbox">⚠️ ${{esc(x.w)}}</div>` : ''}}
    ${{nav}}
    ${{x.img ? `<img class="slide-img" src="${{esc(x.img)}}" alt="PPT原图" onclick="this.classList.toggle('zoom')" title="点击放大/缩小原图">` : ''}}
    ${{x.k === '代码' ? `<pre id="copyTarget">${{esc(x.b)}}</pre>` : `<div class="bodytxt" id="copyTarget">${{esc(x.b)}}</div>`}}
  `;
}}

function copyText() {{
  const t = document.getElementById('copyTarget')?.innerText || '';
  navigator.clipboard?.writeText(t);
}}

document.getElementById('q').addEventListener('input', runSearch);
document.getElementById('tabs').addEventListener('click', e => {{
  const b = e.target.closest('button');
  if (!b) return;
  curTab = b.dataset.k;
  document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('on', x === b));
  runSearch();
}});
runSearch();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf8")
    print(f"Generated standalone offline emergency portal -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
