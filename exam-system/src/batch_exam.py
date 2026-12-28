"""Offline 30-Page Paper-Exam Batch Pipeline (Map-Queue Architecture).

Solves the local LLM context capacity bottleneck for 30+ page paper exams:
  1. Multi-file / Multi-page PDF / Continuous Camera Offline Vision OCR (0 LLM context cost)
  2. Cross-page header/footer stripping & continuous stream reconstruction
  3. Structural Question Splitter + Shared Code / Material Auto-Extraction & Range Binding
  4. Mother-Template Clean Code Matching + Instant 2023-2025 Past-Exam Pre-Matching
  5. Selective Single-Page Image Binding ONLY for diagram/figure questions
"""
from __future__ import annotations

import base64
import difflib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
from pathlib import Path

import exam_pro

ROOT = Path(__file__).resolve().parents[1]
BATCH_OCR_BIN = ROOT / "models" / "runtime" / "batch-ocr"
SESSION_ROOT = ROOT / "data" / "batch_sessions"
_SESSION_LOCK = threading.RLock()

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{16,32}$")
_SAFE_IMG_RE = re.compile(r"^page_[0-9]{4}\.jpg$")

# ---- Page Header / Footer Noise Patterns ----
_HEADER_FOOTER_PATTERNS = [
    re.compile(r"^\s*[-—–_~～*·•]*\s*第\s*\d{1,3}\s*页(?:\s*[/／,，]?\s*共\s*\d{1,3}\s*页)?\s*[-—–_~～*·•]*\s*$"),
    re.compile(r"^\s*[-—–]\s*\d{1,3}\s*[-—–]\s*$"),
    re.compile(r"^\s*Page\s+\d{1,3}(?:\s+of\s+\d{1,3})?\s*$", re.I),
    re.compile(r"^\s*\d{1,3}\s*/\s*\d{1,3}\s*$"),
    re.compile(r"^\s*(?:装\s*订\s*线|密\s*封\s*线)(?:内不要答题|外不要写姓名)?.*$"),
    re.compile(r"^\s*姓名\s*[:：_＿].*(?:学号|考号|培养单位).*$"),
    re.compile(r"^\s*中国科学院大学.*(?:考试试卷|期末试卷|期中试卷).*$"),
]

# ---- Code Detection & Exam Structure Regexes ----
_CODE_KEYWORDS_RE = re.compile(
    r"(?:__global__|__device__|__host__|__shared__|__constant__|__aicore__|__gm__|__ubuf__|"
    r"__kernel\b|threadIdx\.|blockIdx\.|blockDim\.|gridDim\.|cudaMalloc|cudaMemcpy|cudaFree|"
    r"cudaStream|cudaEvent|__syncthreads\s*\(|atomicAdd\s*\(|DataCopy\s*\(|AllocTensor|FreeTensor|"
    r"EnQue\s*\(|DeQue\s*\(|LocalTensor|GlobalTensor|TPipe\b|TQue\b|TBuf\b|InitBuffer|"
    r"@triton\.jit|tl\.program_id|tl\.load|tl\.store|tl\.arange|tl\.constexpr|"
    r"@T\.prim_func|T\.Kernel\s*\(|T\.Pipelined\s*\(|T\.alloc_shared|T\.alloc_fragment|"
    r"T\.Parallel\s*\(|T\.gemm\s*\(|T\.copy\s*\(|#include\s*[<\"']|#define\s+\w+|#pragma\s+(?:acc|omp|unroll)|"
    r"hipLaunchKernelGGL|hipMalloc|hipMemcpy|get_global_id\s*\(|get_local_id\s*\()"
)

_C_DECL_OR_STMT_RE = re.compile(
    r"^\s*(?:"
    r"(?:const\s+|static\s+|unsigned\s+|signed\s+|volatile\s+|inline\s+|struct\s+)*"
    r"(?:void|int|float|double|char|bool|size_t|dim3|half|__half|uint\d+_t|int\d+_t|auto)\s+[A-Za-z_*]\w*\s*[=(;\[]"
    r"|(?:for|while|if|switch)\s*\(.+"
    r"|else\s*(?:\{|if\s*\()"
    r"|return\b[^;]*;"
    r"|[{}]\s*(?://.*)?$"
    r"|//.*"
    r"|/\*.*"
    r"|(?:def|with)\s+[A-Za-z_].*:\s*(?:#.*)?$"
    r"|[A-Za-z_]\w*(?:\s*\[[^\]\n]+\])*\s*(?:[+\-*/%&|^]?=|\+\+|--)\s*[^=\n]+;\s*(?://.*)?$"
    r")"
)

_NUMBERED_CODE_LINE_RE = re.compile(r"^\s*(\d{1,3})(?:[:：]|\s{2,})(.+)$")

_GROUP_RANGE_PATTERNS = [
    re.compile(
        r"(?:阅读|根据|结合|参考|针对|分析|利用).{0,32}?(?:回答|完成|解答|作答).{0,12}?第?\s*(\d{1,3})\s*(?:[~～\-—–至到]|to|through)\s*(\d{1,3})\s*(?:题|小题|道题)"
    ),
    re.compile(
        r"(?:共用|公共|题组)(?:代码|材料|程序|题干|条件).{0,16}?[（(\[【]?\s*第?\s*(\d{1,3})\s*[~～\-—–至到]\s*(\d{1,3})\s*(?:题|小题)?\s*[）)\]】]?"
    ),
    re.compile(
        r"(?:answer|for|solve)\s+(?:questions?|items?|problems?)\s+(\d{1,3})\s*(?:[~～\-—–]|to|through)\s*(\d{1,3})\b",
        re.I,
    ),
    re.compile(
        r"^\s*(?:questions?|items?|problems?)\s+(\d{1,3})\s*(?:[~～\-—–]|to|through)\s*(\d{1,3})\b",
        re.I,
    ),
    re.compile(r"^\s*(?:#{1,4}\s*)?(\d{1,3})\s*[~～\-—–]\s*(\d{1,3})(?:\s+|\s*[·•：:]\s*)(.{2,60})$"),
]

_SHARED_INTRO_RE = re.compile(
    r"^\s*(?:\*\*|【)?\s*(?:"
    r"题组材料|共用材料|共用代码|公共代码|公共材料|共用条件|背景材料|"
    r"阅读(?:下列|以下|下面)(?:代码|程序|材料|核函数|片段)|"
    r"根据(?:下列|以下|下面)(?:代码|程序|材料|核函数|片段)|"
    r"初始\s*warp\s*大小|各题独立改变参数|"
    r"Supposing\s+the\s+configuration\s+of|Consider\s+the\s+following\s+(?:CUDA|GPU|kernel|code|program)|"
    r"Use\s+the\s+following\s+(?:CUDA|GPU|kernel|code|program)"
    r")",
    re.I,
)

_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:#{1,3}\s*)?(?:"
    r"第[一二三四五六七八九十]+[部分大题章]|"
    r"[一二三四五六七八九十]+[、.．]\s*(?:单项?选择|多项?选择|不定项|判断|填空|简答|程序阅读|代码阅读|编程|综合|附加|加分)|"
    r"(?:Part|Section)\s+(?:[IVX]+|\d+)\b|"
    r"(?:附加题|加分题|选做题)\s*(?:[（(].*[)）])?\s*$"
    r")",
    re.I,
)

_OPT_LINE_RE = re.compile(r"^\s*(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-H])[.、．:：)\]])(?:\s+|$)(.*)$")
_INLINE_A_OPT_RE = re.compile(r"(?:^|\s)(?:\(A\)|\[A\]|A[.、．)\]])\s*\S")
_INLINE_B_OPT_RE = re.compile(r"(?:^|\s)(?:\(B\)|\[B\]|B[.、．)\]])\s*\S")

_Q_CHINESE_RE = re.compile(r"^\s*(?:#{1,4}\s*)?【?\s*第\s*(\d{1,3})\s*题\s*】?(?:[.、．:：\s]+(.*))?$")
_Q_EN_RE = re.compile(r"^\s*(?:#{1,4}\s*)?(?:Question|Problem|Q)\s*(\d{1,3})(?:[.、．:：)\s]+(.*))?$", re.I)
_Q_SUB_RE = re.compile(r"^\s*(?:#{1,4}\s*)?([A-Z]|\d{1,2})\.(\d{1,2})(?:[.、．)\s\u3000]+)(.+)$")
_Q_MD_NUM_RE = re.compile(r"^\s*#{3,4}\s*(\d{1,3})(?:\s*[·•]\s*(.*))?$")
_Q_STD_NUM_RE = re.compile(r"^\s*(\d{1,3})\s*[.、．]\s*(.+)$")
_Q_PAREN_NUM_RE = re.compile(r"^\s*[（(](\d{1,3})[)）]\s*(.+)$")

_UNIT_GUARD_RE = re.compile(
    r"^(?:%|GB|MB|KB|GiB|MiB|KiB|TB|B\b|GHz|MHz|ms|us|µs|ns|s\b|倍|秒|字节|位\b|FLOP|TFLOP|GFLOP)",
    re.I,
)

_FIGURE_HINT_RE = re.compile(
    r"(?:如图所示|如下图|如上图|见下图|见图|下图|上图|图\s*\d+|架构图|示意图|控制流图|流程图|框图|"
    r"\bas\s+shown\s+in\s+(?:the\s+)?(?:figure|diagram)|below\s+(?:figure|diagram)|\bfigure\s*\d+|\bCFG\b)",
    re.I,
)

_CODE_REF_WORDS_RE = re.compile(
    r"(?:以上代码|上述代码|上述程序|这段代码|该代码|该核函数|该程序|核函数中|代码中|程序中|"
    r"执行\s*PC|PC\s*[=A-J]|收敛点|活跃掩码|active\s+mask|above\s+code|following\s+code|in\s+the\s+kernel)",
    re.I,
)


def cleanup_old_sessions(max_age_hours: float = 12.0) -> None:
    if not SESSION_ROOT.is_dir():
        return
    cutoff = time.time() - max_age_hours * 3600
    for child in SESSION_ROOT.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def _session_dir(batch_id: str) -> Path:
    if not batch_id or not _SAFE_ID_RE.fullmatch(batch_id):
        raise ValueError("无效的批量会话编号。")
    d = SESSION_ROOT / batch_id
    if not d.is_dir():
        raise ValueError("批量传卷会话不存在或已过期，请重新上传。")
    return d


def create_session() -> dict:
    cleanup_old_sessions()
    SESSION_ROOT.mkdir(parents=True, exist_ok=True)
    batch_id = secrets.token_hex(10)
    sdir = SESSION_ROOT / batch_id
    (sdir / "uploads").mkdir(parents=True, exist_ok=True)
    (sdir / "pages").mkdir(parents=True, exist_ok=True)
    manifest = {"batch_id": batch_id, "created_at": time.time(), "pages": []}
    (sdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    return {"batch_id": batch_id, "page_count": 0, "pages": []}


def get_session(batch_id: str) -> dict:
    sdir = _session_dir(batch_id)
    mfile = sdir / "manifest.json"
    if not mfile.is_file():
        return {"batch_id": batch_id, "pages": []}
    return json.loads(mfile.read_text(encoding="utf8"))


def delete_page(batch_id: str, page_num: int) -> dict:
    with _SESSION_LOCK:
        sdir = _session_dir(batch_id)
        mfile = sdir / "manifest.json"
        manifest = json.loads(mfile.read_text(encoding="utf8"))
        kept = [p for p in manifest.get("pages", []) if int(p.get("page_num", 0)) != int(page_num)]
        for idx, p in enumerate(kept, start=1):
            p["page_num"] = idx
        manifest["pages"] = kept
        mfile.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        return {"batch_id": batch_id, "page_count": len(kept), "pages": kept}


def get_page_image_bytes(batch_id: str, filename: str) -> bytes:
    if not filename or not _SAFE_IMG_RE.fullmatch(filename):
        raise ValueError("无效的页面预览文件名。")
    sdir = _session_dir(batch_id)
    img_path = sdir / "pages" / filename
    if not img_path.is_file():
        raise FileNotFoundError("未找到页面预览图。")
    return img_path.read_bytes()


def get_page_data_url(batch_id: str, page_num: int) -> str:
    if not batch_id or not page_num:
        return ""
    try:
        manifest = get_session(batch_id)
        for p in manifest.get("pages", []):
            if int(p.get("page_num", 0)) == int(page_num):
                fname = p.get("image_file", "")
                if fname:
                    raw = get_page_image_bytes(batch_id, fname)
                    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    except Exception:
        return ""
    return ""


def _ext_from_name_or_header(name: str, header: str) -> str:
    ext = Path(name or "").suffix.lower()
    if ext in (".pdf", ".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tiff", ".tif", ".bmp"):
        return ext
    h = (header or "").lower()
    if "pdf" in h:
        return ".pdf"
    if "png" in h:
        return ".png"
    if "heic" in h or "heif" in h:
        return ".heic"
    if "webp" in h:
        return ".webp"
    return ".jpg"


def _ensure_batch_ocr_bin() -> bool:
    if BATCH_OCR_BIN.is_file():
        return True
    swift_src = ROOT / "scripts" / "batch_ocr.swift"
    swiftc = shutil.which("swiftc") or ("/usr/bin/swiftc" if Path("/usr/bin/swiftc").is_file() else "")
    if hasattr(os, "uname") and os.uname().sysname == "Darwin" and swift_src.is_file() and swiftc:
        try:
            BATCH_OCR_BIN.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [swiftc, "-O", str(swift_src), "-o", str(BATCH_OCR_BIN)],
                check=True,
                capture_output=True,
                timeout=90,
            )
            return BATCH_OCR_BIN.is_file()
        except Exception:
            return False
    return False


def _fallback_ocr_files(saved_paths: list[tuple[str, Path]], tmp_out: Path) -> list[dict]:
    """Cross-platform fallback using pdftoppm + vision-ocr if batch-ocr binary is unavailable."""
    pages_out = tmp_out / "pages"
    pages_out.mkdir(parents=True, exist_ok=True)
    expanded: list[tuple[str, Path]] = []
    pdftoppm = shutil.which("pdftoppm") or (
        "/opt/homebrew/bin/pdftoppm" if Path("/opt/homebrew/bin/pdftoppm").is_file() else ""
    )
    for orig_name, fpath in saved_paths:
        if fpath.suffix.lower() == ".pdf":
            if not pdftoppm:
                raise RuntimeError("未找到 batch-ocr 或 pdftoppm，无法离线解析 PDF。")
            prefix = tmp_out / f"pdf_{secrets.token_hex(4)}"
            subprocess.check_call([pdftoppm, "-jpeg", "-scale-to", "1600", str(fpath), str(prefix)], timeout=120)
            rendered = sorted(tmp_out.glob(prefix.name + "*.jpg"))
            for idx, rpath in enumerate(rendered, start=1):
                expanded.append((f"{orig_name}#P{idx}", rpath))
        else:
            expanded.append((orig_name, fpath))

    results = []
    for i, (sname, ipath) in enumerate(expanded, start=1):
        target_name = f"page_{i:04d}.jpg"
        shutil.copyfile(ipath, pages_out / target_name)
        b64 = "data:image/jpeg;base64," + base64.b64encode(ipath.read_bytes()).decode("ascii")
        txt = exam_pro.run_vision_ocr(b64)
        results.append({
            "page_num": i,
            "source_name": sname,
            "image_file": target_name,
            "source_mode": "vision_ocr",
            "has_visual_gap": False,
            "text": txt,
        })
    return results


def add_files_to_session(batch_id: str, files: list[dict]) -> dict:
    """Save uploaded images/PDFs and run parallel Apple Vision / PDFKit batch OCR."""
    if not files or not isinstance(files, list):
        raise ValueError("未收到任何试卷图片或 PDF 文件。")
    sdir = _session_dir(batch_id)
    up_dir = sdir / "uploads"

    saved_paths: list[tuple[str, Path]] = []
    for idx, item in enumerate(files):
        raw_name = Path(str(item.get("name") or f"page_{idx + 1}.jpg")).name
        safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff.-]+", "_", Path(raw_name).stem)[:48] or f"file_{idx + 1}"
        durl = str(item.get("data_url") or "")
        if "," not in durl:
            raise ValueError(f"文件 {raw_name} 数据格式无效。")
        hdr, b64 = durl.split(",", 1)
        ext = _ext_from_name_or_header(raw_name, hdr)
        raw_bytes = base64.b64decode(b64)
        if len(raw_bytes) > 120 * 1024 * 1024:
            raise ValueError(f"单个文件 {raw_name} 超过 120MB 上限。")
        dest = up_dir / f"{int(time.time() * 1000)}_{idx}_{safe_stem}{ext}"
        dest.write_bytes(raw_bytes)
        saved_paths.append((raw_name, dest))

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="exam_batch_ocr_") as tmp_str:
        tmp_out = Path(tmp_str)
        if _ensure_batch_ocr_bin():
            cmd = [str(BATCH_OCR_BIN), str(tmp_out), *[str(p) for _, p in saved_paths]]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "").strip()[:180]
                raise RuntimeError(f"离线批量识图失败: {err_msg}")
            ocr_json = tmp_out / "ocr_result.json"
            payload = json.loads(ocr_json.read_text(encoding="utf8"))
            raw_pages = payload.get("pages", [])
        else:
            raw_pages = _fallback_ocr_files(saved_paths, tmp_out)

        added_pages = []
        with _SESSION_LOCK:
            mfile = sdir / "manifest.json"
            manifest = json.loads(mfile.read_text(encoding="utf8"))
            existing = manifest.get("pages", [])
            if len(existing) + len(raw_pages) > 120:
                raise ValueError("单次整卷最多支持 120 页，请分批处理。")
            next_num = len(existing) + 1
            for rp in raw_pages:
                new_img_name = ""
                old_img = rp.get("image_file") or ""
                if old_img and (tmp_out / "pages" / old_img).is_file():
                    new_img_name = f"page_{next_num:04d}.jpg"
                    shutil.move(str(tmp_out / "pages" / old_img), str(sdir / "pages" / new_img_name))
                cleaned_txt = clean_page_text(rp.get("text") or "")
                rec = {
                    "page_num": next_num,
                    "source_name": rp.get("source_name") or f"第 {next_num} 页",
                    "image_file": new_img_name,
                    "image_url": f"/api/batch/page_img?batch_id={batch_id}&file={new_img_name}" if new_img_name else "",
                    "source_mode": rp.get("source_mode") or "vision_ocr",
                    "has_visual_gap": bool(rp.get("has_visual_gap")),
                    "text": cleaned_txt,
                    "char_count": len(re.sub(r"\s+", "", cleaned_txt)),
                }
                existing.append(rec)
                added_pages.append(rec)
                next_num += 1
            manifest["pages"] = existing
            mfile.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")

    return {
        "batch_id": batch_id,
        "added_count": len(added_pages),
        "added_pages": added_pages,
        "page_count": len(manifest["pages"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _is_natural_prose_line(s: str) -> bool:
    """Return True if a line is clearly Chinese or English natural-language question prose rather than source code."""
    if not s:
        return False
    # Strip trailing inline comment before checking for Chinese prose
    before_comment = re.split(r"//|/\*", s, maxsplit=1)[0]
    if not s.lstrip().startswith("#"):
        before_comment = re.split(r"\s+#\s+", before_comment, maxsplit=1)[0]
    # Remove quoted string literals so printf("中文") is still recognized as code
    no_quotes = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', "", before_comment)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", no_quotes))
    if cjk_chars >= 3:
        return True
    if s.endswith(("?", "？")):
        return True
    # Numbered English prose question start ("1. If we want to allocate...", "2.1 What are...")
    if re.match(
        r"^(?:\d{1,3}(?:\.\d{1,2})?|[A-Z]\.\d{1,2}|[（(]\d{1,2}[)）])[.、．)\s]+\s*"
        r"(?:If|What|Which|How|When|Where|Why|In|For|Given|Suppose|Supposing|Based|Assume|Consider|To|A|An|The)\s+[a-zA-Z]",
        s,
    ) and not s.endswith((";", "{", "}")):
        return True
    # Long English sentence without code statement terminators
    en_words = re.findall(r"\b[A-Za-z]{2,}\b", no_quotes)
    if len(en_words) >= 8 and not s.endswith((";", "{", "}", ":")) and "=" not in no_quotes:
        return True
    return False


def _is_code_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _OPT_LINE_RE.match(s):
        return False
    if s.lstrip().startswith(("//", "/*")):
        return True
    if _is_natural_prose_line(s):
        return False
    if _CODE_KEYWORDS_RE.search(s) or _C_DECL_OR_STMT_RE.match(s):
        return True
    if s.endswith((";", "{", "}")) and not re.search(r"[？?。！]$", s):
        return True
    m_num = _NUMBERED_CODE_LINE_RE.match(line)
    if m_num:
        rest = m_num.group(2).strip()
        if not _is_natural_prose_line(rest) and (
            _CODE_KEYWORDS_RE.search(rest) or _C_DECL_OR_STMT_RE.match(rest) or rest.endswith((";", "{", "}"))
        ):
            return True
    return False


def _repair_code_ocr_line(line: str) -> str:
    """Fix common CJK fullwidth punctuation glitches when OCR reads printed C/CUDA/Python code."""
    m_num = _NUMBERED_CODE_LINE_RE.match(line)
    if m_num:
        rest = m_num.group(2)
        if _CODE_KEYWORDS_RE.search(rest) or _C_DECL_OR_STMT_RE.match(rest):
            line = rest
    if _is_code_line(line):
        # Preserve comments after // or # while normalizing fullwidth code punctuation before comments
        parts = re.split(r"(//.*)", line, maxsplit=1)
        code_part = parts[0]
        code_part = (
            code_part.replace("；", ";")
            .replace("（", "(")
            .replace("）", ")")
            .replace("，", ", ")
            .replace("：", ":")
            .replace("“", '"')
            .replace("”", '"')
        )
        return code_part + (parts[1] if len(parts) > 1 else "")
    return line


def clean_page_text(raw: str) -> str:
    """Strip page-edge header/footer noise (page numbers, seal lines) while preserving code indentation."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = text.split("\n")

    # Normalize fullwidth leading digits/letters on structural lines without collapsing indentation
    norm_lines: list[str] = []
    for ln in raw_lines:
        if not ln.strip():
            norm_lines.append("")
            continue
        lead_ws = ln[: len(ln) - len(ln.lstrip(" \t"))]
        body = ln.lstrip(" \t")
        # Normalize fullwidth prefix prefixing options/numbers (e.g. "１．", "Ａ．")
        if len(body) >= 2:
            head_nfkc = unicodedata.normalize("NFKC", body[:6])
            body = head_nfkc + body[6:]
        norm_lines.append(_repair_code_ocr_line(lead_ws + body.rstrip()))

    non_empty_indices = [i for i, l in enumerate(norm_lines) if l.strip()]
    edge_set = set(non_empty_indices[:3] + non_empty_indices[-3:])

    cleaned: list[str] = []
    for i, ln in enumerate(norm_lines):
        s = ln.strip()
        if not s:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if any(p.match(s) for p in _HEADER_FOOTER_PATTERNS):
            continue
        # Standalone page integer at very top or very bottom of page
        if i in edge_set and re.fullmatch(r"\d{1,3}", s):
            continue
        cleaned.append(ln)

    while cleaned and not cleaned[0].strip():
        cleaned.pop(0)
    while cleaned and not cleaned[-1].strip():
        cleaned.pop()
    return "\n".join(cleaned)


def _parse_group_range(line: str):
    s = line.strip()
    if not s or len(s) > 140:
        return None
    for pat in _GROUP_RANGE_PATTERNS:
        m = pat.search(s)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= 200 and (b - a) <= 25:
                title = m.group(3).strip() if m.lastindex and m.lastindex >= 3 else s[:48]
                return a, b, title
    return None


def _parse_question_header(line: str, brace_depth: int, in_fence: bool):
    """Return dict(label, major_num, module_key, rest, kind) if line starts a question, else None."""
    if in_fence or brace_depth > 0:
        return None
    s = line.strip()
    if not s or _OPT_LINE_RE.match(s) or _is_code_line(line):
        return None
    if _parse_group_range(s) or _SECTION_HEADING_RE.match(s):
        return None

    m = _Q_CHINESE_RE.match(s)
    if m:
        num = int(m.group(1))
        return {"label": str(num), "major_num": num, "module_key": "", "rest": (m.group(2) or "").strip(), "kind": "explicit"}

    m = _Q_EN_RE.match(s)
    if m:
        num = int(m.group(1))
        return {"label": str(num), "major_num": num, "module_key": "", "rest": (m.group(2) or "").strip(), "kind": "explicit"}

    m = _Q_SUB_RE.match(s)
    if m:
        mod, sub, rest = m.group(1), int(m.group(2)), m.group(3).strip()
        if not _UNIT_GUARD_RE.match(rest) and 1 <= sub <= 40:
            maj = int(mod) if mod.isdigit() else None
            if maj is None or 1 <= maj <= 50:
                return {"label": f"{mod}.{sub}", "major_num": maj, "module_key": mod, "rest": rest, "kind": "sub"}

    m = _Q_MD_NUM_RE.match(s)
    if m:
        num = int(m.group(1))
        if 1 <= num <= 200:
            rest = (m.group(2) or "").strip()
            rest = re.sub(r"^(?:单选|多选|不定项|判断|填空|简答)(?:\s*[·•]\s*)?", "", rest)
            return {"label": str(num), "major_num": num, "module_key": "", "rest": rest, "kind": "std"}

    m = _Q_STD_NUM_RE.match(s)
    if m:
        num = int(m.group(1))
        rest = m.group(2).strip()
        if 1 <= num <= 200 and not _UNIT_GUARD_RE.match(rest):
            return {"label": str(num), "major_num": num, "module_key": "", "rest": rest, "kind": "std"}

    m = _Q_PAREN_NUM_RE.match(s)
    if m:
        num = int(m.group(1))
        rest = m.group(2).strip()
        if 1 <= num <= 200 and not _UNIT_GUARD_RE.match(rest):
            return {"label": str(num), "major_num": num, "module_key": "", "rest": rest, "kind": "paren"}

    return None


def _lookahead_has_options(stream: list[tuple[int, str]], start_idx: int, max_scan: int = 24) -> bool:
    seen_a = False
    seen_b = False
    fence = False
    bdepth = 0
    for j in range(start_idx, min(len(stream), start_idx + max_scan)):
        ln = stream[j][1]
        st = ln.strip()
        if st.startswith("```"):
            fence = not fence
            continue
        if j > start_idx:
            qh = _parse_question_header(ln, bdepth, fence)
            if qh and qh["kind"] != "paren":
                break
        m_opt = _OPT_LINE_RE.match(st)
        if m_opt:
            let = (m_opt.group(1) or m_opt.group(2) or m_opt.group(3)).upper()
            if let == "A":
                seen_a = True
            elif let == "B" and seen_a:
                seen_b = True
                break
        if _INLINE_A_OPT_RE.search(st):
            seen_a = True
        if seen_a and _INLINE_B_OPT_RE.search(st):
            seen_b = True
            break
        if _is_code_line(ln):
            bdepth = max(0, bdepth + ln.count("{") - ln.count("}"))
    return seen_a and seen_b


def _lookahead_starts_code_block(stream: list[tuple[int, str]], idx: int) -> bool:
    """Detect if stream[idx:] begins a multi-line standalone code block (>=2 code lines in next 4 non-empty lines)."""
    non_empty = []
    for j in range(idx, min(len(stream), idx + 7)):
        s = stream[j][1].strip()
        if s:
            non_empty.append(stream[j][1])
        if len(non_empty) >= 4:
            break
    if not non_empty or not _is_code_line(non_empty[0]):
        return False
    code_cnt = sum(1 for x in non_empty[:4] if _is_code_line(x))
    return code_cnt >= 2 or bool(_CODE_KEYWORDS_RE.search(non_empty[0]))


def _extract_code_identifiers(code_text: str) -> set[str]:
    stop = {
        "int", "float", "double", "void", "char", "bool", "const", "static", "return", "for", "while",
        "if", "else", "true", "false", "sizeof", "include", "define", "def", "with", "import", "from",
        "global", "device", "shared", "kernel", "threadIdx", "blockIdx", "blockDim", "gridDim",
    }
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code_text))
    # Also include single-letter PC comments like "// A", "// B" -> "PC"
    if re.search(r"//\s*[A-J]\b", code_text):
        toks.add("PC")
    return {t for t in toks if t not in stop}


def _match_clean_mother_template(code_text: str) -> dict | None:
    """Check if an OCR'd shared code block matches one of the 270+ clean course mother-templates."""
    if not code_text or len(code_text.strip()) < 35:
        return None
    templates = exam_pro.load_templates()
    if not templates:
        return None
    ids_q = _extract_code_identifiers(code_text)
    norm_q = re.sub(r"\s+", "", code_text.lower())
    best_score = 0.0
    best_tpl = None
    for tpl in templates:
        t_code = tpl.get("code") or ""
        if not t_code:
            continue
        ids_t = _extract_code_identifiers(t_code)
        jacc = (len(ids_q & ids_t) / max(1, min(len(ids_q), len(ids_t)))) if (ids_q and ids_t) else 0.0
        if jacc < 0.35 and len(norm_q) > 40:
            continue
        norm_t = re.sub(r"\s+", "", t_code.lower())
        seq = difflib.SequenceMatcher(None, norm_q[:700], norm_t[:700]).ratio()
        score = 0.55 * seq + 0.45 * jacc
        if score > best_score:
            best_score = score
            best_tpl = tpl
    if best_tpl and best_score >= 0.56:
        return {
            "title": best_tpl["title"],
            "category": best_tpl.get("category", ""),
            "code": best_tpl["code"],
            "score": round(best_score, 2),
        }
    return None


def _question_matches_group(q_item: dict, group: dict) -> bool:
    """Decide whether question belongs to an active shared code/material group."""
    r_start = group.get("range_start")
    r_end = group.get("range_end")
    maj = q_item.get("major_num")
    if r_start is not None and r_end is not None and maj is not None:
        return r_start <= maj <= r_end

    g_mod = group.get("module_key") or ""
    q_mod = q_item.get("module_key") or ""
    if g_mod and q_mod:
        return g_mod == q_mod

    # First question immediately after the shared code block ALWAYS binds to it
    if not group.get("bound_count", 0):
        return True

    q_text = q_item.get("text") or ""
    if _CODE_REF_WORDS_RE.search(q_text):
        return True

    g_ids = group.get("_identifiers") or set()
    if g_ids:
        q_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", q_text))
        if g_ids & q_toks:
            return True
    return False


def parse_exam_to_items(pages: list[dict] | None = None, raw_text: str = "", search_module=None) -> dict:
    """Split multi-page OCR results (or raw pasted exam text) into isolated single questions + shared code groups."""
    stream: list[tuple[int, str]] = []
    visual_gap_pages: set[int] = set()

    if pages:
        for p in pages:
            pnum = int(p.get("page_num") or 1)
            if p.get("has_visual_gap"):
                visual_gap_pages.add(pnum)
            cleaned = clean_page_text(p.get("text") or "")
            for ln in cleaned.split("\n"):
                stream.append((pnum, ln))
            stream.append((pnum, ""))
    elif raw_text:
        cleaned = clean_page_text(raw_text)
        for ln in cleaned.split("\n"):
            stream.append((1, ln))

    groups: list[dict] = []
    questions: list[dict] = []

    cur_q: dict | None = None
    pending_group: dict | None = None
    active_group: dict | None = None
    last_major_num: int | None = None
    in_fence = False
    brace_depth = 0

    def finalize_pending_group():
        nonlocal pending_group, active_group
        if not pending_group:
            return
        body = "\n".join(pending_group["lines"]).strip()
        # Strip markdown code fences if present so shared_ctx is clean code/material
        body_clean = re.sub(r"^```[a-zA-Z0-9_+#.-]*\s*\n|\n```\s*$", "", body).strip()
        code_lines_n = sum(1 for l in body_clean.splitlines() if _is_code_line(l))
        is_valid_group = (
            len(body_clean) >= 16
            and (
                pending_group.get("explicit")
                or pending_group.get("range_start") is not None
                or code_lines_n >= 2
            )
        )
        if is_valid_group:
            gid = f"G{len(groups) + 1}"
            tpl_match = _match_clean_mother_template(body_clean)
            first_line = next((l.strip() for l in body_clean.splitlines() if l.strip()), gid)
            fn_m = re.search(r"(?:void|def|class)\s+([A-Za-z_]\w*)", body_clean)
            short_title = pending_group.get("title") or (fn_m.group(1) if fn_m else first_line[:38])
            grp = {
                "group_id": gid,
                "title": short_title,
                "code": body_clean,
                "pages": sorted(pending_group["pages"]),
                "range_start": pending_group.get("range_start"),
                "range_end": pending_group.get("range_end"),
                "module_key": pending_group.get("module_key", ""),
                "matched_template": tpl_match,
                "bound_count": 0,
                "_identifiers": _extract_code_identifiers(body_clean),
                "_miss_streak": 0,
            }
            groups.append(grp)
            active_group = grp
        pending_group = None

    def finalize_cur_q():
        nonlocal cur_q, active_group, last_major_num
        if not cur_q:
            return
        q_body = "\n".join(cur_q["lines"]).strip()
        if not q_body:
            cur_q = None
            return
        cur_q["text"] = q_body
        cur_q["pages"] = sorted(cur_q["pages"])
        if cur_q.get("major_num") is not None:
            last_major_num = cur_q["major_num"]

        # Bind active shared code/material group if applicable
        bound_gid = ""
        if active_group:
            r_end = active_group.get("range_end")
            maj = cur_q.get("major_num")
            if r_end is not None and maj is not None and maj > r_end:
                active_group = None
            elif active_group.get("module_key") and cur_q.get("module_key") and active_group["module_key"] != cur_q["module_key"]:
                active_group = None
            elif _question_matches_group(cur_q, active_group):
                bound_gid = active_group["group_id"]
                active_group["bound_count"] += 1
                active_group["_miss_streak"] = 0
            else:
                active_group["_miss_streak"] += 1
                if active_group.get("range_end") is None and active_group["_miss_streak"] >= 1:
                    active_group = None

        cur_q["group_id"] = bound_gid
        questions.append(cur_q)
        cur_q = None

    def start_pending_group(pnum: int, title: str = "", r_start=None, r_end=None, init_line: str = "", explicit: bool = False):
        nonlocal pending_group
        if pending_group is None:
            pending_group = {
                "title": title,
                "range_start": r_start,
                "range_end": r_end,
                "module_key": "",
                "lines": [],
                "pages": {pnum},
                "explicit": explicit,
            }
        else:
            pending_group["pages"].add(pnum)
            if explicit:
                pending_group["explicit"] = True
            if r_start is not None:
                pending_group["range_start"] = r_start
                pending_group["range_end"] = r_end
            if title and not pending_group.get("title"):
                pending_group["title"] = title
        if init_line:
            pending_group["lines"].append(init_line)

    i = 0
    n_lines = len(stream)
    while i < n_lines:
        pnum, ln = stream[i]
        st = ln.strip()

        if st.startswith("```"):
            in_fence = not in_fence

        # 1. Explicit group range header (e.g. "阅读下列代码，回答第 6~13 题" or "14-22 SIMT 栈")
        gr = _parse_group_range(st) if not in_fence and brace_depth == 0 else None
        if gr:
            finalize_cur_q()
            finalize_pending_group()
            start_pending_group(pnum, title=gr[2], r_start=gr[0], r_end=gr[1], init_line="", explicit=True)
            i += 1
            continue

        # 2. Section heading (e.g. "一、单选题", "附加题") closes current question & open-ended group
        if not in_fence and brace_depth == 0 and _SECTION_HEADING_RE.match(st):
            finalize_cur_q()
            finalize_pending_group()
            active_group = None
            i += 1
            continue

        # 3. Shared material intro header ("题组材料", "共用代码", "Supposing the configuration...")
        if not in_fence and brace_depth == 0 and _SHARED_INTRO_RE.match(st):
            if cur_q is None or (len(cur_q["seen_opts"]) >= 2):
                finalize_cur_q()
                if pending_group and pending_group["lines"] and pending_group.get("range_start") is None:
                    finalize_pending_group()
                keep_line = "" if re.fullmatch(r"[\*【\s]*(?:题组材料|共用材料|共用代码|公共代码|公共材料)[\*】\s:：]*", st) else ln
                start_pending_group(pnum, init_line=keep_line, explicit=True)
                i += 1
                continue

        # 4. Post-option standalone shared code block detection!
        #    When cur_q has already collected options A & B (and is currently on C/D/E),
        #    a newly starting kernel/code block belongs to the NEXT question group, NOT Option D!
        qh_probe = _parse_question_header(ln, brace_depth, in_fence)
        if (
            cur_q is not None
            and qh_probe is None
            and len(cur_q["seen_opts"]) >= 2
            and not in_fence
            and brace_depth == 0
            and st
            and not _OPT_LINE_RE.match(st)
        ):
            starts_code = _lookahead_starts_code_block(stream, i)
            # Also catch 1-2 line prose preface right before a code block after Option D
            preface_before_code = (
                not starts_code
                and len(cur_q["last_opt_lines"]) >= 1
                and i + 1 < n_lines
                and (_lookahead_starts_code_block(stream, i + 1) or (i + 2 < n_lines and _lookahead_starts_code_block(stream, i + 2)))
                and bool(re.search(r"(?:以下|下列|如下|代码|程序|warp|设|假设|已知|following|suppose|consider)", st, re.I))
            )
            if starts_code or preface_before_code:
                finalize_cur_q()
                finalize_pending_group()
                start_pending_group(pnum, init_line=ln)
                if _is_code_line(ln):
                    brace_depth = max(0, brace_depth + ln.count("{") - ln.count("}"))
                i += 1
                continue

        # 5. Question header check
        qh = _parse_question_header(ln, brace_depth, in_fence)
        if qh:
            accept_new_q = True
            has_opts_ahead = _lookahead_has_options(stream, i)
            if qh["kind"] == "paren":
                # "(1) ... (2) ..." inside an open-ended coding question stays part of parent question
                # unless there is no active parent question OR it clearly has its own A/B/C/D options.
                if cur_q is not None and len(cur_q["seen_opts"]) < 2 and not has_opts_ahead:
                    accept_new_q = False
            elif cur_q is not None and len(cur_q["seen_opts"]) < 2 and not has_opts_ahead:
                # Guard against inner numbered sub-requirements ("1. 写出... 2. 说明...") inside open-ended Q61
                c_maj = cur_q.get("major_num")
                n_maj = qh.get("major_num")
                if c_maj is not None and n_maj is not None and c_maj >= 5 and n_maj < c_maj and qh["kind"] == "std":
                    accept_new_q = False
                elif last_major_num is not None and n_maj is not None and c_maj == last_major_num and n_maj == 1 and c_maj > 2:
                    accept_new_q = False

            if accept_new_q:
                finalize_cur_q()
                if pending_group:
                    if qh.get("module_key") and not pending_group.get("module_key"):
                        pending_group["module_key"] = qh["module_key"]
                    finalize_pending_group()

                first_text = f"{qh['label']}. {qh['rest']}".strip() if qh["rest"] else f"{qh['label']}."
                seen_opts: set[str] = set()
                if _INLINE_A_OPT_RE.search(first_text):
                    seen_opts.add("A")
                if _INLINE_B_OPT_RE.search(first_text):
                    seen_opts.add("B")
                cur_q = {
                    "label": qh["label"],
                    "major_num": qh["major_num"],
                    "module_key": qh["module_key"],
                    "lines": [first_text] if qh["rest"] else [],
                    "pages": {pnum},
                    "seen_opts": seen_opts,
                    "last_opt_lines": [],
                }
                i += 1
                continue

        # 6. Standalone code/material before the very first question (or after a finalized question)
        if cur_q is None:
            if st:
                start_pending_group(pnum, init_line=ln)
            elif pending_group and pending_group["lines"]:
                pending_group["lines"].append("")
        else:
            if st or (cur_q["lines"] and cur_q["lines"][-1] != ""):
                cur_q["lines"].append(ln)
            if st:
                cur_q["pages"].add(pnum)
                m_opt = _OPT_LINE_RE.match(st)
                if m_opt:
                    let = (m_opt.group(1) or m_opt.group(2) or m_opt.group(3)).upper()
                    cur_q["seen_opts"].add(let)
                    cur_q["last_opt_lines"] = [st]
                else:
                    if _INLINE_A_OPT_RE.search(st):
                        cur_q["seen_opts"].add("A")
                    if _INLINE_B_OPT_RE.search(st):
                        cur_q["seen_opts"].add("B")
                    if cur_q["seen_opts"]:
                        cur_q["last_opt_lines"].append(st)

        if not in_fence and (_is_code_line(ln) or brace_depth > 0):
            brace_depth = max(0, brace_depth + ln.count("{") - ln.count("}"))
        i += 1

    finalize_cur_q()
    finalize_pending_group()

    # Fallback: if the uploaded page(s) had NO question numbering at all, treat each non-empty page as 1 item
    if not questions and stream:
        by_page: dict[int, list[str]] = {}
        for pnum, ln in stream:
            by_page.setdefault(pnum, []).append(ln)
        for pnum, lns in sorted(by_page.items()):
            txt = "\n".join(lns).strip()
            if txt:
                questions.append({
                    "label": f"P{pnum}",
                    "major_num": pnum,
                    "module_key": "",
                    "text": txt,
                    "pages": [pnum],
                    "group_id": groups[0]["group_id"] if len(groups) == 1 else "",
                })

    # Clean internal fields on groups & compute bound ranges
    group_map = {g["group_id"]: g for g in groups}
    out_groups = []
    for g in groups:
        bound_labels = [q["label"] for q in questions if q.get("group_id") == g["group_id"]]
        out_groups.append({
            "group_id": g["group_id"],
            "title": g["title"],
            "code": g["code"],
            "pages": g["pages"],
            "range_start": g["range_start"],
            "range_end": g["range_end"],
            "bound_labels": bound_labels,
            "matched_template": g["matched_template"],
        })

    # Enrich each question with MCQ parse status, figure detection, and instant 2023-2025 past-exam pre-match
    out_questions = []
    past_hit_count = 0
    figure_count = 0
    for idx, q in enumerate(questions, start=1):
        q_txt = q["text"].strip()
        # Strip leading question number only when calling search.parse if needed, while preserving label for display
        parsed = search_module.parse(q_txt) if (search_module and hasattr(search_module, "parse")) else None
        if parsed:
            q_type = "multi" if parsed.get("multiple") else "single"
            opt_count = len(parsed.get("options") or [])
            is_neg = bool(parsed.get("selectFalse"))
        else:
            q_type = "open"
            opt_count = 0
            is_neg = False

        past_matches = exam_pro.match_past_exam(q_txt, search_module) if search_module else []
        top_past = past_matches[0] if past_matches else None
        if top_past:
            past_hit_count += 1

        mentions_fig = bool(_FIGURE_HINT_RE.search(q_txt))
        primary_page = q["pages"][0] if q.get("pages") else 1
        has_gap_on_page = any(p in visual_gap_pages for p in q.get("pages", []))
        attach_img = mentions_fig or (q_type == "open" and len(q_txt) < 45 and has_gap_on_page)
        if attach_img:
            figure_count += 1

        gid = q.get("group_id") or ""
        out_questions.append({
            "index": idx,
            "label": q["label"],
            "pages": q.get("pages") or [1],
            "primary_page": primary_page,
            "q_type": q_type,
            "option_count": opt_count,
            "negative": is_neg,
            "group_id": gid if gid in group_map else "",
            "attach_page_image": attach_img,
            "figure_detected": mentions_fig,
            "past_match": top_past,
            "text": q_txt,
        })

    return {
        "question_count": len(out_questions),
        "group_count": len(out_groups),
        "past_hit_count": past_hit_count,
        "figure_count": figure_count,
        "groups": out_groups,
        "questions": out_questions,
    }
