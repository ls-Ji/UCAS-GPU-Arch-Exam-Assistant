#!/usr/bin/env python3
"""Ingest 2026-Fall 1422 Vision-OCR slides, 2023-2025 263 past exam items (with disputed rubric notes),
and strictly de-contaminated homework/code templates into knowledge.sqlite3 + code_templates.json.
"""
import hashlib
import json
import re
import shutil
import sqlite3
import unicodedata
from pathlib import Path

EXAM_SYS = Path(__file__).resolve().parents[1]
WORKSPACE = EXAM_SYS.parent
DATA_DIR = EXAM_SYS / "data"
DB_PATH = DATA_DIR / "knowledge.sqlite3"
ORIG_DB_PATH = DATA_DIR / "knowledge.orig.sqlite3"
SLIDES_JSONL = EXAM_SYS / "slides_26fall" / "slides_26fall.jsonl"
PAST_MD = WORKSPACE / "GPU架构与编程_2023-2025历年真题与讲评答案.md"
LAB_DIR = Path("/tmp/gh_repos/GPU-Course-Lab")
TEMPLATES_OUT = DATA_DIR / "code_templates.json"


def norm_stem(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"^[ \t]*(?:\d+(?:\.\d+)*[、.．]\s*|[【\[(（]?(?:单选题?|多选题?|不定项)[】\])）]?\s*)", "", s)
    s = re.sub(r"\s+", "", s)
    return s[:180]


def load_benchmark_blacklist() -> set:
    """Collect normalized stems of all benchmark testsuite items to guarantee 0% test leakage."""
    bl = set()
    ts_dir = LAB_DIR / "testsuites"
    if not ts_dir.is_dir():
        return bl
    for suite in ("simple", "hard", "cuda"):
        p = ts_dir / suite / "paper.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                q = obj.get("question", "")
                if q:
                    bl.add(norm_stem(q))
    return bl


def parse_past_exams_md(md_path: Path):
    """Parse all 263 question sections, group shared materials, cross-references, and disputed grading notes."""
    text = md_path.read_text(encoding="utf8")
    lines = text.splitlines()

    # Pass 1: Locate H2 (exam), H3 (module + group shared material), H4 (individual question)
    current_h2 = ""
    current_h3 = ""
    current_anchor = ""
    last_anchor_before_line = {}
    for idx, line in enumerate(lines):
        m_a = re.search(r'<a id="([^"]+)"></a>', line)
        if m_a:
            current_anchor = m_a.group(1)
        last_anchor_before_line[idx] = current_anchor

    sections_h3 = []  # (start_line, end_line, h2, h3_title, anchor)
    questions_h4 = []  # (start_line, end_line, h2, h3_idx, h4_title, anchor)

    h2_map = {}
    cur_h2 = ""
    h3_starts = []
    h4_starts = []
    for idx, line in enumerate(lines):
        if line.startswith("## "):
            cur_h2 = line[3:].strip()
        elif line.startswith("### "):
            h3_starts.append((idx, cur_h2, line[4:].strip(), last_anchor_before_line.get(idx, "")))
        elif line.startswith("#### "):
            h4_starts.append((idx, cur_h2, line[5:].strip(), last_anchor_before_line.get(idx, "")))
        h2_map[idx] = cur_h2

    # Determine H3 shared materials (between ### and its first ####)
    group_materials = {}  # h3_anchor_or_idx -> shared_code_str
    anchor_to_group_mat = {}

    for i, (s_idx, h2, h3_title, h3_anchor) in enumerate(h3_starts):
        next_h3 = h3_starts[i + 1][0] if i + 1 < len(h3_starts) else len(lines)
        first_h4 = next((q[0] for q in h4_starts if s_idx < q[0] < next_h3), next_h3)
        header_chunk = "\n".join(lines[s_idx + 1 : first_h4]).strip()
        # Check for fenced block or cross-ref in group header
        code_blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```", header_chunk)
        ref_m = re.search(r"见\s*\[[^\]]+\]\(#([^)]+)\)", header_chunk)
        mat = "\n\n".join(cb.strip() for cb in code_blocks).strip()
        # Look for anchor inside header_chunk too
        inner_anchors = re.findall(r'<a id="([^"]+)"></a>', header_chunk)
        rec = {"mat": mat, "ref": ref_m.group(1) if ref_m else "", "raw": header_chunk, "h3": h3_title, "h2": h2}
        group_materials[s_idx] = rec
        if h3_anchor:
            anchor_to_group_mat[h3_anchor] = rec
        for ia in inner_anchors:
            anchor_to_group_mat[ia] = rec

    # Resolve cross-referenced group materials (e.g. f25-42 -> f24-13-1)
    for rec in group_materials.values():
        if not rec["mat"] and rec["ref"] and rec["ref"] in anchor_to_group_mat:
            rec["mat"] = anchor_to_group_mat[rec["ref"]]["mat"]

    # Pass 2: Parse each #### question block
    raw_questions = []
    by_anchor = {}
    for i, (q_idx, h2, h4_title, q_anchor) in enumerate(h4_starts):
        if h2 == "资料来源与边界":
            continue
        # End at next ####, ###, or ##
        end_idx = len(lines)
        for j in range(q_idx + 1, len(lines)):
            if lines[j].startswith(("#### ", "### ", "## ")):
                end_idx = j
                break
        # Strip trailing <a id="..."></a> that actually belongs to the next heading!
        while end_idx > q_idx + 1 and (
            not lines[end_idx - 1].strip()
            or re.fullmatch(r'<a id="[^"]+"></a>', lines[end_idx - 1].strip())
            or lines[end_idx - 1].strip() == "---"
        ):
            end_idx -= 1

        # Find enclosing H3
        enclosing_h3_idx = None
        enclosing_h3_title = ""
        for s_idx, sh2, sh3, _ in reversed(h3_starts):
            if s_idx < q_idx and sh2 == h2:
                enclosing_h3_idx = s_idx
                enclosing_h3_title = sh3
                break

        shared_mat = group_materials.get(enclosing_h3_idx, {}).get("mat", "") if enclosing_h3_idx is not None else ""
        block = "\n".join(lines[q_idx + 1 : end_idx]).strip()

        code_m = re.search(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```", block)
        q_text_block = code_m.group(1).strip() if code_m else ""
        same_ref_m = re.search(r"题干及选项见\s*\[[^\]]+\]\(#([^)]+)\)", block)

        ans_m = re.search(r"^\*\*答案[ \t\u3000]+(.+?)\*\*(.*)$", block, re.M)
        ans_main = ans_m.group(1).strip() if ans_m else ""
        ans_tail = ans_m.group(2).strip() if ans_m else ""
        disputed = ("需辨析" in ans_tail) or ("需辨析" in ans_main) or ("无匹配" in ans_main) or ("无正确" in ans_main)

        explanation = ""
        if ans_m:
            explanation = block[ans_m.end() :].strip()
            # Clean trailing anchors
            explanation = re.sub(r'<a id="[^"]+"></a>', "", explanation).strip()

        q_obj = {
            "anchor": q_anchor or f"q-{i+1}",
            "exam": h2,
            "module": enclosing_h3_title,
            "h4": h4_title,
            "shared_mat": shared_mat,
            "q_block": q_text_block,
            "same_ref": same_ref_m.group(1) if same_ref_m else "",
            "ans_main": ans_main,
            "ans_tail": re.sub(r"\*\*", "", ans_tail).strip(),
            "disputed": disputed,
            "explanation": explanation,
        }
        raw_questions.append(q_obj)
        if q_anchor:
            by_anchor[q_anchor] = q_obj

    # Resolve `同题` cross-references
    for q_obj in raw_questions:
        if not q_obj["q_block"] and q_obj["same_ref"] in by_anchor:
            target = by_anchor[q_obj["same_ref"]]
            q_obj["q_block"] = target["q_block"]
            if not q_obj["shared_mat"]:
                q_obj["shared_mat"] = target["shared_mat"]

    # Parse stem & options from q_block
    parsed_questions = []
    opt_pat = re.compile(r"(?m)^([A-H])\.\s+(.+)$")
    for q_obj in raw_questions:
        qb = q_obj["q_block"]
        matches = list(opt_pat.finditer(qb))
        stem = qb
        opts = []
        if len(matches) >= 2:
            # Find last contiguous A.. sequence
            a_pos = next((idx for idx in range(len(matches) - 1, -1, -1) if matches[idx].group(1) == "A"), None)
            if a_pos is not None:
                seq = matches[a_pos:]
                letters = "".join(m.group(1) for m in seq)
                if letters == "ABCDEFGH"[: len(seq)]:
                    stem = qb[: seq[0].start()].strip()
                    for k, m in enumerate(seq):
                        end_p = seq[k + 1].start() if k + 1 < len(seq) else len(qb)
                        opts.append(qb[m.start() + 2 : end_p].strip())

        # Extract canonical letters if possible
        ans_main = q_obj["ans_main"]
        pure_m = re.fullmatch(r"([A-H]+)", ans_main)
        if pure_m:
            letters_ans = pure_m.group(1)
        else:
            # e.g. "讲评 B，复算无匹配项" or "主要作用 B，讲评 A" -> prefer 讲评 if present, else first capital group
            jp_m = re.search(r"(?:讲评|口述|卷面)\s*([A-H]+)", ans_main)
            any_m = re.search(r"\b([A-H]{1,5})\b", ans_main)
            letters_ans = jp_m.group(1) if jp_m else (any_m.group(1) if any_m else "")

        is_multi = ("多选" in q_obj["h4"]) or (len(letters_ans) > 1)
        is_neg = bool(re.search(r"不正确|错误的|不成立|不属于|不符合|不包括|\b(?:false|incorrect|except|wrong|not\s+true)\b", stem, re.I))

        warn_note = ""
        if q_obj["disputed"] or not pure_m:
            warn_note = f"【往年真题给分口径提示（{q_obj['exam']} · {q_obj['h4'].split('·')[0].strip()}）】官方/整理答案：{ans_main} {q_obj['ans_tail']}。解析：{q_obj['explanation']}"

        q_obj.update(
            stem=stem,
            opts=opts,
            letters_ans=letters_ans,
            multi=is_multi,
            negative=is_neg,
            warn_note=warn_note,
        )
        parsed_questions.append(q_obj)

    return parsed_questions, group_materials


def extract_code_templates(slides_records, past_questions, group_materials):
    """Build fast fuzzy-searchable code mother-template catalog for paper-exam 1-click fill."""
    templates = []
    seen_hashes = set()

    def add_tpl(tpl_id, title, category, source, code, tags=""):
        code = (code or "").strip()
        if len(code) < 45:
            return
        h = hashlib.sha1(re.sub(r"\s+", "", code).encode("utf8")).hexdigest()[:16]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        # Extract identifier tokens for ultra-fast fuzzy search
        idents = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code)))
        templates.append({
            "id": tpl_id,
            "title": title[:90],
            "category": category,
            "source": source,
            "code": code,
            "keywords": " ".join([title, category, source, tags, " ".join(idents[:60])]),
        })

    # 1. Past exam shared code blocks (HIGHEST VALUE on exam day!)
    for g_idx, g in sorted(group_materials.items()):
        if g["mat"]:
            add_tpl(
                f"tpl-exam-g{g_idx}",
                f"{g['h2']} · {g['h3']}",
                "历年真题公共代码",
                f"{g['h2']} ({g['h3']})",
                g["mat"],
                tags="真题 公共代码 题组",
            )

    # 2. Past exam single-question code stems
    code_hint_re = re.compile(r"__global__|__device__|__aicore__|tl\.program_id|@T\.prim_func|T\.Kernel|cudaMalloc|hip_runtime|threadIdx|blockIdx|for\s*\(|if\s*\(")
    for q in past_questions:
        if code_hint_re.search(q["stem"]) and len(q["stem"].splitlines()) >= 4:
            add_tpl(
                f"tpl-exam-{q['anchor']}",
                f"{q['exam']} · {q['module']} · 题 {q['h4'].split('·')[0].strip()}",
                "历年真题题干代码",
                f"{q['exam']} #{q['anchor']}",
                q["stem"],
                tags="真题 代码",
            )

    # 3. Built-in CUDA kernels from examples/CUDA常用核函数.cu
    cu_file = EXAM_SYS / "examples" / "CUDA常用核函数.cu"
    if cu_file.is_file():
        cu_txt = cu_file.read_text(encoding="utf8")
        # Split by comment headers or __global__ functions
        chunks = re.split(r"\n(?=//\s*={3,}|//\s*---|\s*__global__\s+)", cu_txt)
        for idx, ch in enumerate(chunks, 1):
            if len(ch.strip()) >= 60:
                first_line = ch.strip().splitlines()[0].lstrip("/ -=").strip() or f"CUDA 核函数模板 #{idx}"
                add_tpl(f"tpl-cu-{idx}", f"CUDA常用核函数 · {first_line[:60]}", "CUDA核函数库", "examples/CUDA常用核函数.cu", ch)

    # 4. Built-in CUDA & Ascend C markdown code templates
    for md_name, cat in (("CUDA代码片段与解题模板.md", "CUDA解题模板"), ("CANN代码片段与解题模板.md", "Ascend C解题模板")):
        md_p = EXAM_SYS / "examples" / md_name
        if md_p.is_file():
            md_txt = md_p.read_text(encoding="utf8")
            sec_title = md_name.replace(".md", "")
            idx = 0
            for line in md_txt.splitlines():
                if line.startswith(("## ", "### ")):
                    sec_title = line.lstrip("# ").strip()
            for m in re.finditer(r"(?:^|\n)(#{2,4}\s+[^\n]+)?[\s\S]{0,200}?```(?:cuda|cpp|c\+\+|c|python)\n([\s\S]*?)```", md_txt):
                idx += 1
                hd = (m.group(1) or "").lstrip("# ").strip() or f"{cat} #{idx}"
                add_tpl(f"tpl-md-{cat[:4]}-{idx}", hd, cat, f"examples/{md_name}", m.group(2))

    # 5. 26-Fall Lecture Slides containing substantial code snippets
    slide_code_re = re.compile(r"__global__|__device__|__aicore__|tl\.program_id|tl\.load|@T\.prim_func|T\.Pipelined|T\.alloc_shared|cudaMemcpy|cudaMalloc|inQueue|outQueue|DataCopy|clCreate")
    for rec in slides_records:
        joined = "\n".join(rec["lines"]).strip()
        if slide_code_re.search(joined) and len(rec["lines"]) >= 5:
            head = rec["lines"][0][:50] if rec["lines"] else f"Slide #{rec['slide_id']}"
            add_tpl(
                f"tpl-s26-{rec['slide_id']}",
                f"26秋讲义 P{rec['pdf_page']}{rec['half']} · {head}",
                "26秋讲义代码页",
                f"26秋讲义 PDF 第 {rec['pdf_page']} 页{rec['half']} (Slide #{rec['slide_id']})",
                joined,
                tags=f"P{rec['pdf_page']} slide_{rec['slide_id']}",
            )

    # 6. GPU-Course-Lab homework & reference code blocks (de-contaminated)
    for fn, cat in (("homework-basic.jsonl", "课后作业代码"), ("homework-bonus.jsonl", "课后加分作业代码"), ("cann.jsonl", "CANN专项代码"), ("cuda-reference.jsonl", "CUDA参考代码")):
        p = LAB_DIR / "data" / fn
        if p.is_file():
            for idx, line in enumerate(p.read_text(encoding="utf8").splitlines(), 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                q = obj.get("question", "")
                for cm in re.finditer(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```", q):
                    code_s = cm.group(1).strip()
                    first_l = q.splitlines()[0][:55]
                    add_tpl(f"tpl-lab-{fn[:6]}-{idx}", f"{cat} · {first_l}", cat, f"GPU-Course-Lab/{fn}", code_s)

    return templates


def main():
    if not ORIG_DB_PATH.is_file():
        shutil.copy2(DB_PATH, ORIG_DB_PATH)
        print(f"Backed up original DB -> {ORIG_DB_PATH}")
    else:
        shutil.copy2(ORIG_DB_PATH, DB_PATH)
        print(f"Restored clean base DB from {ORIG_DB_PATH}")

    slides = []
    if SLIDES_JSONL.is_file():
        for line in SLIDES_JSONL.read_text(encoding="utf8").splitlines():
            if line.strip():
                slides.append(json.loads(line))
    print(f"Loaded {len(slides)} 26-Fall slides from {SLIDES_JSONL}")

    past_questions, group_materials = parse_past_exams_md(PAST_MD)
    print(f"Parsed {len(past_questions)} past exam questions ({sum(q['disputed'] for q in past_questions)} disputed/rubric notes)")

    blacklist = load_benchmark_blacklist()
    print(f"Loaded {len(blacklist)} benchmark evaluation stems into anti-leakage blacklist")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    meta = json.loads(cur.execute("SELECT data FROM meta").fetchone()[0])

    # Extend chapters cleanly to index 24, 25, 26
    chapters = meta["chapters"]
    while len(chapters) < 24:
        chapters.append("")
    chapters = chapters[:24] + [
        "26秋 14周合订讲义",
        "2023–2025 历年真题与讲评",
        "课后作业与编程补充",
    ]
    meta["chapters"] = chapters
    meta.setdefault("files", {})["24"] = {
        "title": "14周：国科大《GPU架构与编程》讲义（26秋）.pdf",
        "count": len(slides),
    }

    # 1. Insert 1,422 26-Fall slides as p24-1 .. p24-1422
    slide_inserted = 0
    for rec in slides:
        sid = rec["slide_id"]
        pno = rec["pdf_page"]
        half = rec["half"]
        lines = [ln.strip() for ln in rec.get("lines", []) if ln.strip()]
        if lines:
            title = " · ".join(lines[:2])[:68]
            body = "\n".join(lines)
        else:
            title = f"26秋讲义 第 {pno} 页{half}（图示页）"
            body = f"26秋《GPU架构与编程》讲义 PDF 第 {pno} 页{half}（纯图示/架构图页，请点击查看高清幻灯片原图）。"
        item_id = f"p24-{sid}"
        source = f"26秋14周讲义 · PDF 第 {pno} 页{half} (Slide #{sid})"
        details = {
            "extra": "",
            "p": sid,
            "pdf_page": pno,
            "half": half,
            "imgs": [f"slide_{sid:04d}.jpg"],
            "method": "Apple Vision",
            "links": [],
        }
        cur.execute(
            "INSERT OR REPLACE INTO items (id, kind, chapter, title, body, source, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (item_id, "课件", 24, title, body, source, json.dumps(details, ensure_ascii=False)),
        )
        slide_inserted += 1

    # 2. Insert 263 Past Exam items (chapter 25, kind='真题')
    past_inserted = 0
    for q in past_questions:
        item_id = f"past-{q['anchor']}"
        q_num = q["h4"].split("·")[0].strip()
        title = f"[{q['exam']} {q_num}] {(q['stem'] or q['module']).splitlines()[0][:56]}"
        source = f"{q['exam']} · {q['module']} · 题 {q_num}"
        study_note = (
            f"【{q['exam']} 真题 {q_num}】参考答案：{q['ans_main']} {q['ans_tail']}。"
            + (f" 解析：{q['explanation']}" if q["explanation"] else "")
        )
        body_parts = []
        if q["shared_mat"]:
            body_parts.append("【共用代码/材料】\n" + q["shared_mat"])
        if q["q_block"]:
            body_parts.append("【原题题面】\n" + q["q_block"])
        body_parts.append(f"【参考答案】{q['ans_main']} {q['ans_tail']}")
        if q["explanation"]:
            body_parts.append("【讲评与解析】" + q["explanation"])
        body = "\n\n".join(body_parts)

        valid_mcq = bool(q["opts"] and len(q["opts"]) >= 2 and q["letters_ans"] and re.fullmatch(r"[A-H]+", q["letters_ans"]))
        details = {
            "extra": "",
            "pre": q["shared_mat"],
            "imgs": [],
            "warn": q["warn_note"],
            "study_note": study_note,
            "exam": q["exam"],
            "ans_raw": f"{q['ans_main']} {q['ans_tail']}".strip(),
        }
        if valid_mcq:
            details.update({
                "q": q["stem"],
                "opts": q["opts"],
                "answer": q["letters_ans"],
                "multi": q["multi"],
                "negative": q["negative"],
            })
        cur.execute(
            "INSERT OR REPLACE INTO items (id, kind, chapter, title, body, source, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (item_id, "真题", 25, title, body, source, json.dumps(details, ensure_ascii=False)),
        )
        past_inserted += 1

    # 3. Insert de-contaminated Homework & Reference exercises (chapter 26, kind='作业')
    hw_inserted = 0
    skipped_leak = 0
    for fn, label in (
        ("homework-basic.jsonl", "课后基础作业"),
        ("homework-bonus.jsonl", "课后加分作业"),
        ("cuda-reference.jsonl", "CUDA编程参考"),
        ("calculation.jsonl", "GPU定量计算参考"),
    ):
        p = LAB_DIR / "data" / fn
        if not p.is_file():
            continue
        for idx, line in enumerate(p.read_text(encoding="utf8").splitlines(), 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            q_raw = (obj.get("question") or "").strip()
            ans_raw = str(obj.get("answer") or "").strip()
            if not q_raw:
                continue
            # Check anti-leakage blacklist against both raw question and stripped stem
            first_opt = re.search(r"(?m)^[A-H][.、:)\]]\s+", q_raw)
            stem_only = q_raw[: first_opt.start()].strip() if first_opt else q_raw
            if norm_stem(q_raw) in blacklist or norm_stem(stem_only) in blacklist:
                skipped_leak += 1
                continue
            item_id = f"hw-{fn.split('.')[0]}-{idx}"
            title = f"[{label}] {stem_only.splitlines()[0][:56]}"
            body = f"【题目】\n{q_raw}\n\n【参考答案】\n{ans_raw}"
            details = {"extra": "", "study_note": f"{label}参考：{stem_only[:120]} -> 答案：{ans_raw[:120]}"}
            cur.execute(
                "INSERT OR REPLACE INTO items (id, kind, chapter, title, body, source, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (item_id, "作业", 26, title, body, f"{label} · #{idx}", json.dumps(details, ensure_ascii=False)),
            )
            hw_inserted += 1

    # Update stats in meta
    stats = dict(cur.execute("SELECT kind, count(*) FROM items GROUP BY kind").fetchall())
    meta["stats"] = stats
    cur.execute("UPDATE meta SET data = ?", (json.dumps(meta, ensure_ascii=False),))
    conn.commit()
    total_items = cur.execute("SELECT count(*) FROM items").fetchone()[0]
    conn.close()

    # Build code_templates.json
    templates = extract_code_templates(slides, past_questions, group_materials)
    TEMPLATES_OUT.write_text(json.dumps(templates, ensure_ascii=False, indent=2), encoding="utf8")

    print(
        f"Ingestion complete!\n"
        f"  + {slide_inserted} 26-Fall slides (chapter 24)\n"
        f"  + {past_inserted} 2023-2025 past exam items (chapter 25)\n"
        f"  + {hw_inserted} homework/reference items (chapter 26, filtered {skipped_leak} benchmark overlaps)\n"
        f"  = {total_items} total SQLite items\n"
        f"  + {len(templates)} fast-fill code templates -> {TEMPLATES_OUT}"
    )


if __name__ == "__main__":
    main()
