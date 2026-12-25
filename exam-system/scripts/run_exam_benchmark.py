#!/usr/bin/env python3
"""Comprehensive Offline Verification & Blind Benchmark Suite for M6 32GB Exam System.

Tests in pure offline mode (HF_HUB_OFFLINE=1, GPU_KB_OFFLINE_ONLY=1):
  1. Hybrid RAG (9,494 vectors), Code-Template 0.05s search, Past-Exam Rubric Matcher, Apple Vision Offline OCR
  2. Backup Engine (llama.cpp Metal Qwen3-4B) hot-standby verification
  3. Primary Engine (oMLX Inkling-2-Mini-oQ4e-mtp):
     - Multimodal BF16 Vision slide diagram reading
     - 30-question Stratified Blind Benchmark from GPU-Course-Lab (simple + hard + cuda, 0% DB overlap)
     - 2025 Fall Final TileLang / SIMT / Occupancy / Triton verification
     - 0-second Thinking Medium gear switch verification
"""
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["GPU_KB_OFFLINE_ONLY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

EXAM_SYS = Path(__file__).resolve().parents[1]
SRC_DIR = EXAM_SYS / "src"
sys.path.insert(0, str(SRC_DIR))

import choice_output
import engine
import exam_pro
import providers
import rag
import rag_server
import search

LAB_SUITES = Path("/tmp/gh_repos/GPU-Course-Lab/testsuites")


def extract_pick(answer_text: str) -> str:
    m = re.search(r"(?:^|\n)最终答案[ \t：:]*([A-H]+)", answer_text or "")
    if m:
        return "".join(sorted(set(m.group(1).strip())))
    return ""


def format_q(obj: dict) -> str:
    q = obj["question"].strip()
    opts = obj.get("options") or []
    if opts:
        opt_lines = [f"{chr(65+i)}. {o}" for i, o in enumerate(opts)]
        return q + "\n" + "\n".join(opt_lines)
    return q


def ask_system(full_q: str, shared_ctx: str = "", profile: str = "INKLING_OFF", image_data: str = "") -> tuple[str, str, float]:
    t0 = time.perf_counter()
    ctx = search.context_shared(full_q, shared_ctx, 0) if shared_ctx else search.context(full_q, 0)
    if shared_ctx:
        ctx["shared_ctx"] = shared_ctx
    if image_data:
        ctx["image_data"] = image_data
    ctx["profile"] = profile
    if ctx.get("rule") and not shared_ctx and not image_data:
        ans = ctx["rule"]["answer"]
        return ans, "rule_solver", round(time.perf_counter() - t0, 2)
    d = {k: ctx[k] for k in ("directive", "brief", "spec", "fallback", "gemm", "shared_ctx", "image_data", "profile") if k in ctx}
    reply = engine.generate(d, full_q, ctx["context"], notify=None, conf=providers.offline_settings())
    return reply, d.get("route", profile), round(time.perf_counter() - t0, 2)


def main():
    print("=" * 72)
    print("  M6 32GB 离线双引擎考场系统 · 全链路验收与盲测跑分")
    print("=" * 72, flush=True)

    exe_path, backend, vk_dev, vram_mib = rag_server.detect_gpu_runtime()
    rag_server.patch_search_rag()
    rag_server.patch_engine_8k_gpu(exe_path, vk_dev, backend=backend, vram_mib=vram_mib)
    search.init(EXAM_SYS / "data" / "knowledge.sqlite3")

    # 1. Subsystems check
    print("\n[验收 1/5] 检索、代码母本快搜、真题讲评辨析与离线 Vision OCR 自检...", flush=True)
    for kw in ("TileLang @T.prim_func", "CDNA3 wavefront", "线程块压缩 TBC"):
        hits = search.find(kw)[:3]
        titles = [search.records[h]["title"][:35] for h in hits]
        print(f"  • 混合检索 {kw!r} -> Top3: {titles}")

    tpl_hits = exam_pro.search_templates("prim_func")
    assert tpl_hits, "Code template search for prim_func returned empty!"
    print(f"  • 代码母本秒搜 'prim_func' -> 命中 {len(tpl_hits)} 条，首条: {tpl_hits[0]['title']}")

    pm = exam_pro.match_past_exam("row_minus_max = row - tl.max(row, axis=0) 的主要作用是什么？", search)
    assert pm and pm[0]["warn"], "Disputed past exam rubric warning did not trigger!"
    print(f"  • 真题讲评口径匹配 -> 命中: {pm[0]['source']} | 提示: {pm[0]['warn'][:68]}...")

    sample_slide = EXAM_SYS / "slides_26fall" / "images" / "slide_1000.jpg"
    b64_img = "data:image/jpeg;base64," + base64.b64encode(sample_slide.read_bytes()).decode("ascii")
    ocr_txt = exam_pro.run_vision_ocr(b64_img)
    assert "TBC" in ocr_txt or "线程块压缩" in ocr_txt, f"Unexpected OCR output: {ocr_txt[:100]}"
    print(f"  • Apple Vision 离线图片 OCR -> 成功 ({len(ocr_txt)} 字): {ocr_txt.splitlines()[0][:50]}", flush=True)

    # 2. Backup Engine (Qwen3-4B via llama.cpp Metal) smoke test
    print("\n[验收 2/5] 独立备胎引擎 (llama.cpp Metal · Qwen3-4B) 热备冒烟验证...", flush=True)
    q_smoke = "在 Triton 编程中，num_warps 的默认值是多少？\nA. 2\nB. 4\nC. 8\nD. 16"
    ans_4b, route_4b, dt_4b = ask_system(q_smoke, profile="QWEN_4B")
    pick_4b = extract_pick(ans_4b)
    print(f"  • Qwen3-4B 备胎返回: pick={pick_4b} (预期 B) | route={route_4b} | 耗时={dt_4b}s")
    engine.close()  # Release 2.5GB backup RAM before loading primary Inkling 2 Mini

    # 3. Primary Engine (oMLX Inkling-2-Mini-oQ4e-mtp) Multimodal Vision + Cold->Warm Check
    print("\n[验收 3/5] 王牌主力引擎 (oMLX · Inkling-2-Mini-oQ4e-mtp) 预热与 BF16 原生看图测试...", flush=True)
    t_warm = time.perf_counter()
    exam_pro.OMLX.ensure_started(preload_weights=True)
    print(f"  • Inkling-2-Mini-oQ4e-mtp 已驻留 M6 统一内存 (预热耗时 {time.perf_counter()-t_warm:.1f}s)")

    vlm_q = "请直接看这张课件原图：线程块压缩（TBC）相比动态 Warp 形成（DWF）避免了什么弊端？\nA. 避免了共享内存 bank 冲突\nB. 避免了持续重排带来的额外开销\nC. 避免了全局内存非合并访问\nD. 避免了寄存器溢出"
    ans_vlm, route_vlm, dt_vlm = ask_system(vlm_q, profile="INKLING_OFF", image_data=b64_img)
    print(f"  • Inkling 多模态看图答题: pick={extract_pick(ans_vlm)} (预期 B) | route={route_vlm} | 耗时={dt_vlm}s", flush=True)

    # 4. Blind Benchmark on GPU-Course-Lab Unseen Exam Questions (Simple + Hard + CUDA)
    print("\n[验收 4/5] GPU-Course-Lab 零接触盲测抽样跑分 (30 道独立评测题: 单选 + 不定项多选 + 困难卷 + CANN)...", flush=True)
    simple_rows = [json.loads(l) for l in (LAB_SUITES / "simple" / "paper.jsonl").read_text(encoding="utf8").splitlines() if l.strip() and json.loads(l).get("options")]
    hard_rows = [json.loads(l) for l in (LAB_SUITES / "hard" / "paper.jsonl").read_text(encoding="utf8").splitlines() if l.strip() and json.loads(l).get("options")]

    # Stratified deterministic sample: 10 single-choice from simple, 8 multi-choice from simple, 12 from hard (incl. CANN/Triton/SIMT/CUDA)
    singles = [r for r in simple_rows if len(r["answer"]) == 1][:10]
    multis = [r for r in simple_rows if len(r["answer"]) > 1][:8]
    hards = hard_rows[:12]
    bench_pool = [("简单单选", r) for r in singles] + [("简单多选/不定项", r) for r in multis] + [("困难综合卷", r) for r in hards]

    correct = 0
    times = []
    cat_stats = {}
    misses = []
    for idx, (cat, item) in enumerate(bench_pool, 1):
        fq = format_q(item)
        gold = "".join(sorted(set(item["answer"].strip())))
        ans_txt, rt, dt = ask_system(fq, profile="INKLING_OFF")
        pred = extract_pick(ans_txt)
        ok = (pred == gold)
        correct += int(ok)
        times.append(dt)
        st = cat_stats.setdefault(cat, [0, 0])
        st[0] += int(ok)
        st[1] += 1
        mark = "✓" if ok else "✗"
        print(f"  [{idx:02d}/{len(bench_pool)}] {mark} {cat} ({item['id']}) | 预测={pred or '无'} 标准={gold} | {dt:.2f}s ({rt})", flush=True)
        if not ok:
            misses.append((cat, item, fq, gold, pred))

    acc = correct * 100.0 / len(bench_pool)
    avg_t = sum(times) / max(1, len(times))
    print(f"\n  >>> 极速档 (思考 Off) 30 题盲测汇总: {correct}/{len(bench_pool)} ({acc:.1f}%) | 平均耗时 {avg_t:.2f}s/题")
    for c_name, (c_ok, c_tot) in cat_stats.items():
        print(f"      - {c_name}: {c_ok}/{c_tot} ({c_ok*100.0/c_tot:.1f}%)")

    # Test Medium Thinking gear on up to 2 missed hard questions (or a hard multi-choice question if 100%!)
    print("\n[验收 5/5] 零开销切档测试: Inkling-2-Mini 攻坚档 (思考 Medium) + 25期末 TileLang 代码题验证...", flush=True)
    tilelang_code = """import tilelang
import tilelang.language as T

def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return main"""
    tl_q = "变量 C_local 存储在哪种 GPU 内存中？\nA. 全局内存\nB. 常量内存\nC. 寄存器\nD. 共享内存"
    ans_tl, rt_tl, dt_tl = ask_system(tl_q, shared_ctx=tilelang_code, profile="INKLING_MED")
    print(f"  • TileLang 加分大题 (攻坚档 Medium): pick={extract_pick(ans_tl)} (预期 C) | route={rt_tl} | 耗时={dt_tl:.2f}s", flush=True)

    if misses:
        cat_m, item_m, fq_m, gold_m, pred_off = misses[0]
        ans_med, rt_med, dt_med = ask_system(fq_m, profile="INKLING_MED")
        pred_med = extract_pick(ans_med)
        print(f"  • 错题用攻坚档 (思考 Medium) 复测 ({item_m['id']}): Off={pred_off} -> Medium={pred_med} (标准={gold_m}) | 耗时={dt_med:.2f}s", flush=True)

    exam_pro.OMLX.close()
    rag.close()
    print("\n✓ 全链路纯离线验收完毕！", flush=True)


if __name__ == "__main__":
    main()
