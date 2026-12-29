import base64
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import answers
import batch_exam
import search


class BatchExamPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db_path = ROOT / "data" / "knowledge.sqlite3"
        if db_path.is_file():
            search.init(db_path)

    def test_30_page_paper_exam_split_and_shared_code_binding(self):
        """Simulate a 30-page exam with cross-page stems/options, shared code groups, figures, and coding subparts."""
        pages = []
        # Pages 1..25: 50 questions across 25 pages (2 questions/page + shared code groups)
        pages.append({
            "page_num": 1,
            "has_visual_gap": False,
            "text": (
                "中国科学院大学期末考试试卷\n"
                "姓名：______ 学号：______ 培养单位：______\n"
                "一、选择题\n"
                "1. If we want to allocate an array of v integer elements in CUDA device global memory, "
                "what would be an appropriate expression for the second argument of the cudaMalloc() call?\n"
                "A. n\n"
                "B. v\n"
                "第 1 页 / 共 30 页"
            ),
        })
        pages.append({
            "page_num": 2,
            "has_visual_gap": False,
            "text": (
                "- 2 -\n"
                "C. n * sizeof(int)\n"
                "D. v * sizeof(int)\n\n"
                "2. 以下具有图形渲染（Rendering）能力的 GPU 是？（多选）\n"
                "A. NVIDIA GeForce RTX 4090\n"
                "B. 摩尔线程 MTT S80\n"
                "C. 摩尔线程 MTT S70\n"
                "D. AMD Radeon RX 7000\n"
                "2 / 30"
            ),
        })
        # Explicit range shared code across pages 3-5 for Q3..Q6
        pages.append({
            "page_num": 3,
            "has_visual_gap": False,
            "text": (
                "阅读下列代码，回答第 3~6 题：\n"
                "__global__ void PictureKernel(float* d_Pin, float* d_Pout, int height, int width) {\n"
                "    int Row = blockIdx.y * blockDim.y + threadIdx.y;\n"
                "    int Col = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "    if ((Row < height) && (Col < width)) {\n"
                "        d_Pout[Row * width + Col] = 2.0 * d_Pin[Row * width + Col];\n"
                "    }\n"
                "}\n"
                "3. 若 height=599, width=799, blockDim=(32,32)，总共启动多少个线程块？\n"
                "A. 450\nB. 475\nC. 480\nD. 500\n"
                "第 3 页 共 30 页"
            ),
        })
        for p_idx, q_no in enumerate(range(4, 7), start=4):
            pages.append({
                "page_num": p_idx,
                "has_visual_gap": False,
                "text": f"{q_no}. 在该 PictureKernel 配置下，第 {q_no} 小题对应的线程束数量为？\nA. 7600\nB. 13824\nC. 14592\nD. 15200\n- {p_idx} -",
            })

        # Page 7: Q7 standalone, then post-option un-ranged stackKernel shared block for Q8..Q9
        pages.append({
            "page_num": 7,
            "has_visual_gap": False,
            "text": (
                "7. What are the components of Memory partition unit? (多选)\n"
                "A. L1 cache\nB. L2 cache\nC. frame buffer\nD. raster operation (ROP)\n\n"
                "初始 warp 大小为 4。下列掩码从左到右按 threadIdx.x = 0、1、2、3 排列。\n"
                "int N = 3;\n"
                "__global__ void stackKernel() {\n"
                "    int index = threadIdx.x;          // A\n"
                "    if (index < N) {                  // B\n"
                "        if (index % 2 == 0) {         // C\n"
                "            if (index != 0) {         // D\n"
                "            } else {                  // E\n"
                "            }                         // F\n"
                "        } else {                      // G\n"
                "        }                             // H\n"
                "    } else {                          // I\n"
                "    }\n"
                "    __syncthreads();                  // J\n"
                "}\n"
            ),
        })
        pages.append({
            "page_num": 8,
            "has_visual_gap": False,
            "text": (
                "8. 最内层 if (index != 0) 对应 PC D 和 E 的分支收敛点是哪一个 PC？\n"
                "A. A\nB. F\nC. H\nD. J\n"
                "9. 执行 PC = E 时，活跃掩码是什么？\n"
                "A. 1000\nB. 0100\nC. 0010\nD. 0001\n"
            ),
        })
        # Fill pages 9..29 with 2 conceptual MCQs per page (Q10..Q51) + figure question on P29 + open coding Q52 on P30
        q_cur = 10
        for p_no in range(9, 29):
            t_lines = []
            for _ in range(2):
                t_lines.append(
                    f"{q_cur}. 关于 GPU 存储层次与缓存机制的第 {q_cur} 题，下列说法正确的是？\n"
                    f"A. 选项A_{q_cur}\nB. 选项B_{q_cur}\nC. 选项C_{q_cur}\nD. 选项D_{q_cur}"
                )
                q_cur += 1
            t_lines.append(f"第 {p_no} 页 共 30 页")
            pages.append({"page_num": p_no, "has_visual_gap": False, "text": "\n\n".join(t_lines)})

        # Page 29: Figure question
        pages.append({
            "page_num": 29,
            "has_visual_gap": True,
            "text": (
                f"{q_cur}. 如下图所示的 SIMT 核心流水线框图中，负责收集寄存器操作数的部件是？\n"
                "A. Scoreboard\nB. Operand Collector\nC. Issue Unit\nD. LD/ST Unit\n"
                "第 29 页 / 共 30 页"
            ),
        })
        fig_q_label = str(q_cur)
        q_cur += 1

        # Page 30: Open-ended Ascend C coding question with (1)(2)(3) sub-questions
        pages.append({
            "page_num": 30,
            "has_visual_gap": False,
            "text": (
                f"{q_cur}. (25分) 请补全 Ascend C 算子核函数并回答以下小问：\n"
                "(1) 写出 CopyIn 阶段的 DataCopy 与 EnQue 调用；\n"
                "(2) 写出 Compute 阶段的 DeQue 与 FreeTensor 调用；\n"
                "(3) 解释 TQue 双缓冲如何隐藏访存延迟。\n"
                "第 30 页 / 共 30 页"
            ),
        })
        open_q_label = str(q_cur)

        self.assertEqual(len(pages), 30)
        parsed = batch_exam.parse_exam_to_items(pages=pages, search_module=search)

        self.assertEqual(parsed["question_count"], 51)
        self.assertEqual(parsed["group_count"], 2)

        q_by_label = {q["label"]: q for q in parsed["questions"]}
        # Q1 merged across Page 1 and Page 2 cleanly with all 4 options
        self.assertEqual(q_by_label["1"]["pages"], [1, 2])
        self.assertEqual(q_by_label["1"]["option_count"], 4)
        self.assertEqual(q_by_label["1"]["group_id"], "")

        # Q3..Q6 bound to G1 (PictureKernel), Q7 unbound
        g1_id = parsed["groups"][0]["group_id"]
        g2_id = parsed["groups"][1]["group_id"]
        for lbl in ("3", "4", "5", "6"):
            self.assertEqual(q_by_label[lbl]["group_id"], g1_id)
        self.assertEqual(q_by_label["7"]["group_id"], "")
        self.assertNotIn("__global__", q_by_label["7"]["text"])

        # Q8..Q9 bound to G2 (stackKernel), Q10 automatically detached!
        self.assertEqual(q_by_label["8"]["group_id"], g2_id)
        self.assertEqual(q_by_label["9"]["group_id"], g2_id)
        self.assertEqual(q_by_label["10"]["group_id"], "")

        # Figure question detected on Page 29 ONLY
        self.assertTrue(q_by_label[fig_q_label]["attach_page_image"])
        self.assertFalse(q_by_label["8"]["attach_page_image"])

        # Open-ended coding question kept (1)(2)(3) together
        self.assertEqual(q_by_label[open_q_label]["q_type"], "open")
        self.assertIn("(1)", q_by_label[open_q_label]["text"])
        self.assertIn("(3)", q_by_label[open_q_label]["text"])

    def test_large_queue_direct_done_priority_and_cancel(self):
        """Verify >5 tasks batch queueing, instant deterministic recording, priority jump, and batch cancellation."""
        batch_id = "b_unittest_queue"
        # 1. Instant deterministic verifier recording
        k_direct = answers.add_direct_done(
            "1. 测试确定性验算",
            {"mode": "网格尺寸验算", "answer": "横向 25 × 纵向 19 = 475", "pick": "B"},
            {"context": "ctx", "sources": []},
            chapter=0,
            batch_id=batch_id,
            q_label="1",
            pages="P1",
        )
        self.assertTrue(k_direct)

        # 2. Enqueue 12 waiting tasks cleanly without hitting old 5-task cap
        with answers.work_cond:
            saved_deque = list(answers.work_deque)
            answers.work_deque.clear()
            try:
                keys = []
                for idx in range(2, 14):
                    snap = answers.add(
                        f"{idx}. 批量测试题 #{idx}\nA. 1\nB. 2\nC. 3\nD. 4",
                        {"context": "测试资料依据", "sources": []},
                        chapter=0,
                        batch_id=batch_id,
                        q_label=str(idx),
                        pages=f"P{idx}",
                    )
                    keys.append(snap["item"]["id"])

                self.assertEqual(len(answers.work_deque), 12)
                # Prioritize the last task (#13) and verify it jumps to index 0 of work_deque
                tail_key = keys[-1]
                answers.prioritize(tail_key, batch_id=batch_id)
                self.assertEqual(answers.work_deque[0][0], tail_key)

                bsnap = answers.batch_snapshot(batch_id)
                self.assertEqual(bsnap["total"], 13)
                self.assertEqual(bsnap["done"], 1)
                self.assertEqual(bsnap["items"][0]["pick"], "B")
                self.assertEqual(bsnap["waiting"], 12)

                # Cancel the remaining waiting tasks in this batch
                csnap = answers.cancel_batch(batch_id)
                self.assertEqual(csnap["waiting"], 0)
                self.assertEqual(csnap["cancelled"], 12)
                self.assertEqual(len(answers.work_deque), 0)
            finally:
                answers.work_deque.extend(saved_deque)

    def test_native_batch_ocr_session(self):
        """Test real offline Apple Vision batch-ocr binary on a rendered PNG image."""
        if not batch_exam.BATCH_OCR_BIN.is_file():
            self.skipTest("batch-ocr binary not present on non-macOS host")
        # Pick any existing slide image or render a tiny test JPEG via AppKit/CoreGraphics
        sample_imgs = sorted((ROOT / "slides_26fall" / "images").glob("slide_*.jpg"))
        if not sample_imgs:
            self.skipTest("No sample slide image available")
        raw_b64 = "data:image/jpeg;base64," + base64.b64encode(sample_imgs[0].read_bytes()).decode("ascii")
        sess = batch_exam.create_session()
        bid = sess["batch_id"]
        try:
            added = batch_exam.add_files_to_session(bid, [{"name": "exam_p1.jpg", "data_url": raw_b64}])
            self.assertEqual(added["added_count"], 1)
            self.assertEqual(added["page_count"], 1)
            img_bytes = batch_exam.get_page_image_bytes(bid, "page_0001.jpg")
            self.assertGreater(len(img_bytes), 1000)
            durl = batch_exam.get_page_data_url(bid, 1)
            self.assertTrue(durl.startswith("data:image/jpeg;base64,"))
        finally:
            shutil.rmtree(batch_exam.SESSION_ROOT / bid, ignore_errors=True)

    def test_http_handler_batch_endpoints_end_to_end(self):
        """Exercise /api/batch/* HTTP handler paths end-to-end without opening sockets."""
        import io
        from email.message import Message
        import rag_server
        import server

        rag_server.patch_search_rag()

        class DummyServer:
            server_port = 17640

        def invoke_handler(method, path, body=None):
            payload = batch_exam.json.dumps(body, ensure_ascii=False).encode("utf8") if body is not None else b""
            h = server.Handler.__new__(server.Handler)
            h.server = DummyServer()
            h.command = method
            h.path = path
            h.request_version = "HTTP/1.1"
            hdrs = Message()
            hdrs["Host"] = "127.0.0.1:17640"
            hdrs["Origin"] = "http://127.0.0.1:17640"
            if body is not None:
                hdrs["Content-Type"] = "application/json"
                hdrs["Content-Length"] = str(len(payload))
            h.headers = hdrs
            h.rfile = io.BytesIO(payload)
            h.wfile = io.BytesIO()
            captured = {}
            h.send_response = lambda code, msg=None: captured.setdefault("status", code)
            h.send_header = lambda k, v: captured.setdefault("headers", {}).__setitem__(k, v)
            h.end_headers = lambda: None
            h.do_GET()
            raw = h.wfile.getvalue()
            self.assertEqual(captured.get("status"), 200, raw[:200])
            return raw if path.startswith("/api/batch/page_img") else batch_exam.json.loads(raw)

        with answers.work_cond:
            saved_deque = list(answers.work_deque)
            answers.work_deque.clear()

        bid = ""
        try:
            init_res = invoke_handler("POST", "/api/batch/init", {})
            bid = init_res["batch_id"]
            parse_res = invoke_handler("POST", "/api/batch/parse", {
                "raw_text": (
                    "1. If we want to allocate an array of v integer elements in CUDA device global memory, "
                    "what would be an appropriate expression for the second argument of the cudaMalloc() call?\n"
                    "A. n\nB. v\nC. n * sizeof(int)\nD. v * sizeof(int)\n\n"
                    "2. 以下具有图形渲染（Rendering）能力的 GPU 是？（多选）\n"
                    "A. NVIDIA GeForce RTX 4090\nB. 摩尔线程 MTT S80\nC. 摩尔线程 MTT S70\nD. AMD Radeon RX 7000"
                )
            })
            self.assertEqual(parse_res["question_count"], 2)

            sub_res = invoke_handler("POST", "/api/batch/submit", {
                "batch_id": bid,
                "profile": "INKLING_OFF",
                "force_llm": False,
                "groups": parse_res["groups"],
                "questions": parse_res["questions"],
            })
            run_bid = sub_res["batch_id"]
            self.assertEqual(sub_res["total"], 2)
            # Q1 hits deterministic cuda_arguments rule -> instant 'done' with pick 'D'!
            self.assertEqual(sub_res["items"][0]["state"], "done")
            self.assertEqual(sub_res["items"][0]["route"], "direct_rule")
            self.assertEqual(sub_res["items"][0]["pick"], "D")

            st_res = invoke_handler("GET", f"/api/batch/status?batch_id={run_bid}")
            self.assertEqual(st_res["total"], 2)
            self.assertIn("token_limited", st_res)

            # Simulate Q2 finishing with token_limited=1 ("最终答案 待核对") and test Pass-2 unlocked batch rerun
            q2_id = sub_res["items"][1]["id"]
            with answers.guard:
                answers.db.execute(
                    "UPDATE replies SET state='done', body='推导截断\n最终答案 待核对', route='inkling_off', token_limited=1 WHERE task=?",
                    (q2_id,),
                )
            lim_snap = invoke_handler("GET", f"/api/batch/status?batch_id={run_bid}")
            self.assertEqual(lim_snap["token_limited"], 1)
            self.assertTrue(lim_snap["items"][1]["tokenLimited"])

            rerun_snap = invoke_handler("POST", "/api/batch/rerun_limited", {
                "batch_id": run_bid,
                "profile": "INKLING_MED",
                "unlimit_tokens": True,
            })
            self.assertEqual(rerun_snap["token_limited"], 0)
            self.assertEqual(rerun_snap["waiting"], 1)
            self.assertTrue(answers.task_contexts[q2_id].get("unlimit_tokens"))
            self.assertEqual(answers.task_contexts[q2_id].get("profile"), "INKLING_MED")

            # Also verify single-question /api/rerun endpoint
            with answers.guard:
                answers.db.execute(
                    "UPDATE replies SET state='done', body='已完成\n最终答案 ABD', route='inkling_off', token_limited=0 WHERE task=?",
                    (q2_id,),
                )
            with answers.work_cond:
                answers.work_deque.clear()
            single_rerun = invoke_handler("POST", "/api/rerun", {
                "id": q2_id,
                "profile": "INKLING_OFF",
                "unlimit_tokens": True,
            })
            self.assertEqual(single_rerun["batch_id"], run_bid)
            self.assertEqual(answers.task_contexts[q2_id].get("profile"), "INKLING_OFF")
            self.assertTrue(answers.task_contexts[q2_id].get("unlimit_tokens"))

            invoke_handler("POST", "/api/batch/cancel", {"batch_id": run_bid})
        finally:
            with answers.work_cond:
                answers.work_deque.clear()
                answers.work_deque.extend(saved_deque)
            if bid:
                shutil.rmtree(batch_exam.SESSION_ROOT / bid, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
