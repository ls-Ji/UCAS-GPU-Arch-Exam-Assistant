"""Synthetic data only. No models, network, or course documents required."""

import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import arithmetic
from ask import App, Handler
from build_search import collect_pages
from compare import cases, evaluate
from prepare_slides import handout_pages, prepare
from reader import grade, parse_choices
from view import serve_pdf


class PageTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "demo.pdf"
        with mock.patch(
            "prepare_slides.handout_pages",
            return_value=["红色 标签 red", "蓝色 标签 blue", "", "绿色 green"],
        ):
            prepare(self.source, self.root, None, two_up=True)

    def test_coordinates(self):
        data = b"""<html xmlns="http://www.w3.org/1999/xhtml"><page height="100">
          <line yMin="60" yMax="70"><word>below</word></line>
          <line yMin="15" yMax="20"><word>above</word></line>
        </page><page height="120"/></html>"""
        with mock.patch("prepare_slides.subprocess.check_output", return_value=data):
            self.assertEqual(handout_pages(self.source), ["above", "below", "", ""])

    def test_ordinary_pages(self):
        with mock.patch(
            "prepare_slides.pdf_pages", return_value=["sample\n" * 300, "next"]
        ):
            prepare(self.source, self.root, None)
        pages = collect_pages(self.root, None)
        self.assertEqual([(p["page"], p["half"]) for p in pages], [(1, ""), (2, "")])
        self.assertEqual(pages[0]["text"].count("sample"), 300)

    def test_blank_halves(self):
        self.assertEqual(len(collect_pages(self.root, None)), 4)
        app = App(self.root)
        self.assertEqual(len(app.index.pages), 3)
        hit = app.handle({"q": "绿色", "action": "search"})["hits"][0]
        self.assertEqual((hit["page"], hit["half"]), (2, "下半页"))
        self.assertFalse(app.handle({"q": "unknown", "action": "search"})["hits"])

    def test_source_and_page_scope(self):
        app = App(self.root)
        query = {"q": "蓝色", "action": "search", "page": 1, "half": "上半页"}
        with self.assertRaises(ValueError):
            app.handle(query)
        query.update(source="demo.pdf")
        self.assertEqual(
            [h["text"] for h in app.handle(query)["hits"]], ["红色 标签 red"]
        )
        with self.assertRaises(ValueError):
            app.handle(dict(query, source="../demo.pdf"))

    def test_answer_failure_keeps_evidence(self):
        app = App(self.root)
        with mock.patch.object(
            app.reader, "solve", side_effect=RuntimeError("offline")
        ):
            result = app.handle({"action": "ask", "q": "blue"})
        self.assertEqual(result["mode"], "仅检索")
        self.assertEqual(result["hits"][0]["half"], "下半页")

    def test_no_unrelated_pdf(self):
        (self.root / "other.pdf").touch()
        self.assertEqual(App(self.root, self.root).pdfs, {})

    def test_pdf_range(self):
        self.source.write_bytes(b"abcdef")
        handler = mock.Mock(
            command="GET", headers={"Range": "bytes=2-4"}, wfile=io.BytesIO()
        )
        serve_pdf(handler, self.source)
        handler.send_response.assert_called_with(206)
        self.assertEqual(handler.wfile.getvalue(), b"cde")
        handler.headers = {"Range": "bytes=42-"}
        serve_pdf(handler, self.source)
        handler.send_response.assert_called_with(416)

    def test_host_and_origin(self):
        handler = mock.Mock(headers={"Host": "127.0.0.1:8780"})
        handler.server.server_port = 8780
        self.assertTrue(Handler.allowed(handler))
        handler.headers["Origin"] = "https://example.org"
        self.assertFalse(Handler.allowed(handler))
        handler.headers = {"Host": "example.org"}
        self.assertFalse(Handler.allowed(handler))

    def test_evaluation_separation(self):
        app = App(self.root)
        path = self.root / "items.jsonl"
        path.write_text(
            '{"q":"红色标签？ A. red B. blue","answer":"A"}\n', encoding="utf-8"
        )
        rows = cases(path, app, False)
        self.assertIn("红色", rows[0][2])
        self.assertEqual(cases(path, app, True)[0][2], "")
        reader = mock.Mock()
        reader.solve.return_value = {"pick": "A", "pending": "B"}
        self.assertEqual(evaluate(reader, "8b", rows)[:2], (0, 1))
        reader.solve.assert_called_once_with("8b", *rows[0][:3])
        reader.solve.return_value = {"pick": "A", "pending": ""}
        self.assertEqual(evaluate(reader, "8b", rows)[:2], (1, 0))

    def test_vector_cache(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy")
        from retriever import load_vectors

        path = self.root / "index.npz"
        encoder = mock.Mock()
        encoder.embed.return_value = np.array([[1.0, 0.0]])
        load_vectors([{"text": "red", "pdf": 0}], path, encoder)
        load_vectors([{"text": "red"}], path, encoder)
        self.assertEqual(encoder.embed.call_count, 1)
        load_vectors([{"text": "blue"}], path, encoder)
        self.assertEqual(encoder.embed.call_count, 2)


class ChoiceTests(TestCase):
    def test_reverse(self):
        for text in (
            "哪些说法不正确？ （A）甲 （B）乙 （C）丙",
            "Which labels are false?\nA. red\nB. green\nC. blue",
        ):
            c = parse_choices(text)
            self.assertTrue(c["selectFalse"])
            self.assertNotEqual(c["stem"], c["judgmentStem"])
            result = grade('{"A":"T","B":"F","C":"U"}', c)
            self.assertEqual((result["pick"], result["pending"]), ("B", "C"))

    def test_forward_and_unknown(self):
        c = parse_choices("Select colors. A. cyan B. blue C. stone")
        self.assertFalse(c["selectFalse"])
        self.assertEqual(grade('{"A":"T","B":"T","C":"F"}', c)["pick"], "AB")
        for raw in ("", "[]", '{"A":"T","B":"F"}', '{"A":1,"B":"T","C":"U"}'):
            self.assertEqual(grade(raw, c)["pending"], "ABC")

    def test_malformed(self):
        for text in ("A. red", "Labels? (A)red (C)blue", "Labels? A. red B."):
            self.assertIsNone(parse_choices(text))

    def test_integer_check(self):
        c = parse_choices(
            "一维 blockIdx.x=3，blockDim.x=17，threadIdx.x=6。哪些说法正确？\nA. 全局下标为57\nB. 块内最大下标为16\nC. 本块起始下标为19"
        )
        self.assertEqual(arithmetic.evaluate(c)["pick"], "AB")
        c["options"][0]["text"] = "全局下标约为57"
        self.assertIsNone(arithmetic.evaluate(c))
