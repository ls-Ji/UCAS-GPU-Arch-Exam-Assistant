"""Run SlideTrace Q&A on loopback using locally installed Ollama models."""

import argparse
import json
import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import monotonic

import arithmetic
import cuda_arguments
import grid_size
from build_search import collect_pages
from reader import MODELS, Ollama, parse_choices
from retriever import Retriever
from view import render, serve_pdf

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def context_for(hits):
    context = []
    for i, p in enumerate(hits[:3]):
        title = f"[{i + 1}] {p['source']} · PDF 第 {p['page']} 页{p['half']}"
        context.append(title + "\n" + p["text"][: 1200 if i == 0 else 760])
    return "\n\n".join(context)


class App:
    def __init__(self, directory, pdf_dir=None, hybrid=False):
        self.reader = Ollama()
        pages = collect_pages(directory, None)
        self.files = sorted({p["source"] for p in pages})
        file_ids = {name: i for i, name in enumerate(self.files)}
        self.pdfs = {}
        if pdf_dir:
            for i, name in enumerate(self.files):
                path = pdf_dir / name
                if (
                    Path(name).name == name
                    and path.suffix.lower() == ".pdf"
                    and path.is_file()
                    and not path.is_symlink()
                ):
                    self.pdfs[i] = path
        for p in pages:
            idx = file_ids[p["source"]]
            if idx in self.pdfs:
                p["pdf"] = idx
        self.valid_pages = {(p["pdf"], p["page"]) for p in pages if "pdf" in p}
        self.index = Retriever(
            pages, self.reader if hybrid else None, directory / ".slidetrace-index.npz"
        )
        self.lock = Lock()

    def handle(self, data):
        start = monotonic()
        q = data.get("q", "").strip()
        source = data.get("source", "")
        page = int(data.get("page") or 0)
        half = data.get("half", "")
        model = data.get("model", "8b")
        if (
            not 0 < len(q) <= 2400
            or model not in MODELS
            or data.get("action") not in ("ask", "search")
        ):
            raise ValueError("请检查模型，问题长度应在 1 到 2400 字之间。")
        if (
            (source and source not in self.files)
            or page < 0
            or (page and not source)
            or (half and not page)
            or half not in ("", "上半页", "下半页")
        ):
            raise ValueError("按页查找时请指定文件和 PDF 页码。")
        choice = parse_choices(q)
        stem = choice["stem"] if choice else q
        options = [o["text"] for o in choice["options"]] if choice else []
        hits, method = self.index.search(stem, options, source, page, half)
        result = {
            "hits": hits,
            "method": method,
            "warning": self.index.warning,
            "used": 0,
        }
        if not hits:
            result["answer"] = "未找到相关的课件文字，请检查范围或缩短关键词。"
        elif data["action"] == "ask":
            selected = hits[:3]
            check = None
            if choice and data.get("tools", True):
                check = (
                    arithmetic.evaluate(choice)
                    or grid_size.check(choice)
                    or cuda_arguments.check(choice, selected)
                )
            if check:
                result.update(check)
                if check["mode"].startswith("cudaMalloc"):
                    result["used"] = len(selected)
            else:
                try:
                    result.update(
                        self.reader.solve(model, q, choice, context_for(selected))
                    )
                    result.update(mode=MODELS[model], used=len(selected))
                except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                    result["answer"] = (
                        str(exc)
                        if isinstance(exc, RuntimeError)
                        else "模型返回异常，请核对原页。"
                    )
                    result["mode"] = "仅检索"
        result["seconds"] = round(monotonic() - start, 2)
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        address = f"{HOST}:{self.server.server_port}"
        return self.headers.get("Host") == address and self.headers.get("Origin") in (
            None,
            "http://" + address,
        )

    def send_bytes(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, value, status=200):
        self.send_bytes(
            json.dumps(value, ensure_ascii=False).encode(),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        app = self.server.app
        if self.path == "/favicon.ico":
            return self.send_bytes(b"", "image/x-icon", 204)
        if self.path == "/":
            return self.send_bytes(
                (ROOT / "ask.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path == "/ask.js":
            return self.send_bytes(
                (ROOT / "ask.js").read_bytes(), "text/javascript; charset=utf-8"
            )
        if self.path == "/config":
            return self.send_json(
                {
                    "files": app.files,
                    "models": MODELS,
                    "count": len(app.index.pages),
                    "hybrid": app.index.matrix is not None,
                    "warning": app.index.warning,
                }
            )
        pdf = re.fullmatch(r"/pdf/(\d{1,6})", self.path)
        preview = re.fullmatch(r"/preview/(\d{1,6})/(\d{1,7})", self.path)
        try:
            if pdf and int(pdf[1]) in app.pdfs:
                return serve_pdf(self, app.pdfs[int(pdf[1])])
            if preview and (int(preview[1]), int(preview[2])) in app.valid_pages:
                image = render(app.pdfs[int(preview[1])], int(preview[2]))
                return self.send_bytes(image, "image/png")
        except (OSError, ValueError, subprocess.SubprocessError):
            return self.send_error(503)
        self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path != "/query":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                return self.send_error(413)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict) or not isinstance(data.get("q"), str):
                raise TypeError
            app = self.server.app
            with app.lock:
                result = app.handle(data)
        except (ValueError, TypeError, OverflowError):
            return self.send_json(
                {"error": "请检查问题、模型和课件范围。指定页码时须先选文件。"}, 400
            )
        self.send_json(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text_dir", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument(
        "--hybrid", action="store_true", help="Add local embedding retrieval"
    )
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    if not args.text_dir.is_dir() or (args.pdf_dir and not args.pdf_dir.is_dir()):
        parser.error("请检查本地文本和 PDF 目录。")
    if not 1 <= args.port <= 65535:
        parser.error("无效的端口。")
    try:
        with ThreadingHTTPServer((HOST, args.port), Handler) as server:
            server.app = App(
                args.text_dir,
                args.pdf_dir.resolve() if args.pdf_dir else None,
                args.hybrid,
            )
            if server.app.index.warning:
                print(server.app.index.warning)
            print(
                f"SlideTrace · http://{HOST}:{args.port} · 按 Ctrl+C 停止", flush=True
            )
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError) as exc:
        parser.exit(1, f"SlideTrace: {exc}\n")


if __name__ == "__main__":
    main()
