"""Local PDF preview and byte-range support."""

import functools
import re
import subprocess
import threading

_gate = threading.BoundedSemaphore(2)


@functools.lru_cache(maxsize=12)
def render(pdf, n):
    with _gate:
        cmd = [
            "pdftoppm",
            "-f",
            str(n),
            "-l",
            str(n),
            "-singlefile",
            "-scale-to",
            "1920",
            "-png",
            "-cropbox",
            str(pdf),
        ]
        data = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=18)
        if not data.startswith(b"\x89PNG"):
            raise ValueError("无法预览该页")
        return data


def serve_pdf(handler, path):
    size = path.stat().st_size
    lo, hi = 0, size - 1
    spec = handler.headers.get("Range")
    if spec:
        m = re.fullmatch(r"bytes=(\d{0,12})-(\d{0,12})", spec.strip())
        if not m or not (m[1] or m[2]):
            handler.send_error(416)
            return
        if m[1]:
            lo = int(m[1])
            if m[2]:
                hi = min(hi, int(m[2]))
        else:
            lo = max(0, size - int(m[2]))
        if lo > hi:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.end_headers()
            return
    handler.send_response(206 if spec else 200)
    if spec:
        handler.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
    handler.send_header("Content-Type", "application/pdf")
    handler.send_header(
        "Content-Disposition", 'inline; filename="SlideTrace-handout.pdf"'
    )
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(hi - lo + 1))
    handler.send_header("Cache-Control", "private, no-store")
    handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    if handler.command == "HEAD":
        return
    with path.open("rb") as f:
        f.seek(lo)
        left = hi - lo + 1
        try:
            while left:
                chunk = f.read(min(left, 256 * 1024))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                left -= len(chunk)
        except (ConnectionResetError, BrokenPipeError):
            pass
