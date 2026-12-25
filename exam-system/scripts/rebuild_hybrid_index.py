#!/usr/bin/env python3
"""Incremental, textbook-preserving Hybrid RAG index builder (Apple Silicon Metal -ngl 99).

Preserves all 5,078 precomputed textbook vectors in rag_books.json + all 2,476 original DB vectors,
and embeds only newly added / modified SQLite items (26-Fall 1422 slides + 263 past exams + 255 homework)
using Qwen3-Embedding-0.6B-Q8_0.gguf on Metal GPU.
"""
import hashlib
import http.client
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXAM_SYS = Path(__file__).resolve().parents[1]
DATA_DIR = EXAM_SYS / "data"
DB_PATH = DATA_DIR / "knowledge.sqlite3"
ORIG_INDEX_NPZ = DATA_DIR / "rag_index.orig.npz"
ORIG_INDEX_META = DATA_DIR / "rag_index.orig.meta.json"
INDEX_NPZ = DATA_DIR / "rag_index.npz"
INDEX_META = DATA_DIR / "rag_index.meta.json"
BOOKS_JSON = DATA_DIR / "rag_books.json"
EMB_MODEL = EXAM_SYS / "models" / "embeddings" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
HOST = "127.0.0.1"


def find_llama_server() -> Path:
    for cand in (
        EXAM_SYS / "models" / "runtime" / "llama-server",
        Path("/opt/homebrew/bin/llama-server"),
        Path("/usr/local/bin/llama-server"),
    ):
        if cand.is_file():
            return cand
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    raise FileNotFoundError("llama-server not found")


def db_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_doc_text(item_id, kind, chapter_name, title, body, info: dict) -> str:
    parts = []
    if chapter_name:
        parts.append(chapter_name)
    if title:
        parts.append(title)
    if info.get("study_note"):
        parts.append("笔记：" + info["study_note"])
    if info.get("q"):
        parts.append("题干：" + info["q"])
    if info.get("opts") and kind in ("考点", "真题"):
        ans = info.get("answer", "")
        neg = bool(info.get("negative"))
        facts = [t for l, t in zip("ABCDEFGH", info["opts"]) if (l in ans) != neg]
        if facts and not neg:
            parts.append("要点：" + "；".join(facts))
    if info.get("pre"):
        parts.append("公共代码：" + " ".join(info["pre"].split())[:360])
    if body:
        parts.append(" ".join(body.split()))
    if info.get("extra"):
        parts.append("图中文字：" + " ".join(info["extra"].split()))
    text = "\n".join(p for p in parts if p).strip()
    return text[:1100]


def load_db_documents():
    conn = sqlite3.connect(DB_PATH)
    meta = json.loads(conn.execute("SELECT data FROM meta").fetchone()[0])
    chapters = meta.get("chapters", [])
    rows = conn.execute("SELECT id, kind, chapter, title, body, source, details FROM items").fetchall()
    conn.close()
    ids, texts = [], []
    for item_id, kind, c, title, body, source, extra_json in rows:
        info = json.loads(extra_json) if extra_json else {}
        chap = chapters[c] if isinstance(c, int) and 0 <= c < len(chapters) else ""
        ids.append(item_id)
        texts.append(build_doc_text(item_id, kind, chap, title, body, info))
    return ids, texts


class MetalEmbeddingServer:
    def __init__(self):
        self.token = secrets.token_hex(16)
        self.port = 0
        self.proc = None

    def start(self):
        if not EMB_MODEL.is_file():
            raise FileNotFoundError(f"Embedding model missing: {EMB_MODEL}")
        exe = find_llama_server()
        with socket.socket() as s:
            s.bind((HOST, 0))
            self.port = s.getsockname()[1]
        cmd = [
            str(exe),
            "--host", HOST,
            "--port", str(self.port),
            "--api-key", self.token,
            "--no-webui",
            "-m", str(EMB_MODEL.resolve()),
            "--embedding",
            "--pooling", "last",
            "-ngl", "99",
            "-c", "4096",
            "-b", "4096",
            "-ub", "4096",
            "-np", "1",
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("Metal embedding llama-server exited unexpectedly")
            try:
                self._req("GET", "/health", timeout=1)
                return
            except Exception:
                time.sleep(0.15)
        raise RuntimeError("Embedding server startup timed out")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def _req(self, method, path, data=None, timeout=120):
        h = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.token}
            body = json.dumps(data, ensure_ascii=False).encode("utf8") if data is not None else None
            h.request(method, path, body, headers)
            r = h.getresponse()
            raw = r.read(16 * 1024 * 1024)
            if r.status != 200:
                raise RuntimeError(f"Embedding HTTP {r.status}: {raw[:240]}")
            return json.loads(raw)
        finally:
            h.close()

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        res = self._req("POST", "/v1/embeddings", {"input": texts}, timeout=120)
        data = sorted(res["data"], key=lambda x: x["index"])
        arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


def main():
    t0 = time.monotonic()
    if not ORIG_INDEX_NPZ.is_file():
        shutil.copy2(INDEX_NPZ, ORIG_INDEX_NPZ)
        shutil.copy2(INDEX_META, ORIG_INDEX_META)
        print("Backed up original rag_index.npz & rag_index.meta.json")

    orig_meta = json.loads(ORIG_INDEX_META.read_text(encoding="utf8"))
    orig_vecs = np.load(ORIG_INDEX_NPZ)["vectors"]
    orig_ids = orig_meta["ids"]
    orig_map = {k: orig_vecs[i] for i, k in enumerate(orig_ids)}
    books_dict = json.loads(BOOKS_JSON.read_text(encoding="utf8"))
    book_ids = [k for k in orig_ids if k in books_dict]
    print(f"Loaded {len(orig_map)} precomputed vectors ({len(book_ids)} reference book chunks preserved).")

    db_ids, db_texts = load_db_documents()
    to_embed_indices = [i for i, k in enumerate(db_ids) if k not in orig_map]
    reused_db = len(db_ids) - len(to_embed_indices)
    print(f"DB items: {len(db_ids)} ({reused_db} reused, {len(to_embed_indices)} new items to embed on Metal GPU)")

    new_vec_map = {}
    if to_embed_indices:
        srv = MetalEmbeddingServer()
        srv.start()
        print(f"Metal Embedding llama-server ready on port {srv.port}")
        batch_size = 16
        try:
            for pos in range(0, len(to_embed_indices), batch_size):
                batch_idx = to_embed_indices[pos : pos + batch_size]
                chunk_texts = [db_texts[i] for i in batch_idx]
                try:
                    emb = srv.embed_batch(chunk_texts)
                except Exception:
                    emb = np.vstack([srv.embed_batch([t[:650]]) for t in chunk_texts])
                for idx_in_db, vec in zip(batch_idx, emb):
                    new_vec_map[db_ids[idx_in_db]] = vec.astype(np.float16)
                done = min(len(to_embed_indices), pos + batch_size)
                if done % 320 < batch_size or done == len(to_embed_indices):
                    el = time.monotonic() - t0
                    print(f"  Embedded {done}/{len(to_embed_indices)} ({done*100/len(to_embed_indices):.1f}%) | {el:.1f}s")
        finally:
            srv.close()

    final_ids = db_ids + book_ids
    final_vecs = np.vstack([
        (orig_map[k] if k in orig_map else new_vec_map[k])
        for k in final_ids
    ]).astype(np.float16)

    np.savez_compressed(INDEX_NPZ, vectors=final_vecs)
    new_meta = {
        "model": orig_meta.get("model", EMB_MODEL.name),
        "count": len(final_ids),
        "db_count": len(db_ids),
        "book_count": len(book_ids),
        "dim": int(final_vecs.shape[1]),
        "db_sha256": db_sha256(DB_PATH),
        "db_size": DB_PATH.stat().st_size,
        "books": orig_meta.get("books", []),
        "book_chunks": len(book_ids),
        "ids": final_ids,
    }
    INDEX_META.write_text(json.dumps(new_meta, ensure_ascii=False), encoding="utf8")
    print(f"Success! Saved {INDEX_NPZ.name} shape={final_vecs.shape} ({INDEX_NPZ.stat().st_size/1e6:.2f} MB) in {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
