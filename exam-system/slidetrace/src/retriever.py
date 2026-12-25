"""Page retrieval using bilingual lexical scores and optional local embeddings."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from reader import EMBED


def terms(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", normalized)
    tokens = re.findall(
        r"[a-z_][\w.+-]*|[0-9]+(?:\.[0-9]+)?|[\u3400-\u9fff]+",
        normalized,
        flags=re.ASCII,
    )
    for word in tokens:
        if "\u3400" <= word[0] <= "\u9fff":
            if len(word) == 1:
                yield word
            for i in range(len(word) - 1):
                yield word[i : i + 2]
        else:
            word = word.strip(".-")
            if len(word) > 1:
                yield word
                yield from (
                    t for t in re.split(r"[._-]", word) if len(t) > 1 and t != word
                )


def load_vectors(pages, cache, encoder):
    import numpy as np

    # Only the ordered model inputs affect the cached matrix.
    raw = json.dumps([EMBED, [p["text"] for p in pages]], ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["digest"]) == digest:
                matrix = z["vecs"]
                if (
                    matrix.ndim == 2
                    and len(matrix) == len(pages)
                    and np.isfinite(matrix).all()
                ):
                    return matrix
    batches = []
    for start in range(0, len(pages), 16):
        print(f"正在建立索引 {start + 1}/{len(pages)}", flush=True)
        batches.append(encoder.embed([p["text"] for p in pages[start : start + 16]]))
    matrix = np.vstack(batches)
    with NamedTemporaryFile(
        dir=cache.parent, prefix=".slidetrace-", suffix=".npz", delete=False
    ) as temp:
        np.savez(temp, digest=digest, vecs=matrix)

    Path(temp.name).replace(cache)
    return matrix


class Retriever:
    def __init__(self, pages, encoder=None, cache=None):
        self.pages = [
            p
            for p in pages
            if p["text"].strip()
            and p["text"] != "此页未提取到文字，请查看原始 PDF 页面。"
        ]
        if not self.pages:
            raise ValueError("没有可检索的文字，请检查导入目录或启用 OCR。")
        self.encoder = encoder
        self.matrix = None
        self.warning = ""
        if encoder is not None:
            try:
                self.matrix = load_vectors(self.pages, cache, encoder)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                self.warning = "暂用关键词检索。请检查 NumPy、向量模型和索引文件。"
                print(f"向量索引不可用。{exc}")
        self.vocab = [Counter(terms(page["text"])) for page in self.pages]
        df = Counter(t for counts in self.vocab for t in counts)
        self.idf = {
            t: math.log(1 + (len(self.pages) - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }
        self.length = [sum(v.values()) for v in self.vocab]
        self.avg = sum(self.length) / len(self.pages) or 1

    def search(self, query, options=(), source="", page=0, half="", limit=8):
        candidates = [
            i
            for i, p in enumerate(self.pages)
            if (not source or p["source"] == source)
            and (not page or p["page"] == page)
            and (not half or p["half"] == half)
        ]
        if page or not candidates:
            return [self.pages[i] for i in candidates[:limit]], "指定页"
        weights = {t: 0.45 for t in terms(" ".join(options))}
        weights.update({t: 1.0 for t in terms(query)})
        lex = {}
        for i in candidates:
            counts = self.vocab[i]
            norm = 0.4 + 0.6 * self.length[i] / self.avg
            lex[i] = sum(
                w * self.idf[t] * 2.2 * counts[t] / (counts[t] + 1.2 * norm)
                for t, w in weights.items()
                if t in counts
            )
        peak = max(12, max(lex.values()))
        if self.matrix is not None:
            try:
                queries = [query]
                if options:
                    queries.append(query + "\n" + "\n".join(options))
                dense = self.matrix @ self.encoder.embed(queries, query=True).T
                self.warning = ""
                sem = (
                    dense[:, 0]
                    if not options
                    else dense[:, 0] * 0.46 + dense[:, 1] * 0.54
                )
                ranking = sorted(
                    candidates,
                    key=lambda i: float(sem[i]) + 0.135 * lex[i] / peak,
                    reverse=True,
                )
                return [self.pages[i] for i in ranking[:limit]], "语义 + 关键词"
            except (RuntimeError, OSError, KeyError, ValueError):
                self.warning = "向量查询失败，暂用关键词检索。"
        ranking = sorted(
            (i for i in candidates if lex[i] > 0), key=lex.get, reverse=True
        )
        return [self.pages[i] for i in ranking[:limit]], "关键词"
