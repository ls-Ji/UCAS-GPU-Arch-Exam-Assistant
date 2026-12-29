"""Dual-Engine (oMLX Inkling-2-Mini Off/Medium + llama.cpp Qwen3-4B Hot-Standby)
and Paper-Exam Pro Extensions (0.05s Code Mother-Template Fuzzy Search, Apple Vision Offline OCR,
Multimodal VLM Image Direct Reading, and Instant Past-Exam Rubric Alert).
"""
import base64
import difflib
import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
CHOICE_FILE = ROOT / "配置" / "本机模型.txt"
TEMPLATES_FILE = ROOT / "data" / "code_templates.json"
VISION_OCR_BIN = ROOT / "models" / "runtime" / "vision-ocr"
OMLX_CLI = ROOT / "models" / "runtime" / "oMLX.app" / "Contents" / "MacOS" / "omlx-cli"
INKLING_DIR = ROOT / "models" / "mlx" / "Inkling-2-Mini-oQ4e-mtp"
QWEN4B_FILE = ROOT / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

PROFILES = {
    "INKLING_OFF": {
        "id": "INKLING_OFF",
        "label": "⚡ Inkling 2 Mini · 极速档 (思考 Off)",
        "short": "Inkling 2 Mini · 极速",
        "backend": "omlx",
        "effort": "none",
        "thinking": False,
        "route": "inkling_off",
    },
    "INKLING_MED": {
        "id": "INKLING_MED",
        "label": "🧠 Inkling 2 Mini · 攻坚档 (思考 Medium)",
        "short": "Inkling 2 Mini · 深度思考",
        "backend": "omlx",
        "effort": "medium",
        "thinking": True,
        "route": "inkling_med",
    },
    "QWEN_4B": {
        "id": "QWEN_4B",
        "label": "🛡️ Qwen3-4B · 独立备胎 (llama.cpp)",
        "short": "Qwen3-4B · 独立备胎",
        "backend": "llamacpp",
        "effort": "off",
        "thinking": False,
        "route": "qwen4b",
    },
}


def has_inkling() -> bool:
    return (
        OMLX_CLI.is_file()
        and INKLING_DIR.is_dir()
        and (INKLING_DIR / "config.json").is_file()
        and any(INKLING_DIR.glob("*.safetensors"))
    )


def has_qwen4b() -> bool:
    return QWEN4B_FILE.is_file() and QWEN4B_FILE.stat().st_size > 1_000_000_000


def get_selected_profile() -> str:
    try:
        val = CHOICE_FILE.read_text(encoding="utf8").strip()
        if val in PROFILES:
            if PROFILES[val]["backend"] == "omlx" and not has_inkling() and has_qwen4b():
                return "QWEN_4B"
            return val
    except OSError:
        pass
    return "INKLING_OFF" if has_inkling() else "QWEN_4B"


def set_selected_profile(profile_id: str) -> dict:
    if profile_id not in PROFILES:
        raise ValueError(f"未知模型档位: {profile_id}")
    spec = PROFILES[profile_id]
    if spec["backend"] == "omlx" and not has_inkling():
        raise ValueError("Inkling-2-Mini-oQ4e-mtp 模型尚未就绪，请稍候或先使用 Qwen3-4B 备胎。")
    if spec["backend"] == "llamacpp" and not has_qwen4b():
        raise ValueError("Qwen3-4B GGUF 备胎模型文件缺失。")
    CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE_FILE.write_text(profile_id, encoding="utf8")
    # Trigger background warmup for selected backend
    threading.Thread(target=_bg_warmup, args=(profile_id,), daemon=True).start()
    return status_payload()


class OMLXServerManager:
    """Manages isolated headless oMLX server for Inkling-2-Mini-oQ4e-mtp with Hot+Cold KV cache."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.port = 0
        self.token = secrets.token_hex(20)
        self.model_id = "Inkling-2-Mini-oQ4e-mtp"
        self.state = "idle"  # idle | starting | warming | ready | error
        self.last_error = ""
        self._log_file = None

    def is_alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)

    def ensure_started(self, preload_weights: bool = False) -> str:
        with self.lock:
            if not has_inkling():
                self.state = "error"
                self.last_error = "Inkling-2-Mini-oQ4e-mtp 权重尚未就绪"
                raise RuntimeError(self.last_error)

            if not self.is_alive():
                self.state = "starting"
                with socket.socket() as s:
                    s.bind((HOST, 0))
                    self.port = s.getsockname()[1]

                state_dir = ROOT / "data" / "omlx_state"
                cache_dir = ROOT / "data" / "omlx_cache"
                state_dir.mkdir(parents=True, exist_ok=True)
                cache_dir.mkdir(parents=True, exist_ok=True)
                log_path = state_dir / "omlx_server.log"
                self._log_file = open(log_path, "a", encoding="utf8")

                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                env["NO_PROXY"] = "127.0.0.1,localhost"
                env["no_proxy"] = "127.0.0.1,localhost"

                cmd = [
                    str(OMLX_CLI),
                    "serve",
                    "--model-dir", str((ROOT / "models" / "mlx").resolve()),
                    "--base-path", str(state_dir.resolve()),
                    "--paged-ssd-cache-dir", str(cache_dir.resolve()),
                    "--hot-cache-max-size", "2GB",
                    "--no-hf-cache",
                    "--host", HOST,
                    "--port", str(self.port),
                    "--api-key", self.token,
                    "--headless",
                    "--sse-keepalive-mode", "comment",
                    "--memory-guard", "off",
                    "--log-level", "warning",
                ]
                self.proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_file,
                    stderr=self._log_file,
                    env=env,
                )

                # Wait for HTTP /v1/models readiness
                ready_ok = False
                for _ in range(300):
                    if self.proc.poll() is not None:
                        self.state = "error"
                        self.last_error = f"oMLX 进程退出 (code={self.proc.returncode})"
                        raise RuntimeError(self.last_error)
                    try:
                        res = self._request("GET", "/v1/models", timeout=1.5)
                        models_list = [m.get("id", "") for m in res.get("data", []) if m.get("id")]
                        for mid in models_list:
                            if "inkling" in mid.lower():
                                self.model_id = mid
                                break
                        else:
                            if models_list:
                                self.model_id = models_list[0]
                        ready_ok = True
                        break
                    except Exception:
                        time.sleep(0.25)

                if not ready_ok:
                    self.state = "error"
                    self.last_error = "oMLX 服务启动超时"
                    raise RuntimeError(self.last_error)

                self.state = "ready"

        if preload_weights:
            self.warmup_weights()
        return self.model_id

    def warmup_weights(self):
        """Send a 1-token request so Inkling-2-Mini weights + DSpark drafter are pinned in Metal RAM."""
        if self.state == "warming":
            return
        prev = self.state
        self.state = "warming"
        try:
            payload = {
                "model": self.model_id,
                "messages": [{"role": "user", "content": "OK"}],
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 2,
                "temperature": 0,
                "stream": False,
            }
            self._request("POST", "/v1/chat/completions", payload, timeout=180)
            self.state = "ready"
        except Exception as exc:
            self.last_error = str(exc)[:160]
            self.state = prev if prev == "ready" else "error"

    def close(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
            self.state = "idle"
            if self._log_file:
                try:
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None

    def _request(self, method: str, path: str, data=None, timeout: float = 240):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            }
            body = json.dumps(data, ensure_ascii=False).encode("utf8") if data is not None else None
            conn.request(method, path, body, headers)
            resp = conn.getresponse()
            raw = resp.read(32 * 1024 * 1024)
            if resp.status != 200:
                raise RuntimeError(f"oMLX HTTP {resp.status}: {raw.decode('utf8', 'ignore')[:220]}")
            return json.loads(raw)
        finally:
            conn.close()

    def chat_json_schema(self, system_msg: str, user_msg: str, json_schema: dict, max_tokens: int = 260):
        """Fast logit-constrained JSON decoding with thinking disabled."""
        mid = self.ensure_started()
        payload = {
            "model": mid,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "exam_constrained_output",
                    "schema": json_schema,
                },
            },
        }
        t0 = time.perf_counter()
        res = self._request("POST", "/v1/chat/completions", payload, timeout=120)
        msg = res["choices"][0]["message"]
        txt = (msg.get("content") or "").strip()
        if "</think>" in txt:
            txt = txt.split("</think>")[-1].strip()
        return txt, round(time.perf_counter() - t0, 3)

    def chat_stream(
        self,
        system_msg: str,
        user_msg: str,
        profile_id: str = "INKLING_OFF",
        max_tokens: int = 1200,
        image_data_url: str = "",
        notify=None,
        unlimit_tokens: bool = False,
    ) -> dict:
        """Stream chat completion from Inkling-2-Mini (supports Off/Medium thinking + BF16 Vision)."""
        mid = self.ensure_started()
        spec = PROFILES.get(profile_id, PROFILES["INKLING_OFF"])
        thinking_on = bool(spec["thinking"])
        if unlimit_tokens:
            eff_max = 8192
        elif thinking_on:
            eff_max = max(max_tokens + 3000, 4200)
        else:
            # Scheme 1: give INKLING_OFF enough headroom (2200 single / 2600 multi) for spontaneous scratchpad thinking
            if max_tokens <= 950:
                eff_max = 2200
            elif max_tokens <= 1100:
                eff_max = 2600
            else:
                eff_max = max(max_tokens + 1300, 2800)

        if image_data_url and image_data_url.startswith("data:image/"):
            user_content = [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": user_msg},
            ]
        else:
            user_content = user_msg

        payload = {
            "model": mid,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_content},
            ],
            "reasoning_effort": spec["effort"],
            "chat_template_kwargs": {"enable_thinking": thinking_on},
            "temperature": 0,
            "max_tokens": eff_max,
            "stream": True,
        }

        conn = http.client.HTTPConnection(HOST, self.port, timeout=300)
        try:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            }
            conn.request("POST", "/v1/chat/completions", json.dumps(payload, ensure_ascii=False).encode("utf8"), headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read(8192).decode("utf8", "ignore")
                raise RuntimeError(f"oMLX 生成异常 HTTP {resp.status}: {err_body[:180]}")

            content_parts = []
            reasoning_chars = 0
            last_emitted = ""
            last_think_emit = 0.0
            finish_reason = ""

            for raw_line in resp:
                line = raw_line.strip()
                if not line or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    continue
                data_bytes = line[5:].strip()
                if data_bytes == b"[DONE]":
                    break
                try:
                    chunk = json.loads(data_bytes)
                except Exception:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_tok = delta.get("content") or ""
                if r_tok:
                    reasoning_chars += len(r_tok)
                if c_tok:
                    content_parts.append(c_tok)

                full_vis = "".join(content_parts)
                # Strip any <think>...</think> wrapper if present in content
                if "<think>" in full_vis and "</think>" not in full_vis:
                    in_inline_think = True
                    clean_vis = ""
                else:
                    in_inline_think = False
                    clean_vis = full_vis.split("</think>")[-1].split("<think>")[0].strip()

                if notify:
                    now = time.monotonic()
                    if clean_vis and clean_vis != last_emitted and len(clean_vis) >= 4:
                        last_emitted = clean_vis
                        notify({"partial": clean_vis})
                    elif not clean_vis and (reasoning_chars > 0 or in_inline_think) and (now - last_think_emit >= 0.45):
                        last_think_emit = now
                        n_c = reasoning_chars or len(full_vis)
                        notify({"partial": f"🧠 Inkling 2 Mini 正在深度思考推演中（已推演 {n_c} 字）…"})

            raw_full = "".join(content_parts)
            inline_think = ""
            if "<think>" in raw_full:
                after_open = raw_full.split("<think>", 1)[1]
                inline_think = after_open.split("</think>", 1)[0]
            total_think_chars = reasoning_chars or len(inline_think)
            final_text = raw_full
            if "</think>" in final_text:
                final_text = final_text.split("</think>")[-1]
            final_text = final_text.split("<think>")[0].strip()
            return {
                "content": final_text,
                "stopped_limit": finish_reason == "length",
                "reasoning_chars": total_think_chars,
                "max_tokens": eff_max,
            }
        finally:
            conn.close()


OMLX = OMLXServerManager()
_templates_cache = None
_past_index_cache = None


def _bg_warmup(profile_id: str = ""):
    prof = profile_id or get_selected_profile()
    if PROFILES.get(prof, {}).get("backend") == "omlx" and has_inkling():
        try:
            OMLX.ensure_started(preload_weights=True)
        except Exception:
            pass


def start_background_warmup():
    threading.Thread(target=_bg_warmup, daemon=True, name="omlx-warmup").start()


def status_payload() -> dict:
    sel = get_selected_profile()
    avail = []
    for k, v in PROFILES.items():
        ok = has_inkling() if v["backend"] == "omlx" else has_qwen4b()
        avail.append({**v, "available": ok})
    return {
        "selected": sel,
        "profile": PROFILES[sel],
        "profiles": avail,
        "omlxState": OMLX.state,
        "omlxAlive": OMLX.is_alive(),
        "omlxError": OMLX.last_error,
        "hasInkling": has_inkling(),
        "hasQwen4B": has_qwen4b(),
    }


def load_templates() -> list[dict]:
    global _templates_cache
    if _templates_cache is None:
        if TEMPLATES_FILE.is_file():
            _templates_cache = json.loads(TEMPLATES_FILE.read_text(encoding="utf8"))
        else:
            _templates_cache = []
    return _templates_cache


def search_templates(query: str, limit: int = 16) -> list[dict]:
    """0.05s multi-keyword fuzzy search over 270+ exam/slide/homework code templates."""
    tpls = load_templates()
    q = (query or "").strip().lower()
    cat_boost = {
        "历年真题公共代码": 30,
        "历年真题题干代码": 24,
        "26秋讲义代码页": 20,
        "CUDA核函数库": 15,
        "CUDA解题模板": 12,
        "Ascend C解题模板": 12,
    }
    if not q:
        # Return highest-value past exam & 26-Fall shared code templates by default
        ranked = sorted(tpls, key=lambda t: -cat_boost.get(t.get("category", ""), 5))
        return ranked[:limit]

    terms = [t for t in re.split(r"\s+", q) if t]
    scored = []
    for t in tpls:
        hay_title = (t["title"] + " " + t["category"] + " " + t.get("keywords", "")).lower()
        hay_code = t["code"].lower()
        hay_all = hay_title + "\n" + hay_code
        if not all(term in hay_all for term in terms):
            continue
        score = cat_boost.get(t.get("category", ""), 5)
        for term in terms:
            if term in t["title"].lower():
                score += 25
            if term in hay_code:
                score += 15
        scored.append((score, t))
    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored[:limit]]


def run_vision_ocr(image_data_url: str) -> str:
    """Run native macOS Apple Vision offline OCR binary on a base64 data URI image."""
    if not VISION_OCR_BIN.is_file():
        swift_src = ROOT / "scripts" / "vision_ocr.swift"
        if sys.platform == "darwin" and swift_src.is_file() and Path("/usr/bin/swiftc").is_file():
            try:
                VISION_OCR_BIN.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["/usr/bin/swiftc", "-O", str(swift_src), "-o", str(VISION_OCR_BIN)], check=True, capture_output=True, timeout=60)
            except Exception:
                pass
    if not VISION_OCR_BIN.is_file():
        raise RuntimeError("未找到本机 Apple Vision OCR 组件 (vision-ocr)。")
    if not image_data_url or "," not in image_data_url:
        raise ValueError("图片数据格式无效。")
    header, b64 = image_data_url.split(",", 1)
    ext = ".png" if "png" in header.lower() else ".jpg"
    raw = base64.b64decode(b64)
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("单张图片请勿超过 20MB。")
    with tempfile.NamedTemporaryFile(prefix="exam_ocr_", suffix=ext, delete=False) as tf:
        tf.write(raw)
        tmp_path = Path(tf.name)
    try:
        out = subprocess.check_output(
            [str(VISION_OCR_BIN), str(tmp_path)],
            stderr=subprocess.STDOUT,
            timeout=25,
        ).decode("utf8", errors="ignore")
        return out.strip()
    finally:
        tmp_path.unlink(missing_ok=True)


def match_past_exam(q_text: str, search_module) -> list[dict]:
    """Check if query closely matches any 2023-2025 past exam item and surface official answer + rubric warnings."""
    global _past_index_cache
    if not q_text or not q_text.strip():
        return []
    if _past_index_cache is None:
        _past_index_cache = []
        for rec in search_module.records.values():
            if rec.get("kind") == "真题":
                stem_raw = rec.get("q") or rec.get("title") or ""
                norm = search_module.canon(stem_raw)
                toks = set(search_module.terms(stem_raw))
                if len(norm) >= 10:
                    _past_index_cache.append((norm, toks, rec))

    parsed = search_module.parse(q_text)
    q_stem = parsed["stem"] if parsed else q_text
    q_norm = search_module.canon(q_stem)
    q_toks = set(search_module.terms(q_stem))
    if len(q_norm) < 8:
        return []

    matches = []
    for p_norm, p_toks, rec in _past_index_cache:
        score = 0.0
        if q_norm == p_norm or (len(q_norm) >= 18 and (q_norm in p_norm or p_norm in q_norm)):
            score = 0.99
        elif q_toks and p_toks:
            inter = len(q_toks & p_toks)
            jacc = inter / max(1, min(len(q_toks), len(p_toks)))
            if jacc >= 0.68:
                seq = difflib.SequenceMatcher(None, q_norm[:220], p_norm[:220]).ratio()
                score = 0.5 * jacc + 0.5 * seq
        if score >= 0.72:
            opts = rec.get("opts") or []
            ans = rec.get("answer") or ""
            true_texts = [
                f"{l}. {t}"
                for l, t in zip("ABCDEFGH", opts)
                if ans and (l in ans) != bool(rec.get("negative"))
            ]
            matches.append((score, {
                "id": rec["id"],
                "title": rec["title"],
                "source": rec["source"],
                "ans_raw": rec.get("ans_raw") or ans,
                "true_options": true_texts,
                "warn": rec.get("warn", ""),
                "study_note": rec.get("study_note", ""),
                "score": round(score, 2),
            }))
    matches.sort(key=lambda x: -x[0])
    return [m[1] for m in matches[:2]]
