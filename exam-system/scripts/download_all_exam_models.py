#!/usr/bin/env python3
"""Download Inkling-2-Mini-oQ4e-mtp (MLX + DSpark MTP + BF16 Vision) and Qwen3-4B-Instruct-2507 (GGUF backup)."""
import os
import subprocess
import sys
import time
from pathlib import Path

EXAM_SYS = Path(__file__).resolve().parents[1]
MLX_DEST = EXAM_SYS / "models" / "mlx" / "Inkling-2-Mini-oQ4e-mtp"


def download_qwen4b():
    print("\n=== [1/2] Downloading Qwen3-4B-Instruct-2507-Q4_K_M.gguf (llama.cpp backup engine) ===", flush=True)
    rc = subprocess.call([sys.executable, str(EXAM_SYS / "src" / "download_models.py"), "--only-4b", "--yes"])
    if rc != 0:
        raise RuntimeError(f"Qwen3-4B download exited with code {rc}")


def download_inkling():
    print("\n=== [2/2] Downloading mlx-community/Inkling-2-Mini-oQ4e-mtp (Primary oMLX VLM + DSpark MTP) ===", flush=True)
    MLX_DEST.mkdir(parents=True, exist_ok=True)
    # Disable hf_xet if using hf-mirror (hf-mirror uses standard HTTP LFS cleanly)
    for endpoint in ("https://hf-mirror.com", "https://huggingface.co"):
        print(f"  Trying endpoint: {endpoint} -> {MLX_DEST}", flush=True)
        os.environ["HF_ENDPOINT"] = endpoint
        if "hf-mirror" in endpoint:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        else:
            os.environ.pop("HF_HUB_DISABLE_XET", None)
        try:
            from huggingface_hub import snapshot_download
            t0 = time.monotonic()
            path = snapshot_download(
                repo_id="mlx-community/Inkling-2-Mini-oQ4e-mtp",
                local_dir=str(MLX_DEST),
                max_workers=4,
            )
            files = sorted(p.name for p in MLX_DEST.iterdir() if p.is_file() and not p.name.startswith("."))
            total_gb = sum(p.stat().st_size for p in MLX_DEST.rglob("*") if p.is_file()) / (1024 ** 3)
            print(f"  ✓ Downloaded Inkling-2-Mini-oQ4e-mtp ({total_gb:.2f} GiB, {len(files)} top files) in {time.monotonic()-t0:.1f}s!", flush=True)
            print(f"  Files: {files}", flush=True)
            return
        except Exception as exc:
            print(f"  ! Endpoint {endpoint} error: {exc}", flush=True)
    raise RuntimeError("Failed to download mlx-community/Inkling-2-Mini-oQ4e-mtp from all endpoints")


if __name__ == "__main__":
    download_qwen4b()
    download_inkling()
    print("\n✓ All primary (Inkling-2-Mini-oQ4e-mtp) and backup (Qwen3-4B) weights ready!", flush=True)
