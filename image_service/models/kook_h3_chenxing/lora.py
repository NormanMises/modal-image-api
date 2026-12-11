"""Download and verify the Chenxing LoRA for the native ComfyUI loader."""

import hashlib
from pathlib import Path
import tempfile
import urllib.request

from .config import LORA_FILENAME, LORA_SHA256, LORA_URL


def download_lora(cache_dir: str) -> Path:
    path = Path(cache_dir) / LORA_FILENAME
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == LORA_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".chenxing-", dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        with urllib.request.urlopen(LORA_URL, timeout=120) as source, temporary.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != LORA_SHA256:
            raise ValueError("尘星 LoRA SHA256 校验失败")
        temporary.replace(path)
    return path
