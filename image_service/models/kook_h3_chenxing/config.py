"""KOOK Chenxing LoRA on MiniMax H3-Image."""

from urllib.parse import urlencode

from ..minimax_h3_image.config import (
    COMFY_COMMIT,
    MODEL_FILES as H3_MODEL_FILES,
    MODEL_REPO,
    MODEL_REVISION,
    PROMPT_ENHANCER_FILE,
)
from ...config import model_cache_dir
from ...contracts import ModelInfo

MODEL_INFO = ModelInfo(id="kook-h3-chenxing", owned_by="KookYan")
CACHE_DIR = model_cache_dir(MODEL_INFO.id)
MODEL_FILES = tuple(name for name in H3_MODEL_FILES if name != PROMPT_ENHANCER_FILE)
LORA_FILENAME = "KOOK-Minimax-H3-image-尘星.safetensors"
LORA_SHA256 = "175155979c836053096454dcf9a150cb92178165b18cfe72d7b41be8e329a341"
LORA_URL = (
    "https://modelscope.cn/api/v1/models/KookYan/KOOK-Minimax-H3-image-chenxing/repo"
    "?" + urlencode(
        {
            "Revision": "fbfc3a171e215636db79319f95c3551a6a663af3",
            "FilePath": LORA_FILENAME,
        }
    )
)
LORA_STRENGTH = 0.8
STEPS = 6
CFG = 1.0
SAMPLER = "lcm"
SCHEDULER = "sgm_uniform"
