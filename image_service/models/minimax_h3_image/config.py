"""MiniMax H3-Image identity, pinned weights, and generation defaults."""

from ...config import model_cache_dir
from ...contracts import ModelInfo

MODEL_INFO = ModelInfo(id="minimax-h3-image", owned_by="MiniMax")
CACHE_DIR = model_cache_dir(MODEL_INFO.id)
# H3-Image 需要支持 MiniMaxH3ImageConditioning 原生节点的 ComfyUI 版本。
COMFY_COMMIT = "989d93d0d968e704c589ce0146bb18c77f6b50cc"
MODEL_REPO = "Comfy-Org/MiniMax-H3-Image"
MODEL_REVISION = "a70325ac34ca5c0c83df578bb5e02237460c1d8d"
MODEL_FILES = (
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "vae/minimax_h3_image_vae_fp16.safetensors",
)
STEPS = 6
CFG = 1.0
SAMPLER = "euler"
SCHEDULER = "simple"
