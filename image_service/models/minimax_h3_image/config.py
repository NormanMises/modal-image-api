"""MiniMax H3-Image identity, pinned weights, and generation defaults."""

from ...config import model_cache_dir
from ...contracts import ModelInfo

MODEL_INFO = ModelInfo(id="minimax-h3-image", owned_by="MiniMax")
CACHE_DIR = model_cache_dir(MODEL_INFO.id)
# H3-Image 需要支持 MiniMaxH3ImageConditioning 原生节点的 ComfyUI 版本。
COMFY_COMMIT = "989d93d0d968e704c589ce0146bb18c77f6b50cc"
TEMPLATE_COMMIT = "b4aa5dae282ea3342400e05063a3330776852110"
TEMPLATE_NAME = "image_minimax_h3_image_t2i.json"
MODEL_REPO = "Comfy-Org/MiniMax-H3-Image"
MODEL_REVISION = "a70325ac34ca5c0c83df578bb5e02237460c1d8d"
PROMPT_ENHANCER_FILE = "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"
MODEL_FILES = (
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "vae/minimax_h3_image_vae_fp16.safetensors",
    # PE 编码器：提示词增强默认关闭，但 ComfyUI 静态校验要求 CLIPLoader 引用的文件存在。
    PROMPT_ENHANCER_FILE,
)
# 提示词增强（PE）默认关闭：官方模板 ComfySwitchNode 默认 false，
# 开启时才会额外加载 qwen3.5_9b_w4a8_gptq 作为扩展器，按 AGENTS.md 规范保持关闭。
ENABLE_PROMPT_ENHANCER = False
STEPS = 6
CFG = 1.0
SAMPLER = "euler"
SCHEDULER = "simple"
