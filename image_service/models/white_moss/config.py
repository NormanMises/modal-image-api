"""white-moss identity, pinned weights, and generation defaults."""

from ...config import model_cache_dir
from ...contracts import ModelInfo

MODEL_INFO = ModelInfo(id="white-moss", owned_by="White AI Studio")
CACHE_DIR = model_cache_dir(MODEL_INFO.id)
COMFY_COMMIT = "7cebca52227c63b4180ceed448cbd7ad22903b6d"
TEMPLATE_COMMIT = "67984637eefcd4825dcf5c134e39034785be1682"
TEMPLATE_NAME = "image_moss_image_t2i.json"
MODEL_REPO = "Comfy-Org/MOSS-Image"
MODEL_REVISION = "24147db865fcdc207270f844777587223fed8d6e"
# 扩散主体是 white-moss 全参数 SFT 的 EMA 权重，经 Modal Volume 上传，不参与 hf_hub_download。
DIFFUSION_FILE = "WHITEMOSS140EMA.safetensors"
MODEL_FILES = (
    "text_encoders/qwen3.5_9b_bf16.safetensors",
    "vae/flux2-vae_small.safetensors",
)
MOSS_NEGATIVE_PROMPT = "worst quality, bad anatomy, watermark, jpeg artifact"
LONG_EDGE = 1536
CFG = 3.0
ENABLE_SLG = True
ENABLE_PROMPT_ENHANCER = False
