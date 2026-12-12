"""white-moss identity, pinned weights, and generation defaults."""

from ..moss_config import TEXT_ENCODER
from ...config import model_cache_dir
from ...contracts import ModelInfo

MODEL_INFO = ModelInfo(id="white-moss", owned_by="White AI Studio")
CACHE_DIR = model_cache_dir(MODEL_INFO.id)
COMFY_COMMIT = "7cebca52227c63b4180ceed448cbd7ad22903b6d"
MODEL_REPO = "Comfy-Org/MOSS-Image"
MODEL_REVISION = "24147db865fcdc207270f844777587223fed8d6e"
# 扩散主体是 white-moss 全参数 SFT 的 EMA 权重，经 Modal Volume 上传，不参与 hf_hub_download。
DIFFUSION_FILE = "WHITEMOSS140EMA.safetensors"
MODEL_FILES = (
    TEXT_ENCODER,
    "vae/flux2-vae_small.safetensors",
)
CFG = 3.0
