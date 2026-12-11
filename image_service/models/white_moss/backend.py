"""white-moss inference through the official MOSS-Image workflow (no LoRA)."""

from pathlib import Path
from time import perf_counter

from ...comfy import ComfyClient
from ...contracts import ImageBackend
from ...timing import log_timing
from .config import DIFFUSION_FILE, MODEL_FILES, MODEL_REPO, MODEL_REVISION
from .workflow import generation_workflow, load_workflow


def prepare_models(cache_dir: str) -> Path:
    from huggingface_hub import hf_hub_download

    model_dir = Path(cache_dir) / "comfyui" / "models"
    for filename in MODEL_FILES:
        hf_hub_download(MODEL_REPO, filename, revision=MODEL_REVISION, local_dir=model_dir)
    # white-moss 扩散主体权重由外部上传到共享 Volume，不在此下载。
    diffusion_path = model_dir / "diffusion_models" / DIFFUSION_FILE
    if not diffusion_path.exists():
        raise FileNotFoundError(f"white-moss 权重未找到，请先上传：{diffusion_path}")
    return model_dir


class WhiteMossBackend(ImageBackend):
    def load(self, cache_dir: str) -> None:
        started = perf_counter()
        model_dir = prepare_models(cache_dir)
        log_timing("weights_prepare", started, model="white-moss")
        self.workflow = load_workflow()
        self.client = ComfyClient()
        self.client.start(model_dir)

    def generate(self, prompt: str, width: int, height: int) -> list[str]:
        started = perf_counter()
        workflow = generation_workflow(self.workflow, prompt, width, height)
        size = workflow["18:6"]["inputs"]
        log_timing("workflow_prepare", started, width=size["width"], height=size["height"])
        return self.client.generate(workflow)
