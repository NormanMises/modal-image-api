"""MiniMax H3-Image inference through ComfyUI's official native nodes."""

from pathlib import Path
from time import perf_counter

from ...comfy import ComfyClient
from ...contracts import ImageBackend
from ...timing import log_timing
from .config import MODEL_FILES, MODEL_REPO, MODEL_REVISION
from .workflow import generation_workflow, load_workflow


def prepare_models(cache_dir: str) -> Path:
    from huggingface_hub import hf_hub_download

    model_dir = Path(cache_dir) / "comfyui" / "models"
    for filename in MODEL_FILES:
        hf_hub_download(MODEL_REPO, filename, revision=MODEL_REVISION, local_dir=model_dir)
    return model_dir


class MinimaxH3ImageBackend(ImageBackend):
    def load(self, cache_dir: str) -> None:
        started = perf_counter()
        model_dir = prepare_models(cache_dir)
        log_timing("weights_prepare", started, model="minimax-h3-image")
        self.workflow = load_workflow()
        self.client = ComfyClient()
        self.client.start(model_dir)

    def generate(self, prompt: str, width: int, height: int) -> list[str]:
        started = perf_counter()
        workflow = generation_workflow(self.workflow, prompt, width, height)
        cond = workflow["23:5"]["inputs"]
        log_timing("workflow_prepare", started, width=cond["width"], height=cond["height"])
        return self.client.generate(workflow)
