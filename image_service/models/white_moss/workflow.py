from ..moss_workflow import build_workflow, generation_workflow as generation_workflow
from .config import CFG, DIFFUSION_FILE, MODEL_FILES


def load_workflow() -> dict:
    return build_workflow(DIFFUSION_FILE, *MODEL_FILES, cfg=CFG, model_node_id="1", prefix="moss_image_t2i")
