from ..moss_workflow import build_workflow, generation_workflow as generation_workflow
from .config import CFG, LORA_STRENGTH, MODEL_FILES


def load_workflow() -> dict:
    graph = build_workflow(*MODEL_FILES, cfg=CFG, model_node_id="18", prefix="moss_guanlan_t2i")
    graph["18"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["1", 0], "lora_name": "kook-moss-guanlan.safetensors", "strength_model": LORA_STRENGTH},
    }
    return graph
