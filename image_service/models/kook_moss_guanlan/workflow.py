from ..moss_workflow import build_workflow, generation_workflow as generation_workflow
from .config import CFG, LORA_STRENGTH, MODEL_FILES, SLG_END, SLG_SINGLE_LAYERS, SLG_START


def load_workflow() -> dict:
    graph = build_workflow(*MODEL_FILES, cfg=CFG, model_node_id="19", prefix="moss_guanlan_t2i")
    graph["18"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["1", 0], "lora_name": "kook-moss-guanlan.safetensors", "strength_model": LORA_STRENGTH},
    }
    graph["19"] = {
        "class_type": "SkipLayerGuidanceDiTSimple",
        "inputs": {
            "model": ["18", 0],
            "double_layers": "",
            "single_layers": SLG_SINGLE_LAYERS,
            "start_percent": SLG_START,
            "end_percent": SLG_END,
        },
    }
    return graph
