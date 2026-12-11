"""Native ComfyUI wiring from the supplied Chenxing workflow."""

import copy
from pathlib import Path
import secrets

from .config import CFG, LORA_FILENAME, LORA_STRENGTH, MODEL_FILES, SAMPLER, SCHEDULER, STEPS


def load_workflow() -> dict:
    return {
        "35": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": Path(MODEL_FILES[0]).name, "weight_dtype": "default"},
        },
        "36": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": Path(MODEL_FILES[1]).name, "type": "minimax", "device": "default"},
        },
        "39": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": Path(MODEL_FILES[2]).name},
        },
        "38": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}},
        "54": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {
                "clip": ["36", 0], "vae": ["39", 0], "prompt": ["38", 0], "width": 1024, "height": 1024,
            },
        },
        "62": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["54", 0]}},
        "77": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["35", 0], "lora_name": LORA_FILENAME, "strength_model": LORA_STRENGTH},
        },
        "63": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 42, "steps": STEPS, "cfg": CFG,
                "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1,
                "model": ["77", 0], "positive": ["54", 0], "negative": ["62", 0], "latent_image": ["54", 1],
            },
        },
        "50": {"class_type": "VAEDecode", "inputs": {"samples": ["63", 0], "vae": ["39", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["50", 0], "filename_prefix": "chenxing_h3"}},
    }


def generation_workflow(workflow: dict, prompt: str, width: int, height: int) -> dict:
    workflow = copy.deepcopy(workflow)
    workflow["38"]["inputs"]["value"] = prompt
    workflow["54"]["inputs"].update(width=width, height=height)
    workflow["63"]["inputs"]["seed"] = secrets.randbits(63)
    return workflow
