"""MOSS-Image basic text-to-image workflow with Guanlan LoRA."""

import copy
from pathlib import Path
import secrets

from ..moss_config import MOSS_NEGATIVE_PROMPT
from ..moss_size import generation_size
from .config import CFG, ENABLE_SLG, LORA_STRENGTH, MODEL_FILES


def load_workflow() -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": Path(MODEL_FILES[0]).name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": Path(MODEL_FILES[1]).name, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": Path(MODEL_FILES[2]).name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": MOSS_NEGATIVE_PROMPT, "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 0, "steps": 25, "cfg": CFG, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1,
                "model": ["15", 0] if ENABLE_SLG else ["18", 0],
                "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            },
        },
        "15": {
            "class_type": "SkipLayerGuidanceDiTSimple",
            "inputs": {"double_layers": "", "single_layers": "22", "start_percent": 0, "end_percent": 0.5, "model": ["18", 0]},
        },
        "18": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": "kook-moss-guanlan.safetensors", "strength_model": LORA_STRENGTH},
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "moss_guanlan_t2i", "images": ["8", 0]}},
    }


def generation_workflow(workflow: dict, prompt: str, width: int, height: int) -> dict:
    width, height = generation_size(width, height)
    workflow = copy.deepcopy(workflow)
    workflow["4"]["inputs"]["text"] = prompt
    workflow["6"]["inputs"].update(width=width, height=height)
    workflow["7"]["inputs"]["seed"] = secrets.randbits(63)
    return workflow
