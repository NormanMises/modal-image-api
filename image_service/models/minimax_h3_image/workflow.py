"""MiniMax H3-Image native text-to-image workflow."""

import copy
from pathlib import Path
import secrets

from .config import CFG, MODEL_FILES, SAMPLER, SCHEDULER, STEPS


def load_workflow() -> dict:
    return {
        "23:24": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "minimax_h3_image_t2i",
                "images": ["23:8", 0],
            },
        },
        "23:1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": Path(MODEL_FILES[0]).name,
                "weight_dtype": "default",
            },
        },
        "23:2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": Path(MODEL_FILES[1]).name,
                "type": "minimax",
                "device": "default",
            },
        },
        "23:3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": Path(MODEL_FILES[2]).name,
            },
        },
        "23:5": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {
                "clip": ["23:2", 0],
                "vae": ["23:3", 0],
                "prompt": ["23:24", 0],
                "width": 1024,  # 占位，generation_workflow 会覆盖
                "height": 1024,
            },
        },
        "23:6": {
            "class_type": "ConditioningZeroOut",
            "inputs": {
                "conditioning": ["23:5", 0],
            },
        },
        "23:7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["23:1", 0],
                "positive": ["23:5", 0],
                "negative": ["23:6", 0],
                "latent_image": ["23:5", 1],
                "seed": 42,  # 占位，generation_workflow 会覆盖
                "steps": STEPS,
                "cfg": CFG,
                "sampler_name": SAMPLER,
                "scheduler": SCHEDULER,
                "denoise": 1.0,
            },
        },
        "23:8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["23:7", 0],
                "vae": ["23:3", 0],
            },
        },
    }


def generation_workflow(workflow: dict, prompt: str, width: int, height: int) -> dict:
    """注入用户输入：prompt、尺寸、随机 seed。直接使用用户请求的宽高，不做换算。"""
    workflow = copy.deepcopy(workflow)
    workflow["23:24"]["inputs"]["value"] = prompt
    workflow["23:5"]["inputs"]["width"] = width
    workflow["23:5"]["inputs"]["height"] = height
    workflow["23:7"]["inputs"]["seed"] = secrets.randbits(63)
    return workflow
