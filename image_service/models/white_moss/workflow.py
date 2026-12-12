"""Adapt the pinned official image_moss_image_t2i template for white-moss (no LoRA)."""

import copy
import json
from pathlib import Path
import secrets

from .config import (
    CFG,
    DIFFUSION_FILE,
    ENABLE_PROMPT_ENHANCER,
    ENABLE_SLG,
    LONG_EDGE,
    MODEL_FILES,
    MOSS_NEGATIVE_PROMPT,
)


def load_workflow() -> dict:
    workflow = json.loads(Path("/opt/white-moss-workflow/api.json").read_text())
    template = json.loads(Path("/opt/white-moss-workflow/template.json").read_text())
    nodes = {node["id"]: node for node in template["definitions"]["subgraphs"][0]["nodes"]}
    workflow["18:1"]["inputs"]["unet_name"] = DIFFUSION_FILE
    workflow["18:2"]["inputs"]["clip_name"] = Path(MODEL_FILES[0]).name
    workflow["18:3"]["inputs"]["vae_name"] = Path(MODEL_FILES[1]).name
    workflow["18:14"]["inputs"]["value"] = nodes[14]["widgets_values"][0]
    workflow["18:5"]["inputs"]["text"] = MOSS_NEGATIVE_PROMPT
    workflow["18:7"]["inputs"]["cfg"] = CFG
    workflow["18:16"]["inputs"]["switch"] = ENABLE_PROMPT_ENHANCER
    workflow["18:24"]["inputs"]["switch"] = ENABLE_SLG
    return workflow


def generation_size(width: int, height: int) -> tuple[int, int]:
    long_side = max(width, height)
    short_side = min(width, height)
    # EmptyFlux2LatentImage uses one latent cell per 16 pixels.
    cells = (short_side * (LONG_EDGE // 16) + long_side // 2) // long_side
    short_edge = max(1, cells) * 16
    return (LONG_EDGE, short_edge) if width >= height else (short_edge, LONG_EDGE)


def generation_workflow(workflow: dict, prompt: str, width: int, height: int) -> dict:
    width, height = generation_size(width, height)
    workflow = copy.deepcopy(workflow)
    workflow["18:17"]["inputs"]["value"] = prompt
    workflow["18:6"]["inputs"].update(width=width, height=height)
    workflow["18:7"]["inputs"]["seed"] = secrets.randbits(63)
    return workflow
