"""Adapt the pinned official image_minimax_h3_image_t2i template for API inputs.

H3 与观澜的差异：
- 不需要 LoRA / negative prompt / SLG
- 提示词增强（PE）通过 ComfySwitchNode 切换，默认关闭
- MiniMaxH3ImageConditioning 直接接收 prompt + width + height，不需要单独 EmptyLatent
"""

import copy
import json
from pathlib import Path
import secrets

from .config import (
    CFG,
    ENABLE_PROMPT_ENHANCER,
    MODEL_FILES,
    PROMPT_ENHANCER_FILE,
    SAMPLER,
    SCHEDULER,
    STEPS,
)


def load_workflow() -> dict:
    """Build the API-format workflow from the official UI template.

    H3 官方只发布 UI 格式（subgraph 嵌套），需要手动展开为 API 格式。
    外层节点 23 是 subgraph 引用，子图内节点用 "23:<id>" 前缀。
    """
    template = json.loads(Path("/opt/minimax-h3-workflow/template.json").read_text())
    sg = template["definitions"]["subgraphs"][0]
    nodes = {n["id"]: n for n in sg["nodes"]}

    # 提取 PE 相关的默认值（system prompt 等），保持与官方模板一致
    pe_system_prompt = nodes[17]["widgets_values"][0]  # PrimitiveStringMultiline: PE system prompt
    pe_user_template = nodes[20]["widgets_values"][0]  # PrimitiveStringMultiline: PE user template

    workflow = {
        # --- 外层节点 ---
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "minimax_h3_image_t2i",
                "images": ["23:8", 0],
            },
        },
        # --- Subgraph 内节点（23: 前缀）---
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
                "prompt": ["23:18", 0],  # 来自 PreviewAny（PE 开关后的最终 prompt）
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
        # --- PE（提示词增强）路径，默认关闭 ---
        "23:15": {
            "class_type": "TextGenerateV2",
            "inputs": {
                "clip": ["23:16", 0],
                "prompt": ["23:19", 0],
                "system_prompt": ["23:17", 0],
                "max_length": 8192,
                "sampling_mode": "on",
                "sampling_mode.temperature": 1.0,
                "sampling_mode.top_k": 20,
                "sampling_mode.top_p": 0.95,
                "sampling_mode.min_p": 0.0,
                "sampling_mode.repetition_penalty": 1.0,
                "sampling_mode.presence_penalty": 0.0,
                "sampling_mode.seed": 0,
                "thinking": True,
                "use_default_template": True,
                "mtp": "auto",
            },
        },
        "23:16": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": Path(PROMPT_ENHANCER_FILE).name,
                "type": "minimax",
                "device": "default",
            },
        },
        "23:17": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {
                "value": pe_system_prompt,
            },
        },
        "23:18": {
            "class_type": "PreviewAny",
            "inputs": {
                "source": ["23:22", 0],
            },
        },
        "23:19": {
            "class_type": "StringReplace",
            "inputs": {
                "string": ["23:20", 0],
                "find": "{input text}",
                "replace": ["23:24", 0],
            },
        },
        "23:20": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {
                "value": pe_user_template,
            },
        },
        "23:22": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ENABLE_PROMPT_ENHANCER,
                "on_false": ["23:24", 0],  # PE 关闭：直接用原始 prompt
                "on_true": ["23:26", 0],   # PE 开启：用扩展后的 caption
            },
        },
        "23:24": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {
                "value": "",  # 占位，generation_workflow 会覆盖
            },
        },
        "23:26": {
            "class_type": "JsonExtractString",
            "inputs": {
                "json_string": ["23:15", 0],
                "key": "expanded_caption",
            },
        },
    }
    return workflow


def generation_workflow(workflow: dict, prompt: str, width: int, height: int) -> dict:
    """注入用户输入：prompt、尺寸、随机 seed。直接使用用户请求的宽高，不做换算。"""
    workflow = copy.deepcopy(workflow)
    workflow["23:24"]["inputs"]["value"] = prompt
    workflow["23:5"]["inputs"]["width"] = width
    workflow["23:5"]["inputs"]["height"] = height
    workflow["23:7"]["inputs"]["seed"] = secrets.randbits(63)
    return workflow
