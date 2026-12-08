# Modal image API

[English](README.md) · [简体中文](README.zh-CN.md)

This API runs three image models on [Modal](https://modal.com/) and accepts OpenAI Images requests.
Each model has its own GPU container and inference dependencies. All models share one API and one weight cache Volume.

## Supported models

| API model ID | Model | Runtime |
| --- | --- | --- |
| `minimax-h3-image` | [MiniMax H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Native ComfyUI workflow |
| `z-image-turbo` | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Native PyTorch |
| `kook-moss-guanlan` | [KOOK Guanlan](https://www.modelscope.cn/models/KookYan/Kook_Moss_SFT_guanlan) | ComfyUI, MOSS-Image-SFT + Guanlan LoRA |

All three models use L40S GPUs. Each request generates one PNG and returns it as Base64 JSON.
Guanlan uses `size` as an aspect ratio. It scales the dimensions to 1,500,000 pixels, then rounds each dimension up to a multiple of 16.
For example, `1080x1920` produces `928x1648`. Alignment may slightly change the aspect ratio. The service returns the native image without cropping or resizing it afterward.

## Deploy

Use Python 3.12 and a Modal account with GPU access. Run these commands from the repository root.

1. Install the dependencies and sign in to Modal.

   ```bash
   pip install -r requirements.txt
   modal token new
   ```

2. Create the API authentication Secret.

   ```bash
   modal secret create image-api-auth API_KEY=replace-with-a-long-random-secret
   ```

   Clients use this `API_KEY` as their Bearer token. It is separate from your Modal login token. Keep the real key out of Git and client-side browser code.

3. Deploy the service.

   ```bash
   modal deploy images_app.py
   ```

The HTTP server scales to zero when idle. If a request returns HTTP 503 during startup, retry with backoff.
The first GPU container downloads its model weights. Later containers reuse the cached files.

## Find the current API endpoint

Run this command in the Modal workspace used for deployment:

```bash
modal server info images-api/images_http
```

Copy the Server URL from the output and append `/v1` to get the `base_url` for an OpenAI-compatible client. The deployment log also shows the Server URL.

If the CLI reports `No such command 'server'`, use uv to run a version that supports it:

```bash
uvx --from modal==1.6.4 modal server info images-api/images_http
```

## Generate an image

Replace the example host with the one printed by Modal when you deploy.

```bash
export BASE_URL="https://your-server.example/v1"
export API_KEY="your-api-key"
```

List the available models with `GET /v1/models`.

```bash
curl "$BASE_URL/models" -H "Authorization: Bearer $API_KEY"
```

Generate an image with `POST /v1/images/generations`. Change `model` to select a different model.

```bash
curl "$BASE_URL/images/generations" \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kook-moss-guanlan",
    "prompt": "a red ceramic cup on a wooden table, natural daylight",
    "size": "1080x1920",
    "response_format": "b64_json"
  }'
```

Read the PNG from `data[0].b64_json`. Use the `x-request-id` response header to find the generation in the logs.

<details>
<summary>Request fields, responses, and errors</summary>

| Field | Required | Behavior |
| --- | --- | --- |
| `model` | Yes | Use an ID returned by `/v1/models`. |
| `prompt` | Yes | A non-empty text prompt. |
| `size` | No | `WIDTHxHEIGHT`, with positive integers. Defaults to `1024x1024`. MOSS converts this to its generation dimensions as described above. Z-Image passes it to native inference. MiniMax passes the requested dimensions directly to its conditioning node. |
| `response_format` | No | Only `b64_json` is supported. |

Each request generates one image. The API does not expose `n`, `steps`, `quality`, or `seed` controls.

```json
{
  "created": 1790000000,
  "data": [{"b64_json": "<base64-encoded PNG>"}]
}
```

Errors use the OpenAI format.

```json
{
  "error": {
    "message": "prompt must be a non-empty string.",
    "type": "invalid_request_error",
    "param": "prompt",
    "code": null
  }
}
```

Invalid inputs return HTTP 400, invalid credentials return 401, and server failures return 500.

</details>

<details>
<summary>Use the OpenAI Python client and save the image</summary>

The client is included in `requirements.txt`. The example uses the environment variables above.

```python
import base64
import os
from pathlib import Path

from openai import OpenAI

client = OpenAI(api_key=os.environ["API_KEY"], base_url=os.environ["BASE_URL"])
result = client.images.generate(
    model="kook-moss-guanlan",
    prompt="a red ceramic cup on a wooden table, natural daylight",
    size="1024x1024",
    response_format="b64_json",
)
Path("image.png").write_bytes(base64.b64decode(result.data[0].b64_json))
```

MOSS generates `1232x1232` for this square request.

</details>

## Model settings

Each model defines its own sampler settings. Clients supply `model`, `prompt`, and optionally `size`.

<details>
<summary>MOSS Guanlan weights and workflow settings</summary>

Guanlan runs ComfyUI with custom nodes disabled. It uses the API-export graph of the official `image_moss_image_t2i.json` template, adapted for the following weights and settings. ComfyUI, the template, and the model files use the revisions in [config.py](image_service/models/guanlan/config.py).

| Setting | Value |
| --- | --- |
| Base model | `moss_image_sft_bf16.safetensors` |
| Text encoder | `qwen3.5_9b_bf16.safetensors` |
| VAE | `flux2-vae_small.safetensors` |
| Guanlan LoRA | Native `LoraLoaderModelOnly` node, strength `1.0`, SHA256-verified download |
| Steps | `25` |
| CFG | `3.0` |
| Sampler / scheduler | `er_sde` / `simple` |
| Skip-layer guidance | Enabled, layer `22`, range `0` to `0.5` |
| Prompt enhancement | Disabled. The original prompt goes to text encoding. |
| Negative prompt | `worst quality, bad anatomy, watermark, jpeg artifact` |
| Seed | Random for each request |
| Generation dimensions | Target `1,500,000` pixels, then round each dimension up to a multiple of `16` |

BF16 in the filenames describes the weights. ComfyUI chooses runtime precision through its default policy; the text encoder currently runs in FP16.
Workflow wiring and size conversion are in [workflow.py](image_service/models/guanlan/workflow.py). Some sampling values come from the pinned template rather than local configuration constants.

</details>

<details>
<summary>MiniMax H3-Image settings</summary>

MiniMax uses an INT8 diffusion model, an INT8 Qwen3-VL 32B text encoder, and an FP16 VAE. Each request uses a random seed and runs 6 Euler steps with the `simple` scheduler and CFG `1.0`.

Prompt enhancement is off. ComfyUI still needs the Qwen3.5-9B weights to validate the workflow. [Weights and template](image_service/models/minimax_h3/config.py) · [Workflow](image_service/models/minimax_h3/workflow.py)

</details>

<details>
<summary>Z-Image-Turbo settings</summary>

Z-Image uses its native PyTorch inference code, with BF16 weights, 8 steps, guidance `0.0`, and `_native_flash` attention by default. Compilation is disabled.
See [config.py](image_service/models/z_image/config.py) and [backend.py](image_service/models/z_image/backend.py).

</details>

## Development and operation

<details>
<summary>Project structure and adding a model</summary>

```text
images_app.py                  Deployment entry for the CPU API and model Apps
image_service/
  api.py                       HTTP validation, authentication, and responses
  contracts.py                 ImageBackend interface and model metadata
  registry.py                  Model metadata and generation functions
  deployment.py                Shared ModelWorker lifecycle and Modal calls
  catalog.py                   Enabled model deployments
  config.py                    Shared service names and cache paths
  storage.py                   Shared model-weight Volume
  encoding.py                  PNG / Base64 encoding
  timing.py                    Request IDs and structured timing logs
  comfy.py                     Internal ComfyUI process and workflow execution
  models/
    minimax_h3/                Model config, deployment, backend, and native ComfyUI workflow
    z_image/                   Model config, deployment, and backend
    guanlan/                   Model config, deployment, backend, LoRA, and workflow
```

The CPU API does not import inference frameworks. GPU containers initialize their backends at startup. Z-Image loads its weights directly; Guanlan and MiniMax start ComfyUI, whose workflow nodes load the models on demand.

To add a model:

1. Create `image_service/models/<name>/` with `__init__.py`, `config.py`, `backend.py`, and `deployment.py`.
2. Subclass `ImageBackend`. Implement `load(cache_dir: str) -> None` and `generate(prompt: str, width: int, height: int) -> list[str]`. Return Base64 PNGs and import inference frameworks inside the backend methods.
3. Define the model's Modal App and image. Subclass `ModelWorker`, set `cache_dir`, and implement `create_backend()`. Use a unique worker class name, `with_source(image)`, and the shared cache Volume. Export a `ModelDeployment`.
4. Register the deployment in `MODEL_DEPLOYMENTS` in `image_service/catalog.py`.
5. Check the code, deploy, and verify generation.

Edit a model's `config.py` for its settings and `deployment.py` for its dependencies and GPU. The shared API and other models do not need changes.

</details>

<details>
<summary>Weight cache, scaling, and runtime</summary>

The GPU containers mount the `image-model-cache` Volume at `/cache`. Each model stores its weights in `/cache/<model_id>`, outside the container image.

The models share one CPU server with no configured per-container request limit. The server returns each image as soon as its GPU call finishes.

Each model runs at most one GPU container. Requests for that model queue while it generates an image. Other models can generate at the same time.

The API, MiniMax, and Guanlan containers use Python 3.12. Z-Image uses Python 3.13. Local Python runs the deployment CLI.
ComfyUI listens on `127.0.0.1:8188` inside the container. The backend reads PNG files directly, then deletes those files and the completed workflow history before returning the result.

</details>

<details>
<summary>Logs and credentials</summary>

```bash
modal app logs images-api
```

Structured entries have `event: "image_timing"`, a `stage`, and elapsed `seconds`. Generation entries share a `request_id` across the API and GPU container. Startup entries have no request ID.

Logs measure backend loading, cache commit, worker generation, the API's remote call, and response serialization. MOSS also records weight preparation, ComfyUI startup, workflow preparation and queueing, execution, image reading and encoding, and cleanup. Workflow preparation logs contain the actual aligned dimensions.
The API timer stops before the client receives the response. Some stages include others, so their durations overlap.

Store `API_KEY` in the `image-api-auth` Modal Secret. Keep credentials out of Git and rotate exposed keys. CORS currently allows all origins; browser clients should call through a server that holds the key.

</details>

## Upstream projects

[Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · [MOSS-Image weights](https://huggingface.co/Comfy-Org/MOSS-Image) · [Official MOSS template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_moss_image_t2i.json) · [Modal documentation](https://modal.com/docs)
