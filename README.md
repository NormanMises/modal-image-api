# Modal image API

[English](README.md) · [简体中文](README.zh-CN.md)

This API runs five image models on [Modal](https://modal.com/) and accepts OpenAI Images requests.
Each model has its own GPU container and inference dependencies. All models share one API and one weight cache Volume.

## Supported models

| API model ID | Model | Runtime |
| --- | --- | --- |
| `z-image-turbo` | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Native PyTorch |
| `minimax-h3-image` | [MiniMax H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Native ComfyUI workflow |
| `kook-moss-guanlan` | [KOOK Guanlan](https://www.modelscope.cn/models/KookYan/Kook_Moss_SFT_guanlan) | ComfyUI, MOSS-Image-SFT + Guanlan LoRA |
| `kook-h3-chenxing` | [KOOK Chenxing](https://www.modelscope.cn/models/KookYan/KOOK-Minimax-H3-image-chenxing) | ComfyUI, MiniMax H3-Image + Chenxing LoRA |
| `white-moss` | [WHITE MOSS E140 EMA](https://krea2.whitebay.click/white-moss-sft.html) | ComfyUI, MOSS-Image full-backbone SFT (no LoRA) |

All five models use L40S GPUs. WhiteMoss and Guanlan use the requested aspect ratio with a fixed 1536 px long edge. The other models receive the requested dimensions directly.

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
    "size": "1088x1920",
    "n": 1
  }'
```

Read the PNG from `data[0].b64_json`. Use the `x-request-id` response header to find the generation in the logs.

<details>
<summary>Request fields, responses, and errors</summary>

| Field | Required | Behavior |
| --- | --- | --- |
| `model` | Yes | Use an ID returned by `/v1/models`. |
| `prompt` | Yes | A non-empty text prompt. |
| `size` | No | Positive integer dimensions in `WIDTHxHEIGHT` format. Defaults to `1024x1024`. |
| `n` | No | Image count, an integer from 1 to 10. Defaults to 1. |

Images are generated sequentially and returned together as Base64 PNGs in `data`.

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

client = OpenAI(api_key=os.environ["API_KEY"], base_url=os.environ["BASE_URL"], timeout=1200.0, max_retries=0)
result = client.images.generate(
    model="kook-moss-guanlan",
    prompt="a red ceramic cup on a wooden table, natural daylight",
    size="1024x1024",
)
Path("image.png").write_bytes(base64.b64decode(result.data[0].b64_json))
```


</details>

## Model settings

Each model defines its own sampler settings. Clients supply `model`, `prompt`, and optionally `size`.

<details>
<summary>MOSS Guanlan weights and workflow settings</summary>

Guanlan uses a hand-written API graph based on the native nodes in the official MOSS template. Custom nodes are disabled. See [config.py](image_service/models/kook_moss_guanlan/config.py) for pinned weights and ComfyUI.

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
| Negative prompt | [Shared MOSS negative prompt](image_service/models/moss_config.py) |
| Seed | Random for each request |
| Generation dimensions | Long edge 1536 px. Scale the short edge proportionally and round to the nearest multiple of 16 (minimum 16). Square requests produce 1536×1536. |

BF16 in the filenames describes the weights. ComfyUI chooses runtime precision through its default policy; the text encoder currently runs in FP16.
[workflow.py](image_service/models/kook_moss_guanlan/workflow.py) fixes the sampling settings and connects LoRA and SLG.

</details>

<details>
<summary>WhiteMoss weights and workflow settings</summary>

WhiteMoss is a full-backbone SFT of MOSS-Image (140 epochs, EMA 0.999 weights). It reuses the official `image_moss_image_t2i` template without a LoRA. The diffusion weights were uploaded to the shared Volume manually; the text encoder and VAE come from the pinned `Comfy-Org/MOSS-Image` repo. ComfyUI, the template, and the model files use the revisions in [config.py](image_service/models/white_moss/config.py).

| Setting | Value |
| --- | --- |
| Base model | `WHITEMOSS140EMA.safetensors` (uploaded to Volume) |
| Text encoder | `qwen3.5_9b_bf16.safetensors` |
| VAE | `flux2-vae_small.safetensors` |
| LoRA | None; the model is a merged full fine-tune |
| Steps | `25` |
| CFG | `3.0` |
| Sampler / scheduler | `er_sde` / `simple` |
| Skip-layer guidance | Enabled, layer `22`, range `0` to `0.5` |
| Prompt enhancement | Disabled. The original prompt goes to text encoding. |
| Negative prompt | [Shared MOSS negative prompt](image_service/models/moss_config.py) |
| Seed | Random for each request |
| Generation dimensions | Long edge 1536 px. Scale the short edge proportionally and round to the nearest multiple of 16 (minimum 16). Square requests produce 1536×1536. |

Unlike the official checkpoint, WhiteMoss stores Q, K, and V projections as separate tensors; ComfyUI detects this layout through its `fused_qkv` check. Workflow wiring is in [workflow.py](image_service/models/white_moss/workflow.py).

</details>

<details>
<summary>MiniMax H3-Image and Chenxing settings</summary>

MiniMax uses an INT8 diffusion model, an INT8 Qwen3-VL 32B text encoder, and an FP16 VAE. Each request uses a random seed and runs 6 Euler steps with the `simple` scheduler and CFG `1.0`.

Both H3 workflows pass the raw prompt directly to the conditioning node and skip the Qwen3.5-9B enhancer download. [Weights](image_service/models/minimax_h3_image/config.py) · [Workflow](image_service/models/minimax_h3_image/workflow.py)

`kook-h3-chenxing` uses INT8 on L40S. It adds the Chenxing LoRA at strength `0.8`, loaded directly from ModelScope and SHA256 verified. Its supplied workflow uses 6 LCM steps, `sgm_uniform`, and CFG `1.0`; the custom JPEG output node is replaced with native `SaveImage`. See [config.py](image_service/models/kook_h3_chenxing/config.py).

</details>

<details>
<summary>Z-Image-Turbo settings</summary>

Z-Image uses its native PyTorch inference code, with BF16 weights, 8 steps, guidance `0.0`, and `_native_flash` attention by default. Compilation is disabled.
See [config.py](image_service/models/z_image_turbo/config.py) and [backend.py](image_service/models/z_image_turbo/backend.py).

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
    minimax_h3_image/                Model config, deployment, backend, and native ComfyUI workflow
    z_image_turbo/                   Model config, deployment, and backend
    kook_moss_guanlan/                   Model config, deployment, backend, LoRA, and workflow
    kook_h3_chenxing/          MiniMax H3 + Chenxing LoRA from ModelScope
    white_moss/                 Model config, deployment, backend, and native ComfyUI workflow
```

The CPU API does not import inference frameworks. GPU containers initialize their backends at startup. Z-Image loads its weights directly; the other four models start ComfyUI, whose workflow nodes load the models on demand.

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

The models share one CPU server with no configured per-container request limit. The server returns all requested images together. Check image_complete for per-image progress and api_handler for completed and n.

The HTTP server uses the default scale-down window and a 300-second exit grace period. The client example allows 1200 seconds for cold starts, queueing and generation, and disables automatic retries to avoid duplicate jobs. Retry cold-start 503 responses with backoff.

Each model runs at most one GPU container. Requests for that model queue while it generates an image. Other models can generate at the same time.

The API, MiniMax, Guanlan, Chenxing, and WhiteMoss containers use Python 3.12. Z-Image uses Python 3.13. Local Python runs the deployment CLI.
ComfyUI listens on `127.0.0.1:8188` inside the container. The backend reads PNG files directly, then deletes those files and the completed workflow history before returning the result.

</details>

<details>
<summary>Logs and credentials</summary>

```bash
modal app logs images-api
```

Structured entries have `event: "image_timing"`, a `stage`, and elapsed `seconds`. Generation entries share a `request_id` across the API and GPU container. Startup entries have no request ID.

Logs measure backend loading, cache commit, worker generation, the API's remote call, and response serialization. MOSS also records weight preparation, ComfyUI startup, workflow preparation and queueing, execution, image reading and encoding, and cleanup. Workflow preparation logs contain the dimensions passed to ComfyUI.
The API timer stops before the client receives the response. Some stages include others, so their durations overlap.

Store `API_KEY` in the `image-api-auth` Modal Secret. Keep credentials out of Git and rotate exposed keys. CORS currently allows all origins; browser clients should call through a server that holds the key.

</details>

## Upstream projects

[Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · [MOSS-Image weights](https://huggingface.co/Comfy-Org/MOSS-Image) · [Official MOSS template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_moss_image_t2i.json) · [Modal documentation](https://modal.com/docs)
