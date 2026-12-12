# Modal 图像生成 API

[English](README.md) · [简体中文](README.zh-CN.md)

这个 API 在 [Modal](https://modal.com/) 上运行五个图像模型，兼容 OpenAI Images 接口。
每个模型使用独立的 GPU 容器和推理依赖，共用一个 API 和一个权重缓存 Volume。

## 支持的模型

| API 模型 ID | 模型 | 运行方式 |
| --- | --- | --- |
| `z-image-turbo` | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | 原生 PyTorch |
| `minimax-h3-image` | [MiniMax H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | ComfyUI 原生工作流 |
| `kook-moss-guanlan` | [KOOK 观澜](https://www.modelscope.cn/models/KookYan/Kook_Moss_SFT_guanlan) | ComfyUI，MOSS-Image-SFT + 观澜 LoRA |
| `kook-h3-chenxing` | [KOOK 尘星](https://www.modelscope.cn/models/KookYan/KOOK-Minimax-H3-image-chenxing) | ComfyUI，MiniMax H3-Image + 尘星 LoRA |
| `white-moss` | [WHITE MOSS E140 EMA](https://krea2.whitebay.click/white-moss-sft.html) | ComfyUI，MOSS-Image 全参数 SFT，无 LoRA |

五个模型都使用 L40S。WhiteMoss 和观澜按请求比例生成，长边固定为 1536 像素，其他模型直接使用请求宽高。

## 部署

使用 Python 3.12，并准备有 GPU 使用权限的 Modal 账号。在仓库根目录执行以下步骤。

1. 安装依赖并登录 Modal。

   ```bash
   pip install -r requirements.txt
   modal token new
   ```

2. 创建 API 鉴权 Secret。

   ```bash
   modal secret create image-api-auth API_KEY=replace-with-a-long-random-secret
   ```

   客户端用这里的 `API_KEY` 作为 Bearer token，它与 Modal 登录 token 无关。不要把真实密钥提交到 Git 或写进浏览器端代码。

3. 部署服务。

   ```bash
   modal deploy images_app.py
   ```

共享 HTTP 入口空闲时会缩到零。冷启动期间如果收到 HTTP 503，请逐次延长间隔后重试。
GPU 容器首次启动时下载对应模型的权重，后续容器复用缓存。

## 查看当前 API 端点

在部署所用的 Modal 工作区中运行：

```bash
modal server info images-api/images_http
```

复制输出中的 Server URL，在末尾加上 `/v1`，即可作为 OpenAI 兼容客户端的 `base_url`。部署日志中也会显示这个 Server URL。

如果 CLI 提示 `No such command 'server'`，可通过 uv 运行支持该命令的版本：

```bash
uvx --from modal==1.6.4 modal server info images-api/images_http
```

## 生成图片

设置部署地址和密钥。

```bash
# 将示例域名替换为部署时 Modal 输出的域名。
export BASE_URL="https://your-server.example/v1"
export API_KEY="your-api-key"
```

通过 `GET /v1/models` 获取可用模型。

```bash
curl "$BASE_URL/models" -H "Authorization: Bearer $API_KEY"
```

通过 `POST /v1/images/generations` 生成图片。修改 `model` 即可切换模型。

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

从 `data[0].b64_json` 读取图片。生成成功后，可以用响应头里的 `x-request-id` 查找这次请求的日志。

<details>
<summary>请求字段、返回值和错误格式</summary>

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `model` | 是 | 使用 `/v1/models` 返回的模型 ID。 |
| `prompt` | 是 | 非空文本提示词。 |
| `size` | 否 | `WIDTHxHEIGHT`，宽高为正整数，默认 `1024x1024`。 |
| `n` | 否 | 图片数量，取 1～10 的整数，默认 1。 |

图片逐张生成，全部完成后通过 `data` 数组一次返回，每项包含一张 Base64 PNG。

```json
{
  "created": 1790000000,
  "data": [{"b64_json": "<base64-encoded PNG>"}]
}
```

错误使用 OpenAI 格式。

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

输入错误返回 HTTP 400，鉴权失败返回 401，服务端错误返回 500。

</details>

<details>
<summary>使用 OpenAI Python 客户端并保存图片</summary>

`requirements.txt` 已包含客户端依赖。示例使用上面设置的环境变量。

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

## 模型设置

各模型分别设置采样参数。客户端传入 `model` 和 `prompt`，也可以通过 `size` 指定尺寸。

<details>
<summary>MOSS 观澜的权重和工作流参数</summary>

观澜在 ComfyUI 中运行，禁用自定义节点。服务参考官方 `image_moss_image_t2i.json` 手写原生 API 节点图，固定下表中的采样参数。
ComfyUI 和模型文件的固定版本见 [config.py](image_service/models/kook_moss_guanlan/config.py)。

| 设置 | 当前值 |
| --- | --- |
| 底模 | `moss_image_sft_bf16.safetensors` |
| 文本编码器 | `qwen3.5_9b_bf16.safetensors` |
| VAE | `flux2-vae_small.safetensors` |
| 观澜 LoRA | 原生 `LoraLoaderModelOnly` 节点，强度 `1.0`，下载后校验 SHA256 |
| 采样步数 | `25` |
| CFG | `3.0` |
| 采样器 / 调度器 | `er_sde` / `simple` |
| 跳层引导 | 开启，第 `22` 层，范围 `0` 至 `0.5` |
| 提示词增强 | 关闭，原始提示词直接进入文本编码 |
| 负面提示词 | `worst quality, bad anatomy, watermark, jpeg artifact` |
| 种子 | 每次请求随机生成 |
| 生成尺寸 | 长边固定为 1536 像素，短边按比例缩放后取最近的 16 倍数，最小为 16。方图生成 1536×1536。 |

文件名中的 BF16 指权重格式。运行精度由 ComfyUI 默认策略决定，文本编码器当前以 FP16 运行。
节点接线见 [workflow.py](image_service/models/kook_moss_guanlan/workflow.py)。采样器直接使用配置好的 LoRA 和 SLG 分支。

</details>

<details>
<summary>WhiteMoss 的权重和工作流参数</summary>

WhiteMoss 是 MOSS-Image 的全参数 SFT 模型（140 轮，EMA 0.999 权重），复用官方 `image_moss_image_t2i` 模板且不加载 LoRA。扩散主体权重已手动上传到共享 Volume，文本编码器和 VAE 从固定的 `Comfy-Org/MOSS-Image` 仓库下载。ComfyUI、模板和模型文件的固定版本见 [config.py](image_service/models/white_moss/config.py)。

| 设置 | 当前值 |
| --- | --- |
| 底模 | `WHITEMOSS140EMA.safetensors`（上传到 Volume） |
| 文本编码器 | `qwen3.5_9b_bf16.safetensors` |
| VAE | `flux2-vae_small.safetensors` |
| LoRA | 无；模型为合并后的全参数微调 |
| 采样步数 | `25` |
| CFG | `3.0` |
| 采样器 / 调度器 | `er_sde` / `simple` |
| 跳层引导 | 开启，第 `22` 层，范围 `0` 至 `0.5` |
| 提示词增强 | 关闭，原始提示词直接进入文本编码 |
| 负面提示词 | `worst quality, bad anatomy, watermark, jpeg artifact` |
| 种子 | 每次请求随机生成 |
| 生成尺寸 | 长边固定为 1536 像素，短边按比例缩放后取最近的 16 倍数，最小为 16。方图生成 1536×1536。 |

与官方底模不同，WhiteMoss 将 Q、K、V 投影分开存储，ComfyUI 通过 `fused_qkv` 检测自动适配。节点接线见 [workflow.py](image_service/models/white_moss/workflow.py)。

</details>

<details>
<summary>MiniMax H3-Image 和尘星参数</summary>

MiniMax 使用 INT8 扩散模型、INT8 Qwen3-VL 32B 文本编码器和 FP16 VAE。每次请求使用随机种子，以 Euler 采样 6 步，调度器为 `simple`，CFG 为 `1.0`。

两个 H3 工作流都将原始提示词直接传给条件编码节点，无需下载 Qwen3.5-9B 增强模型。[权重版本](image_service/models/minimax_h3_image/config.py) · [工作流实现](image_service/models/minimax_h3_image/workflow.py)

`kook-h3-chenxing` 在 L40S 上使用 INT8 扩散模型，加载尘星 LoRA，强度 `0.8`，容器启动时从 ModelScope 直接下载并校验 SHA256。按提供的工作流使用 6 步 LCM、`sgm_uniform` 调度器和 CFG `1.0`；自研 JPEG 输出节点替换为原生 `SaveImage`。见 [config.py](image_service/models/kook_h3_chenxing/config.py)。

</details>

<details>
<summary>Z-Image-Turbo 参数</summary>

Z-Image 使用原生 PyTorch 推理代码，权重精度为 BF16，采样 8 步，guidance 为 `0.0`，默认 attention 为 `_native_flash`，关闭编译。
参数见 [config.py](image_service/models/z_image_turbo/config.py) 和 [backend.py](image_service/models/z_image_turbo/backend.py)。

</details>

## 开发与运行

<details>
<summary>项目结构和新增模型</summary>

```text
images_app.py                  部署入口，组合 CPU API 和模型 App
image_service/
  api.py                       HTTP 校验、鉴权和响应
  contracts.py                 ImageBackend 接口和模型元数据
  registry.py                  模型元数据和生成函数注册表
  deployment.py                公共 ModelWorker 生命周期和 Modal 调用
  catalog.py                   启用的模型清单
  config.py                    公共服务名称和缓存路径
  storage.py                   共享权重 Volume
  encoding.py                  PNG / Base64 编码
  timing.py                    请求 ID 和分阶段计时日志
  comfy.py                     内部 ComfyUI 进程和工作流执行
  models/
    minimax_h3_image/                模型配置、部署、推理后端和 ComfyUI 原生工作流
    z_image_turbo/                   模型配置、部署和推理后端
    kook_moss_guanlan/                   模型配置、部署、推理后端、LoRA 和工作流
    kook_h3_chenxing/          MiniMax H3 与从 ModelScope 下载的尘星 LoRA
```

CPU API 不导入推理框架，GPU 容器在启动时初始化后端。Z-Image 直接加载权重，其余四个模型先启动 ComfyUI，再由工作流节点按需加载模型。

新增模型的步骤：

1. 创建 `image_service/models/<name>/`，添加 `__init__.py`、`config.py`、`backend.py` 和 `deployment.py`。
2. 后端继承 `ImageBackend`，实现 `load(cache_dir: str) -> None` 和 `generate(prompt: str, width: int, height: int) -> list[str]`。生成结果为 Base64 PNG，推理框架在后端方法内导入。
3. 定义模型的 Modal App 和镜像。容器继承 `ModelWorker`，设置 `cache_dir` 并实现 `create_backend()`。使用唯一的容器类名、`with_source(image)` 和共享缓存 Volume，导出 `ModelDeployment`。
4. 在 `image_service/catalog.py` 的 `MODEL_DEPLOYMENTS` 中注册。
5. 检查代码，部署并验证出图。

模型参数改对应的 `config.py`，依赖和 GPU 改对应的 `deployment.py`，无需修改公共 API 或其他模型。

</details>

<details>
<summary>权重缓存、并行和运行环境</summary>

GPU 容器将 `image-model-cache` Volume 挂载到 `/cache`。各模型把权重存放在 `/cache/<model_id>`，构建镜像时无需打包权重。

五个模型共用一个 CPU 入口，入口未设置单容器并发请求数上限。入口在所有图片生成后统一返回。多图请求按 `image_complete` 的 `index` 查看进度，`api_handler` 记录请求数量 `n` 和完成数量 `completed`。

HTTP 服务使用 Modal 默认的缩容窗口，退出宽限期为 300 秒。客户端读取超时应覆盖冷启动、排队和所有图片的生成时间。示例设为 1200 秒并关闭自动重试，避免重复提交。遇到冷启动 503 时再退避重试。

每个模型最多运行一个 GPU 容器。生成期间，发给同一模型的请求排队，其他模型可以同时生成。

API、MiniMax 和观澜的容器使用 Python 3.12，Z-Image 使用 Python 3.13。本地 Python 用于运行部署命令。
ComfyUI 在容器内监听 `127.0.0.1:8188`。后端直接读取 PNG 文件，并在返回结果前删除生成文件和该工作流的执行历史。

</details>

<details>
<summary>日志和密钥管理</summary>

```bash
modal app logs images-api
```

分阶段日志包含 `event: "image_timing"`、阶段名 `stage` 和耗时 `seconds`。生成日志通过 `request_id` 关联 API 与 GPU 容器，容器启动日志没有请求 ID。

日志记录后端加载、缓存提交、容器内生成、API 远程调用和响应序列化的耗时。MOSS 还记录权重准备、ComfyUI 启动、工作流准备与排队、执行、图片读取编码和清理耗时。工作流准备日志记录实际传给 ComfyUI 的宽高。
API 计时在响应传给客户端前结束。部分阶段的耗时已包含在其他阶段内，直接相加会重复计算。

将 `API_KEY` 保存在 `image-api-auth` Modal Secret 中，不要将凭据提交到 Git，泄露后及时轮换。当前 CORS 允许所有来源，浏览器客户端应通过持有密钥的服务端调用。

</details>

## 上游项目

[Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · [MOSS-Image 权重](https://huggingface.co/Comfy-Org/MOSS-Image) · [MOSS 官方模板](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_moss_image_t2i.json) · [Modal 文档](https://modal.com/docs)
