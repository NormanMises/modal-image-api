# Repository Guidelines

## 项目结构

- `images_app.py`：唯一部署入口，组合模型 App 与轻量 CPU API。
- `image_service/api.py`：OpenAI Images 兼容 HTTP 接口、鉴权、参数校验、错误和响应。
- `image_service/contracts.py`：模型元数据与 `ImageBackend` 抽象接口：`load(cache_dir)`、`generate(prompt, width, height)`。
- `image_service/registry.py`：元数据和生成函数统一注册；API 不依赖 Modal 或具体模型。
- `image_service/deployment.py`：`ModelWorker` 公共容器基类、Modal 组合、代码打包和远程调用适配。
- `image_service/catalog.py`：唯一的启用模型清单。
- `image_service/config.py`：App 名称、共享鉴权 Secret 等通用服务配置。
- `image_service/encoding.py`：PNG / Base64 序列化。
- `image_service/comfy.py`：容器内 ComfyUI 服务和原生工作流执行，返回图片后清理输出和执行历史。
- `image_service/storage.py`：唯一共享权重 Volume `image-model-cache`，挂载到 `/cache`，各模型使用 `/cache/<model_id>`。
- `image_service/models/<name>/`：每个模型独立的 `config.py`、`deployment.py` 和 `backend.py`。观澜另有 LoRA 下载模块和官方工作流接线模块。

新增模型只需新增模型目录并在 catalog 中注册，不改 API 或其他模型。模型配置放在对应
`config.py`；镜像依赖、GPU 和容器生命周期放在对应 `deployment.py`。所有模型共用 storage 中的 Volume，不单独创建模型 Volume。
后端继承 `ImageBackend` 并实现相同签名的 load 和 generate；容器继承 `ModelWorker`，只设置 cache_dir 并实现 create_backend。
所有后端均由公共容器启动钩子初始化，ComfyUI 后端由原生工作流节点按需加载权重；禁止在包初始化或部署导入期间
加载 torch、diffusers 等推理依赖。`__init__.py` 保持轻量。

## 构建、调试与部署

- Windows 使用 `deep` conda/mamba 环境；Mac 使用仓库内 `.venv`。
- Mac 命令：`.venv/bin/python` 和 `.venv/bin/modal`。
- 语法检查：`.venv/bin/python -m compileall -q images_app.py image_service`
- 部署：`.venv/bin/modal deploy images_app.py`
- 每次修改代码后，完成本地验证，提交并推送到 Git 远端，再部署到 Modal 并验证线上结果。
- 保持 App `images-api`、HTTP Server `images_http` 稳定。模型目录、变量和容器类以模型 ID 为准，分别使用 snake_case 和 PascalCase。
- 每个模型设置 `max_containers=1`，每个 GPU 容器一次处理一个生成请求。同一模型的请求排队，不同模型可并行。
- 共享 HTTP Server 使用 Modal 默认缩容窗口，退出宽限期为 300 秒。模型容器运行参数使用 Modal 和依赖库默认值，不额外覆盖 memory、timeout、scaledown_window、分词并行或下载性能参数。仅配置模型镜像、GPU、容器数量上限、缓存挂载及必要的 HF_HOME。

## API 与 Secret

- `GET /v1/models`；`POST /v1/images/generations`。
- 客户端使用 `Authorization: Bearer <API_KEY>`；密钥放在 Modal Secret `image-api-auth`。
- `model` 必填，取值来自 catalog 注册的模型，具体列表由 `/v1/models` 返回。
- `prompt` 必填；`size` 默认 `1024x1024`，宽高为正整数。
- 观澜和 WhiteMoss 共用尺寸计算逻辑，长边固定为 1536 像素，短边按比例缩放并对齐到最近的 16 倍数，最小为 16。
- `n` 默认为 1，接受 1～10 的整数。逐张生成，一次返回全部 Base64 PNG。
- OpenAI 标准错误格式；400 `invalid_request_error`，401 `authentication_error`，500 `server_error`。

## 实现与验证

- 代码保持简洁高效易懂，直接按内部接口约定调用，不添加推测性的兜底、重复检查或备用路径。
- 保留外部输入校验、鉴权和下载权重的完整性校验。
- 改动后执行语法检查；涉及 API 时验证鉴权、错误和模型分发。
- 涉及模型时验证加载、采样和尺寸处理；涉及部署时实际部署并做小尺寸线上验证。
- 临时测试、对比、测量脚本和中间输出用完即删除，不提交；文档不保留已删除脚本的引用。
- 不提交 `.env`、HF token、Modal token 或密钥。
- 观澜使用固定版本 ComfyUI 和按官方 image_moss_image_t2i.json 手写的原生 API 节点图，固定采样参数，禁用自定义节点。底模使用 BF16，两个 MOSS 模型共用手写节点图和 Qwen3.5-9B INT8 ConvRot 编码器，VAE 使用 flux2-vae，原生 LoraLoaderModelOnly 加载观澜 LoRA（强度 1）。两个模型均使用 25 步、er_sde/simple，WhiteMoss 使用 CFG 3.5，观澜使用 CFG 3.0 并开启 SLG（单流层索引 22，范围 0～0.5），WhiteMoss 关闭 SLG，两个模型均关闭提示词增强；负面词不含 nsfw。
