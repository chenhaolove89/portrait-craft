# 独立 PyTorch GPU Worker

这个可选服务在受控 GPU 主机或 Colab 上运行。桌面端可把指定任务的图像、蒙版、参考图和参数发到该节点。使用前请确认照片授权、节点归属、临时文件策略及上游模型条款。GPU 型号、配额和费用以服务商实际提供为准。

| 入口 | 端口与令牌 | 接口 |
| --- | --- | --- |
| 本目录的 [server.py](server.py)，服务版本 `1.1.0` | 8765，`PORTRAIT_CRAFT_CLOUD_TOKEN` | PyTorch 槽位推理，接受 multipart 或 JSON，支持主动卸载 |
| [后端另带的 GPU Worker](../deploy/gcp-gpu-worker/README.md) | 容器默认 8080，`PORTRAIT_CRAFT_WORKER_TOKEN` | ONNX 等后端能力，使用 JSON，另有整图接口 |

## 安全启动

**务必先配置令牌**。[鉴权实现](server.py)在启动 CLI 前检查令牌，直接加载 ASGI 应用时若令牌缺失或过弱，所有请求均返回 503。使用密码学随机源生成令牌，例如 Python 的 `secrets.token_urlsafe(32)`。仅接受 32 至 128 个大小写英文字母、数字、下划线或连字符，至少 12 个不同字符，拒绝常见占位值和简单重复。下面的 Bash 示例在仓库根目录执行，使用已安装 NVIDIA 容器运行环境的主机，仅映射到主机回环地址。运行前通过密钥管理工具向当前环境提供高强度随机 `PORTRAIT_CRAFT_CLOUD_TOKEN`。

```bash
docker build -f cloud_worker/Dockerfile -t portrait-craft-cloud-worker .
test -n "$PORTRAIT_CRAFT_CLOUD_TOKEN" && docker run --rm --gpus all -p 127.0.0.1:8765:8765 \
  -e PORTRAIT_CRAFT_CLOUD_TOKEN \
  portrait-craft-cloud-worker \
  python -m cloud_worker.server --host 0.0.0.0 --port 8765 --commercial-only
```

连入远端时使用经授权的 HTTPS 代理或 SSH 隧道。桌面引擎本身也常用 8765，同机运行时可把映射改为 `127.0.0.1:8877:8765`，并相应修改访问地址。

安装源码依赖时使用独立 Python 环境。根据 GPU 选择兼容的 PyTorch 构建。[容器](Dockerfile)基于 PyTorch 2.6.0、CUDA 12.4 和 cuDNN 9。

```bash
python -m pip install -r cloud_worker/requirements.txt
python -m cloud_worker.self_check --local
test -n "$PORTRAIT_CRAFT_CLOUD_TOKEN" && python -m cloud_worker.server --host 127.0.0.1 --port 8765 --commercial-only
```

[自检脚本](self_check.py)使用依赖清单中的 `httpx`。`--local` 会探测设备、检查依赖，并用内存 ASGI 和模拟推理验证鉴权、传输等逻辑。真实模型需另测。

## 连接与检查

1. 在 Worker 所在主机向 `GET /v1/health` 发起无凭据请求，预期返回 401。携带正确 Bearer 令牌后检查 `GET /v1/capabilities` 的 `commercial_only`、`gpu`、`slots` 和 `loaded_in_vram`。不要把仅能探活当成模型就绪。
2. 在桌面模型中心设置节点根地址和令牌。本机授权接口为 [`PUT /api/models/personal/cloud`](../backend/src/portrait_craft/api/personal_models.py)，请求字段为 `base_url`、`token`。通过 `GET /api/models/personal/cloud` 查询状态。该配置与后端云算力提供方共享，切换节点前记下旧配置。
3. 用合成图验证实际槽位。首次请求可能下载大文件、消耗 GPU 配额并需要上游授权。下面的 `WORKER_URL` 指向已配置的 HTTPS 地址或本机隧道。自检从环境变量 `PORTRAIT_CRAFT_CLOUD_TOKEN` 取令牌，请仅向受控 HTTPS 地址或本机隧道发起检查。

```bash
python -m cloud_worker.self_check --url "$WORKER_URL" \
  --smoke-slot matte
```

`POST /v1/slots/{slot}` 接收图像请求。multipart 方式使用 `image`，可带 `mask`、`params_json` 和参考图。`POST /v1/unload` 可请求释放已加载模型。没有可用模型或执行器时返回 404。

## 模型与许可筛选

[注册表](model_registry.py)定义 **16 个规格、10 个槽位**。其中 5 个规格标为 `commercial_safe`、6 个为 `conditional_community`、5 个为 `personal_non_commercial`。这份表独立于[桌面三份清单](../THIRD_PARTY_LICENSES.md)。`restore` 和 `face_restore` 需要通过 `custom_runners` 按模型 ID 或槽位提供执行器，缺省从能力列表和请求解析中排除。其余槽位也要检查模型下载权限、运行环境和显存。

- `--commercial-only` 按本表标签筛选，不构成商用许可确认。服务与本地自检按 `--commercial-only` 或 `--no-commercial-only`、`PORTRAIT_CRAFT_COMMERCIAL_ONLY`、旧变量 `CLOUD_WORKER_COMMERCIAL_ONLY` 的顺序取值，未指定或值无效时开启筛选。只有 `0/false/no/off` 关闭筛选。
- `classify_cloud_tier` 按 `vram_total_mb` 判档。T2、T3、T4、T5、T6 的下界依次为 7168、10752、14848、36864、77824，低于 7168 为 T1。T6 标记为常驻模式。每个模型另有最低显存条件。
- [Colab 笔记本](colab_launcher.ipynb)默认检出 `main`、启动本地服务并创建临时 Cloudflare 隧道。仅在专用运行时执行，最后一个代码单元会停止同名旧进程。默认 `COMMERCIAL_ONLY = True`，自检与服务使用同一设置。临时令牌在变量面板读取，不要保存或分享带密钥的笔记本。

本地 `sd-cli` 和权重检查属于另一条流程，可在 `backend` 下运行 `uv run python -m portrait_craft.ai_runtime.personal_doctor --help`。
