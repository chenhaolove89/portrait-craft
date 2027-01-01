# 在 Google Cloud 上运行可选 GPU 服务

[后端 GPU 服务](../../backend/src/portrait_craft/api/cloud_worker.py)使用 `create_cloud_worker_app` 启动，与[独立 PyTorch Worker](../../cloud_worker/README.md)的入口、令牌名、推理实现和传输格式有区别。启用前请核对照片授权、成本、服务区域和数据保留设置。以下为仓库提供的部署方法，尚未核实实际云端部署和 GPU 推理结果。

## Cloud Run GPU

准备 [Google Cloud CLI](https://cloud.google.com/sdk/docs/install)、已登录的账号、已启用结算的项目，以及区域内的 L4 配额和所需 IAM 权限。脚本会创建或使用 Artifact Registry 仓库、上传构建上下文、构建镜像并部署或更新同名服务。在干净的工作副本根目录运行。先核对上传文件，排除照片、令牌和本地模型缓存。

```bash
export PROJECT_ID="your-project-id"
export REGION="us-central1"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com --project="$PROJECT_ID"
gcloud meta list-files-for-upload
bash deploy/gcp-gpu-worker/deploy_cloud_run_gpu.sh
```

[脚本](deploy_cloud_run_gpu.sh)默认使用 `portrait-craft` 镜像仓库和 `portrait-craft-gpu` 服务名，分配一张 L4、4 vCPU 和 16 GiB 内存，最少 0 个实例、最多 1 个，并发 2，超时 300 秒。实例可缩至零，构建、镜像存储、网络及运行中的资源仍可能收费。

**访问边界**。脚本传入 `--allow-unauthenticated`，允许请求到达应用。应用用 `PORTRAIT_CRAFT_WORKER_TOKEN` 校验 Bearer 令牌。若未预设该变量，脚本使用 Python 生成随机值。它将令牌设置为服务环境变量并打印在终端中。请限制日志与配置访问，避免在共享会话中执行，泄漏后及时轮换。

[Dockerfile](Dockerfile)使用 CUDA 运行时、Python 3.12 和 ONNX Runtime GPU，默认端口 8080，模型根目录为 `/var/cache/portrait-craft/models`。镜像复制后端源码和内置模型，没有自动安装所有推荐权重。请另行准备有权使用的文件，检查实例重建后是否仍可读取。

## 已有 GPU 虚拟机与 SSH 转发

在虚拟机的仓库根目录构建容器。先安全设置 `PORTRAIT_CRAFT_WORKER_TOKEN`。只在虚拟机回环地址发布端口。

```bash
docker build -f deploy/gcp-gpu-worker/Dockerfile -t portrait-craft-gpu-worker .
docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -e PORTRAIT_CRAFT_WORKER_TOKEN \
  portrait-craft-gpu-worker
```

在电脑端建立隧道，替换实例名、区域和项目。保持该会话运行。

```bash
gcloud compute ssh your-instance --project=your-project-id --zone=us-central1-a -- -N -L 127.0.0.1:8443:127.0.0.1:8080
```

## 接入桌面与验收

1. 在桌面云算力设置中填入 Cloud Run 的 HTTPS 根地址或隧道的 `http://127.0.0.1:8443`，使用与服务端相同的令牌。不要把密钥拼入 URL。[配置接口](../../backend/src/portrait_craft/api/app.py)为 `GET /api/system/cloud-compute`、`PUT /api/system/cloud-compute` 和 `POST /api/system/cloud-compute/test`，仅供本机授权调用。
2. 检查 `GET /v1/health` 和 `GET /v1/capabilities`。应用未配置令牌返回 503，请求令牌缺失或错误返回 401。查看报告的 GPU、已安装模型和许可筛选结果。
3. 用获授权的测试图验证目标功能。协议 `2.0` 的 `POST /v1/slots/{slot}` 接受 JSON 和 Base64 图像，另有 `POST /v1/inspect-faces`、`POST /v1/retouch`、`POST /v1/color-grade`。未安装权重时对应请求可能返回 503。
4. `PORTRAIT_CRAFT_COMMERCIAL_ONLY` 默认值为 `1`，会筛选模型，显式请求受限权重可能返回 403。筛选不改变[主仓版本或内置文件](../../THIRD_PARTY_LICENSES.md)。请另行核实许可。
5. [客户端配置](../../backend/src/portrait_craft/compute/cloud_provider.py)可把令牌保存在用户模型目录的 `cloud_compute_config.json`。保护本机文件权限并排除敏感备份。停用远端后确认配置状态，按需清除令牌和云端资源。
