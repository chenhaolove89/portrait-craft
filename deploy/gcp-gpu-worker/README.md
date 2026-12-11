# 可选：自带 Google Cloud GPU 算力部署指南（BYO Cloud GPU）

> **完全可选**：Portrait Craft 默认 100% 本地运行（RTX 2080 8GB 等独显在「严格串行」模式下即可独立运行全部 AI 模型，零云端依赖、零隐私外泄）。  
> 仅当你希望在批量修图或外出轻薄本使用时接入**自己名下的私有 Google Cloud GPU**，才需要本指南。

---

## 方案一（推荐）：Google Cloud Run GPU（NVIDIA L4 24GB，闲置自动缩容 0 费用）

Cloud Run GPU 支持按秒计费，不修图时实例自动缩容到 `0`（不产生 GPU 费用），且自动提供 HTTPS 证书。

### 1. 前置准备
- 已安装 [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) 并登录：`gcloud auth login`
- 启用 API：
  ```bash
  gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
  ```

### 2. 一键构建并部署到你的 GCP 项目
在仓库根目录运行：
```bash
chmod +x deploy/gcp-gpu-worker/deploy_cloud_run_gpu.sh
PROJECT_ID="你的GCP项目ID" REGION="us-central1" ./deploy/gcp-gpu-worker/deploy_cloud_run_gpu.sh
```

脚本完成后会打印你的私有 `https://portrait-craft-gpu-xxxx.a.run.app` 地址与随机生成的 32 字节 `Bearer Token`。

### 3. 在桌面端接入
1. 打开 Portrait Craft 桌面端 → **AI 模型中心** → **可选：自带云算力（Google Cloud GPU）**。
2. 节点类型选择 **Google Cloud Run (L4)**，粘贴 HTTPS 地址与 Bearer Token。
3. 点击 **测试连通性**，看到远端 `NVIDIA L4 · 24.0 GB` 后即可按需开启；平时在家用本机 RTX 2080 时直接关闭开关即可回到 100% 本地推理。

---

## 方案二：Google Compute Engine GPU 虚拟机 + SSH 隧道（更私密，不暴露公网端口）

如果你已有带 T4 / L4 / A100 的 GCE 实例：

1. 在虚拟机上启动 Worker（仅监听本机 `127.0.0.1:8080`）：
   ```bash
   PORTRAIT_CRAFT_WORKER_TOKEN="替换为你的高强度随机密钥" \
     uv run uvicorn portrait_craft.api.cloud_worker:create_cloud_worker_app \
     --factory --host 127.0.0.1 --port 8080
   ```
2. 在你的本地电脑建立 SSH 端口转发：
   ```bash
   gcloud compute ssh 你的虚拟机名称 --zone=us-central1-a -- -N -L 8443:127.0.0.1:8080
   ```
3. 在 Portrait Craft 桌面端选择 **GCE SSH 隧道**，填入 `http://127.0.0.1:8443` 与密钥即可安全通信。

---

## 安全、商用合规与隐私说明
- **默认严格商用合规（`PORTRAIT_CRAFT_COMMERCIAL_ONLY=1`）**：镜像与一键部署脚本默认仅允许加载与执行 🟢 宽松商用协议（MIT / Apache-2.0 / BSD-2-Clause）模型，任何非商/限制协议权重请求会被 Worker 以 `HTTP 403` 拦截。
- **双轨共享云端槽位协议（v2.0）**：
  - `GET /v1/capabilities`：回报远端 GPU 型号、显存、自动映射云档位（`ultra (24gb_plus)` / `cloud_studio (T5)` / `cloud_flagship (T6)`）、商用合规审计与已安装模型列表。
  - `POST /v1/slots/{slot}`：支持按槽位远端卸载（`matte`、`depth`、`relight`、`human_parsing`、`scene_parsing`、`face_detector`、`demographics`、`inpaint`、`restore`、`interactive_seg`、`culling_iq` 等），全内存处理不落盘保存照片。
- 仅支持 `https://` 远程地址或 `http://127.0.0.1` / `http://localhost`（用于 SSH 隧道），自动拦截云元数据内网地址（如 `169.254.169.254`、`metadata.google.internal`）防止 SSRF。
- Bearer Token 仅保存在本机 `models_dir/cloud_compute_config.json`（POSIX `0600` 权限），不会在 API 返回中回显明文。
- 你的照片只会发送给你自己部署的私有节点，Portrait Craft 官方不运营任何中转服务器。
