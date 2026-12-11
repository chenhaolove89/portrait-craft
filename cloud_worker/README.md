# Portrait-Craft Cloud GPU Slot Worker

独立的云端重型 PyTorch 推理服务（不打包进桌面端，保持本地客户端轻量）。  
将 **Google AI Ultra 自带的 Colab 高阶 GPU（G4 RTX PRO 6000 96GB / A100 80GB / A100 40GB / L4 24GB / H100）** 或自租云卡（AutoDL / RunPod / Vast.ai）无缝接入本地桌面端（如 RTX 2080 8GB）。

## 1. 架构特点
- **本地无损保留**：16-bit RAW 解码、3-Band CIE-LAB 锁毛孔融合、低频光照比值场融合、ArcFace 防换脸门禁与 PSD 多层导出全部留在本地主机。
- **Slot 级二进制卸载**：`POST /v1/slots/{slot}` 直接通过 `multipart/form-data` 传输无损 PNG / 16-bit Alpha 掩码与深度图，不走低效 Base64，且纯内存推理不落盘。
- **自动显存档位识别**：`GET /v1/capabilities` 自动识别云端显存并激活：
  - `16–35 GB`（Colab L4 24G）→ **`T4 Ultra (24G Cloud)`**
  - `36–75 GB`（Colab A100 40G / L40S 48G / A6000 48G）→ **`T5 Cloud Studio`**
  - `>= 76 GB`（**Colab G4 RTX PRO 6000 96G Blackwell** / A100 80G / H100 80G）→ **`T6 Cloud Flagship`（零换出多模型热驻留）**
- **双轨复用（协议隔离）**：加上 `--commercial-only`（或 `CLOUD_WORKER_COMMERCIAL_ONLY=1`）即可只开放 🟢 **Apache-2.0 / MIT** 商用合规模型（如 `SeedVR2-7B FP16`、`Qwen-Image-Edit-2511 BF16`、`MoGe-3 ViT-g`、`DA3MONO-LARGE`、`BiRefNet-HR-Matting`）。

## 2. 快速启动方式

### 方式 A：Google AI Ultra · Google Colab 一键启动（推荐）
1. 将本目录中的 `colab_launcher.ipynb` 上传到 [Google Colab](https://colab.research.google.com/)。
2. 在菜单栏选择 `Runtime -> Change runtime type`：
   - 日常省额度：`L4 (24GB)`（~1.5 CCU/h）
   - 无损满血推荐：**`G4 (RTX PRO 6000 Blackwell 96GB)`**（~9 CCU/h，单卡即可热驻留全套重型模型）或 `A100 (40GB / 80GB)`
3. 依次运行 3 个单元格，把打印出来的 `PORTRAIT_CRAFT_CLOUD_URL` 与 `PORTRAIT_CRAFT_CLOUD_TOKEN` 填入本地桌面端：
   ```bash
   curl -X PUT http://127.0.0.1:8000/api/models/personal/cloud \
     -H "Content-Type: application/json" \
     -d '{"base_url":"https://xxxx.trycloudflare.com","token":"<生成的Token>"}'
   ```

### 方式 B：Docker / RunPod / AutoDL / 自建 Linux GPU 服务器
```bash
docker build -f cloud_worker/Dockerfile -t portrait-craft-cloud-worker .
docker run --gpus all -p 8765:8765 \
  -e PORTRAIT_CRAFT_CLOUD_TOKEN="replace-with-32-byte-secret" \
  -e CLOUD_WORKER_COMMERCIAL_ONLY="0" \
  portrait-craft-cloud-worker
```

## 3. 一键自检与本机权重校验工具

### 云端 Worker 自检（Colab 或远端隧道）
```bash
# 在 Colab / GPU 容器内校验显卡档位、依赖包、Bearer 鉴权与多图上传环回
python -m cloud_worker.self_check --local

# 在本机电脑测试已启动的 Colab Cloudflare Tunnel 连通性与指定槽位延迟
python -m cloud_worker.self_check \
  --url https://xxxx.trycloudflare.com \
  --token "<生成的Token>" \
  --smoke-slot matte
```

### 本机 RTX 2080 / `sd-cli` GGUF 权重与 ArcFace 门禁体检
```bash
cd backend
uv run python -m portrait_craft.ai_runtime.personal_doctor \
  --runtime-dir /path/to/sdcpp \
  --weights-dir /path/to/gguf-weights \
  --verify-sha256
```
