# Portrait Craft Commercial Server — 独立部署指南（RTX 5090 / 云端集群）

一套商业纯净镜像同时支持三种运行角色（`PORTRAIT_CRAFT_SERVER_MODE`）：

- **`all-in-one`**（影楼 / 个人自备 **RTX 5090 32GB** 主机）：单容器内跑通 API、多用户 P0 抢占式优先级队列、32GB 显存热驻留推理与 NAS 零拷贝直读。
- **`api`**（云端无 GPU 控制节点）：连接 S3/OSS 对象存储（`PORTRAIT_CRAFT_S3_BUCKET`）与多台 GPU Worker。
- **`worker`**（云端 / 机房 GPU 算力节点）：仅暴露商业合规 `/v1/capabilities` 与 `/v1/slots/{slot}` 二进制槽位接口。

---

## 1. 自备 RTX 5090（Linux / Windows WSL2）快速启动

```bash
# 1. 在仓库根目录构建 CUDA 12.8+ 商业镜像（适配 Blackwell sm_120）
docker build -f deploy/commercial-server/Dockerfile.cuda128 -t portrait-craft-commercial-server:latest .

# （对外闭源交付时，改用 Nuitka 原生编译镜像，容器内无核心 .py 源码）
# docker build -f deploy/commercial-server/Dockerfile.nuitka -t portrait-craft-commercial-server:nuitka .

# 2. 启动 5090 局域网一体机服务
export PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN="replace-with-32-char-studio-secret"
export STUDIO_RAW_HOST_DIR="/mnt/studio_nas/raw"
docker compose -f deploy/commercial-server/docker-compose.5090.yml up -d

# 3. 核验商业合规与服务健康
curl -s http://127.0.0.1:8765/api/edition
curl -s -H "X-Review-Admin-Token: $PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN" http://127.0.0.1:8765/api/system/compliance
```

## 2. 启用 Ed25519 离线商业授权（供断网影楼部署）

```bash
# 内部离线生成密钥对（私钥严禁进入容器或仓库！）
uv --directory backend run python ../scripts/license_keygen.py keygen --out-dir ./private-keys

# 为 5090 客户签发 365 天 / 8 并发席位离线证书（可选加 --gpu-uuid 绑定显卡）
uv --directory backend run python ../scripts/license_keygen.py issue \
  --private-key-file ./private-keys/vendor_ed25519.priv \
  --license-id LIC-2026-STUDIO-001 \
  --customer "Demo Studio" \
  --seats 8 \
  --days 365 \
  --out ./deploy/commercial-server/license/license.lic
```

启动容器时设置 `PORTRAIT_CRAFT_LICENSE_REQUIRED=1` 与 `PORTRAIT_CRAFT_LICENSE_PUBLIC_KEY=<公钥>` 即可强制开启离线验签与并发席位限制。
