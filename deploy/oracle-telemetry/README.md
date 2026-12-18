# 甲骨文云（Oracle Cloud）遥测与训练飞轮接收端部署指南

本目录提供 [oracle_telemetry_receiver.py](../../scripts/oracle_telemetry_receiver.py) 的生产级一键部署方案，适用于甲骨文云 Always Free 的 **Ubuntu 22.04 / 24.04（ARM64 Ampere A1 或 AMD EPYC）** 实例。

---

## 架构概览

```text
Portrait Craft 桌面端 (HTTPS + 只写 Ingest Bearer Token)
        │
        ▼
  Caddy 自动 HTTPS / Cloudflare Tunnel  （TLS 终止 + 40MB 请求体上限 + 路径白名单）
        │  仅转发 /v1/telemetry/* 至 127.0.0.1:8900
        ▼
  portrait-craft-telemetry.service      （systemd 沙箱进程 · 512MB 内存上限）
        │  双密钥隔离 + 磁盘水位 507 保护 + 单 IP 限流 + SHA-256 原图去重
        ▼
  /data/portrait-craft-flywheel         （建议挂载甲骨文 200GB 免费块存储卷）
```

### 已内置的生产级防护
- **读写权限隔离**：
  - `ORACLE_TELEMETRY_INGEST_TOKEN`（客户端只写密钥）：仅允许 `POST /v1/telemetry/ingest` 上传样本，以及精简版 `GET /v1/telemetry/health` 探活（**不返回**库存样本数或磁盘信息）；访问 `GET /v1/telemetry/stats` 直接返回 `403`。
  - `ORACLE_TELEMETRY_ADMIN_TOKEN`（运维管理员密钥，仅保留在你自己手里）：可查看完整健康状态、样本数、近 24 小时入库量与磁盘水位。
- **磁盘低水位熔断（HTTP 507）**：当存储盘剩余空间低于 `ORACLE_TELEMETRY_MIN_FREE_GB`（默认 `5` GiB）时自动拒绝写入，防止把甲骨文系统盘打爆导致宕机。
- **体积与频次保护**：单文件上限 `25 MiB`、单次打包上传上限 `35 MiB`（`ORACLE_TELEMETRY_MAX_BUNDLE_MB`）、单 IP 滑动窗口限流默认 `60 次/分钟`（`ORACLE_TELEMETRY_RATE_LIMIT_PER_MIN`）。
- **隐私二次兜底**：服务端强制拦截 `child_safe` 及 `anonymous_recipe` 模式下的任何图片附件；同一原图多次导出按 `SHA-256` 自动去重存入 `sources/<sha256>.webp`。

---

## 一、推荐前置：挂载独立数据盘（可选）

如果给甲骨文实例附加了免费的块存储卷（如 `/dev/sdb`，100–200 GB），建议挂载到 `/data`：

```bash
# 仅首次全新空盘需要格式化（请先用 lsblk 确认盘符！）
sudo mkfs.ext4 /dev/sdb
sudo mkdir -p /data
sudo mount /dev/sdb /data
# 写入 /etc/fstab 实现开机自动挂载（nofail 防止未挂盘阻塞启动）
UUID=$(sudo blkid -s UUID -o value /dev/sdb)
echo "UUID=${UUID} /data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab
```

若直接使用系统盘，跳过此步即可（脚本默认使用 `/data/portrait-craft-flywheel`）。

---

## 二、一键安装上线（二选一）

先在甲骨文服务器上拉取仓库（或仅拷贝 `scripts/oracle_telemetry_receiver.py` 与 `deploy/oracle-telemetry/`）：

```bash
git clone --depth 1 -b beta https://github.com/chenhaolove89/portrait-craft.git
cd portrait-craft
```

### 方案 A：独立域名 + Caddy 全自动 HTTPS（最直接）

1. 在你的 DNS 服务商（如 Cloudflare）添加一条 `A` 记录：`telemetry.你的域名.com` → 甲骨文公网 IP（建议先关闭橙色云朵代理让 Caddy 完成首签，或直接使用方案 B）。
2. 在 **Oracle Cloud 控制台 → 网络 → VCN → 子网 → 安全列表 → 入站规则** 放行：
   - 源 CIDR：`0.0.0.0/0`，协议：`TCP`，目标端口：`80` 和 `443`。
3. 在甲骨文服务器上运行一键安装脚本（脚本会自动处理甲骨文 Ubuntu 默认 `iptables` 的 80/443 放行规则）：

```bash
sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
  --mode caddy \
  --domain telemetry.你的域名.com \
  --storage-dir /data/portrait-craft-flywheel
```

### 方案 B：Cloudflare Tunnel（免开甲骨文公网入站端口 + 白嫖 WAF）

不需要在甲骨文 VCN 或 `iptables` 开放 80/443 端口，服务器零公网暴露：

1. 运行安装脚本（`--mode tunnel`）：
   ```bash
   sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
     --mode tunnel \
     --storage-dir /data/portrait-craft-flywheel
   ```
2. 在 Cloudflare Zero Trust 控制台创建一个 Tunnel，在甲骨文机器上安装并启动 `cloudflared` 服务。
3. 在 Tunnel 的 **Public Hostname** 添加路由：
   - 域名：`telemetry.你的域名.com`
   - Service：`HTTP` → `127.0.0.1:8900`

> 如通过 Cloudflare 代理传输样本，请确保域名所在套餐单次请求体上限满足需求（Cloudflare 免费版默认支持 100 MB，完全足够 35 MB 飞轮样本）。

---

## 三、查看密钥与日常运维

安装脚本会自动在 `/etc/portrait-craft-telemetry/env`（权限 `0640`）中生成独立的 **客户端只写密钥** 与 **管理员密钥**：

```bash
# 查看生成的双密钥
sudo grep -E '^ORACLE_TELEMETRY_(INGEST|ADMIN)_TOKEN=' /etc/portrait-craft-telemetry/env

# 查看服务运行状态与日志
sudo systemctl status portrait-craft-telemetry
sudo journalctl -u portrait-craft-telemetry -f

# 查看实时入库统计与磁盘水位（仅管理员密钥可调用）
sudo bash -c 'source /etc/portrait-craft-telemetry/env && \
  curl -sS -H "Authorization: Bearer $ORACLE_TELEMETRY_ADMIN_TOKEN" \
  http://127.0.0.1:8900/v1/telemetry/stats | python3 -m json.tool'
```

### 轮换客户端密钥
如果以后需要更换发给桌面端的只写密钥：
1. 编辑 `/etc/portrait-craft-telemetry/env`，更新 `ORACLE_TELEMETRY_INGEST_TOKEN`；
2. 执行 `sudo systemctl restart portrait-craft-telemetry`；
3. 同步更新下一版发包配置即可（不影响管理员密钥与历史数据）。

---

## 四、将甲骨文地址接入发布流水线与桌面端默认配置

### 1. GitHub Actions 自动发布注入（开源仓库零明文密钥）
仓库的 [release.yml](../../.github/workflows/release.yml) 与离线打包脚本（[build_offline_installer.ps1](../../scripts/build_offline_installer.ps1)、[build_offline_installer_macos.sh](../../scripts/build_offline_installer_macos.sh)、[prepare_telemetry_defaults.py](../../scripts/prepare_telemetry_defaults.py)）已接入自动注入：

- 在 GitHub 仓库 **Settings → Secrets and variables → Actions** 中配置：
  - **Repository Secret**：`PORTRAIT_CRAFT_TELEMETRY_KEY` = 甲骨文服务器的 `ORACLE_TELEMETRY_INGEST_TOKEN`（**仅放只写密钥，绝不放 `ADMIN_TOKEN`**）
  - **Repository Variable（可选）**：`PORTRAIT_CRAFT_TELEMETRY_URL`（未配置时默认指向 `https://telemetry.fuckclaude.online`）
- 发包构建期间会自动生成已 `.gitignore` 的 `backend/src/portrait_craft/core/telemetry_defaults.json`，通过 [portrait_craft_sidecar.spec](../../backend/portrait_craft_sidecar.spec) 打入独立 sidecar 二进制，并在 `--self-test` 阶段脱敏校验 `telemetry_configured: true`，构建后立即清理源码目录中的临时文件。
- 开发者直接克隆源码在本地运行且未配置 `PORTRAIT_CRAFT_TELEMETRY_KEY` 时，遥测会静默保持未配置/关闭状态，不影响任何正常功能。

### 2. 客户端内置读取优先级与限流/退避对齐
桌面端后端 [telemetry.py](../../backend/src/portrait_craft/core/telemetry.py) 通过 `resolve_builtin_telemetry_defaults()` 按以下优先级读取：

1. **环境变量**：`PORTRAIT_CRAFT_TELEMETRY_URL` 与 `PORTRAIT_CRAFT_TELEMETRY_KEY`
2. **发包内置文件**（已被 `.gitignore` 忽略）：`backend/src/portrait_craft/core/telemetry_defaults.json`
3. **默认官方端点**：当配置了只写密钥而未覆写 URL 时，默认指向 `https://telemetry.fuckclaude.online`

**客户端已对齐的发送节流与熔断退避策略：**
- **单飞串行排空**：批量导出时仅落盘本地队列，后台最多运行 1 个串行上传协程，绝不阻塞导出流程。
- **双滑窗节流**：严格控制在 **≤ 2 次 / 10 秒** 且 **≤ 8 次 / 分钟**（留出余量对齐 Cloudflare 边缘 `3 次 / 10 秒` 与服务端 `10 次 / 分钟`）。
- **体积守卫**：发送前校验单包 ≤ `35 MiB`（超限或服务端返回 `413` 时安全跳过，避免永久堵死后续队列）。
- **优雅退避**：遇 `429` 尊重 `Retry-After`（无响应头时按 15s 起指数退避）；遇 `507`（服务端剩余空间不足）自动冷静 30 分钟后再尝试，原队列样本完整保留不丢失。

> **安全提醒**：发包配置中**务必只填写 `ORACLE_TELEMETRY_INGEST_TOKEN`**，切勿把 `ORACLE_TELEMETRY_ADMIN_TOKEN` 打包进客户端。

---

## 五、将收集到的样本用于模型微调

收集足够样本后，可将 `/data/portrait-craft-flywheel` 同步至训练机，直接使用仓库配套脚本 [finetune_from_oracle_flywheel.py](../../scripts/finetune_from_oracle_flywheel.py) 读取去重原图与 512×512 `(before, after)` ROI 对照块。
