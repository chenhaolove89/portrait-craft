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

## 四、将甲骨文地址内置到 Portrait Craft 桌面端

桌面端后端 [telemetry.py](../../backend/src/portrait_craft/core/telemetry.py) 会通过 `resolve_builtin_telemetry_defaults()` 按以下优先级自动读取官方默认接收端（普通用户无需填写任何服务器地址）：

1. **环境变量**：`PORTRAIT_CRAFT_TELEMETRY_URL` 与 `PORTRAIT_CRAFT_TELEMETRY_KEY`
2. **发包内置文件**（已被 `.gitignore` 忽略，防止误提交密钥）：
   `backend/src/portrait_craft/core/telemetry_defaults.json`
   ```json
   {
     "endpoint_url": "https://telemetry.你的域名.com",
     "api_key": "<填写 ORACLE_TELEMETRY_INGEST_TOKEN，切勿填 ADMIN_TOKEN>"
   }
   ```
3. **模块常量兜底**：`DEFAULT_TELEMETRY_ENDPOINT_URL` / `DEFAULT_TELEMETRY_API_KEY`

> **安全提醒**：发包配置中**务必只填写 `ORACLE_TELEMETRY_INGEST_TOKEN`**，切勿把 `ORACLE_TELEMETRY_ADMIN_TOKEN` 打包进客户端。

---

## 五、将收集到的样本用于模型微调

收集足够样本后，可将 `/data/portrait-craft-flywheel` 同步至训练机，直接使用仓库配套脚本 [finetune_from_oracle_flywheel.py](../../scripts/finetune_from_oracle_flywheel.py) 读取去重原图与 512×512 `(before, after)` ROI 对照块。
