# Oracle Cloud 遥测接收端部署

[接收端](../../scripts/oracle_telemetry_receiver.py)是可选的 FastAPI 服务。[安装脚本](install_oracle_telemetry.sh)面向 Ubuntu 22.04 / 24.04，使用独立虚拟环境、systemd 和本机回环端口。下文按 `9dbab24` 的代码与默认参数编写。未核实生产端点、云账号配额、费用或线上配置。

## 先确认数据范围

[客户端](../../backend/src/portrait_craft/core/telemetry.py)的默认模式是 `off`。提供服务器地址或打包写入密钥不会自动开启数据上传。

| 模式 | 数据 |
| --- | --- |
| `off` | 关闭遥测。 |
| `anonymous_recipe` | 提交配方和元数据，接收端忽略图片附件。 |
| `training_flywheel` | 视设置可包含缩小的 WebP 参考图和最多 4 组 512 × 512 的修前、修后 PNG 裁片。客户端限制儿童相关样本，接收端也忽略 `child_safe` 配方的图片附件。 |

启用训练数据上传前，确认照片授权、用途、可访问人员、保留期限和删除流程。检测和模式标记无法替代授权。受限照片请保持关闭。不要将生产样本或密钥提交到仓库、工单或公开日志。

## 准备实例

在希望存放项目的目录执行以下命令，拉取公开主分支。若需复现本页对应版本，请先确认提交号。

```bash
git clone --depth 1 --branch main https://github.com/chenhaolove89/portrait-craft.git
cd portrait-craft
git rev-parse HEAD
lsblk -f
df -h
```

默认存储位置为 `/data/portrait-craft-flywheel`。若使用独立数据卷，安装前先核对挂载点、重启后的自动挂载和剩余空间，避免将样本写到系统盘。安装脚本以 root 身份安装软件、创建 `pctelemetry` 用户和服务，源码放在 `/opt/portrait-craft-telemetry`。已有代理或防火墙配置时先备份并阅读脚本。

## 选择一种 HTTPS 入口

**独立域名和 Caddy**。将示例域名替换为自己的 DNS 记录，按部署策略放行入站 TCP 80 和 443。若主 Caddyfile 没有相应导入规则，安装脚本会重写入口文件。使用已有站点时先核对冲突。可传 `--skip-firewall` 由运维人员自行配置本机防火墙。

```bash
sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
  --mode caddy --domain telemetry.example.com \
  --storage-dir /data/portrait-craft-flywheel
```

脚本生成的配置对应 [Caddy 示例](Caddyfile.example)，请求体限制为 40 MB，只转发下表中的三个路径。服务默认监听 `127.0.0.1:8900`。

**Cloudflare Tunnel**。若希望通过出站隧道接入，使用以下命令安装接收端，再单独配置并启动 `cloudflared`，将自己的 HTTPS 主机名路由到 `http://127.0.0.1:8900`。隧道的请求上限、访问规则和路径限制需另外配置。请勿直接开放 8900 端口。

```bash
sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
  --mode tunnel --storage-dir /data/portrait-craft-flywheel
```

## 鉴权与日常检查

首次安装生成 `/etc/portrait-craft-telemetry/env`，属主为 `root:pctelemetry`，权限为 `0640`。重装时保留已有配置。对照[环境变量示例](env.example)核实实际值。直接运行脚本且没有配置任何令牌时，接收端会警告并允许匿名访问。**不要将未配置令牌的服务上线。**

| 接口 | `ORACLE_TELEMETRY_INGEST_TOKEN` | `ORACLE_TELEMETRY_ADMIN_TOKEN` |
| --- | --- | --- |
| `GET /v1/telemetry/health` | 精简状态 | 含磁盘与库存信息 |
| `POST /v1/telemetry/ingest` | 可写 | 可写 |
| `GET /v1/telemetry/stats` | 403 | 可读 |

在启用双令牌时，未带凭据的探活请求应返回 401。安装结束核对自检结果，按下列方式检查服务和统计。管理员令牌仅保留在服务端或受控运维环境中。

```bash
sudo systemctl status portrait-craft-telemetry
sudo journalctl -u portrait-craft-telemetry -n 50
sudo bash -c 'source /etc/portrait-craft-telemetry/env && curl -fsS -H "Authorization: Bearer $ORACLE_TELEMETRY_ADMIN_TOKEN" http://127.0.0.1:8900/v1/telemetry/stats | python3 -m json.tool'
```

更换端口后需相应更新探活地址与代理。轮换写入密钥时，修改受保护的环境文件，重启 `portrait-craft-telemetry`，同步更新客户端配置。使用旧密钥的客户端将失去上传权限。

- 默认磁盘余量阈值 5 GiB，低于阈值时拒绝入库并返回 507。元数据上限 1 MiB、单文件上限 25 MiB、单包默认上限 35 MiB。接收端默认每个 IP 每分钟最多 60 个请求。部署时分别检查代理和应用的限流设置。
- [systemd 示例](portrait-craft-telemetry.service)内存上限 512M。接收端将索引存入 `telemetry_catalog.sqlite3`，用实际上传的 `source_ref.webp` 内容计算 SHA-256，按 `sources/<sha256>.webp` 去重。它保存的是参考图，不能代替原片备份。
- 客户端队列最多 100 包。发送窗口为 10.2 秒最多 2 次、60.5 秒最多 8 次。遇到 429 时参考 `Retry-After` 退避，遇到 507 后等待 30 分钟。超大包和 413 响应需检查并处理，队列不保证永久保留。

## 桌面配置和发布

本机授权接口为 `GET /api/settings/telemetry` 和 `PUT /api/settings/telemetry`，另有 `POST /api/settings/telemetry/test` 和 `POST /api/settings/telemetry/flush`。见[路由定义](../../backend/src/portrait_craft/api/telemetry_routes.py)。

[Windows 发布工作流](../../.github/workflows/release.yml)从 Actions Secret 读取 `PORTRAIT_CRAFT_TELEMETRY_KEY`，只允许使用写入令牌。请显式配置 Repository Variable `PORTRAIT_CRAFT_TELEMETRY_URL` 为受控的公网 HTTPS 根地址。当前工作流、[默认配置生成器](../../scripts/prepare_telemetry_defaults.py)和客户端包含硬编码回退域名，发包前请核实地址归属。密钥一旦进入安装包就可能被提取，切勿使用管理员密钥。

[Windows](../../scripts/build_offline_installer.ps1)和 [macOS](../../scripts/build_offline_installer_macos.sh)打包脚本在收到密钥时可生成临时 `telemetry_defaults.json`，由 [PyInstaller](../../backend/portrait_craft_sidecar.spec)收集。独立 Mac 工作流没有声明与 Windows 相同的注入步骤。运行时优先读取显式环境设置，缺失项再检查内置配置。打包后核对临时文件清理和脱敏自检结果。

[离线微调脚本](../../scripts/finetune_from_oracle_flywheel.py)可读取已授权样本。使用独立工作目录并显式指定仓外 `--output-dir`，避免覆盖仓内模型。接收服务不会自动发布新权重。[配对皮肤模型实验](../../docs/skin-model/README.md)目前暂停。
