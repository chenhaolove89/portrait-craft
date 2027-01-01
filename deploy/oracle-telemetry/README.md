# Oracle Cloud 遥测接收端

[桌面端](../../backend/src/portrait_craft/core/telemetry.py)默认 `off`，关闭时不记录、解析 DNS、探活或发送队列。只有用户启用“匿名导出统计”后才采集，缺少写入令牌时仅本地排队。地址和令牌都不会自动开启遥测。

## 协议与升级

[接收端](../../scripts/oracle_telemetry_receiver.py)与客户端、发布脚本共用[校验规则](../../backend/src/portrait_craft/core/telemetry_contract.py)。v2 只收 `application/json`，请求为仅含 `events` 数组的对象。每批 1 至 16 条，最多 4096 字节，每条最多 512 字节，嵌套深度最多三层。拒绝重复键、未知字段、转义文本、压缩、分块编码和 multipart。客户端当前每次发送一条。

| 必填字段 | 允许值 |
| --- | --- |
| `schema_version`、`event_type` | 整数 2、固定值 `export_completed` |
| `event_id` | 本次导出随机生成的 UUIDv4，32 位小写十六进制，重复返回 409 |
| `created_at` | Unix 秒整数，过去 24 小时至未来 5 分钟 |
| `format`、`bit_depth` | `jpg/png/webp/tiff`，整数 8 或 16 |
| `duration_ms` | 空值或 0 至 86,400,000 的有限数，最多一位小数 |
| `manual_edits` | 布尔值，记录是否使用修复、加深减淡或液化笔触 |

客户端跳过儿童柔护预设。遥测不接收图片、文件名、哈希、路径、EXIF、人脸、配方、用户标识或自由文本。保留本机模式名 `anonymous_recipe` 兼容现有设置。旧 `training_flywheel` 设置回到关闭。新队列 `telemetry_queue_v2` 不读取旧图片队列，旧数据留在原处，须单独按授权范围和保留政策处理。

**上线顺序**。先核对域名、代理、写入密钥和旧数据，再部署服务端，最后发布新版桌面。v2 拒绝旧版图片和表单，旧服务也不接收 v2 JSON。现有实例先备份环境文件、反代配置和数据库，按 [env.example](env.example) 迁移到双令牌配置，移除旧单令牌、监听主机和大包参数。旧版站点或通配符冲突会停止自动配置，需手工审阅并迁移到[新站点配置](Caddyfile.example)。新版使用独立 SQLite 库，不改动旧样本。回滚时停用入口，保留 v2 库并恢复受控配置，避免重新开放旧图片接口。

## 安装与入口

默认地址为 `https://telemetry.fuckclaude.online`。公开 DNS 指向 Cloudflare，外部探活无法证明源站归属。管理员应在 Cloudflare 和 OCI 控制台核对回源、证书、日志与防火墙。自建实例使用自己控制的域名，并相应修改客户端。不要向未授权地址提交令牌。

在 Ubuntu 22.04 或 24.04 的仓库根目录执行。先用 `lsblk -f` 和 `df -h` 检查持久卷的挂载和余量。默认目录为 `/data/portrait-craft-flywheel`，已存在时必须专供 `pctelemetry` 使用。安装脚本以 root 身份安装依赖、独立虚拟环境和 [systemd 服务](portrait-craft-telemetry.service)。

```bash
sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
  --mode caddy --domain telemetry.fuckclaude.online --skip-firewall
```

- **Caddy** 仅向外开放 TCP 80 和 443。示例保留主机防火墙，需自行配置主机和 OCI 入口规则。去掉 `--skip-firewall` 后脚本将尝试放行这两个端口。脚本用 `caddy adapt` 核对现有站点及导入项，备份已有主文件，写独立片段，校验候选配置后只追加一行导入。冲突时停止，重复执行不重复导入。应用只信任来自本机代理覆写的 `X-Real-IP`，忽略外部转发链。若前面还有 CDN，来源按直接对端分组，另在边缘配置真实来源限流和配额。
- **Cloudflare Tunnel** 将模式改为 `--mode tunnel`，不修改 Caddy 或防火墙。隧道路由到 `http://localhost:8900`，保留公网 Host，设 `ORACLE_TELEMETRY_TRUST_LOCAL_PROXY=0`。此时本机隧道共用来源限额。单独配置边缘请求头与正文超时、路径、大小、速率和日志策略。
- 两种模式均不得对外开放内部端口。接收端只接受配置的 Host，拒绝 Origin 和查询串。关闭 Uvicorn 访问日志，Caddy 站点丢弃访问日志。外部代理、CDN 和系统现有日志需管理员另行核实与清理。systemd 限制内存 512 MiB、并发任务和日志突发，宿主机另设 journald 容量与保留时间。

## 鉴权与配额

首次安装在 `/etc/portrait-craft-telemetry/env` 生成两个独立随机令牌，root 所有，权限 0600。重装保留已校验的环境文件，使用简单的 `KEY=value` 行，不执行文件内容。令牌限 32 至 128 个字母、数字、连字符或下划线，至少 12 个不同字符，拒绝明显占位值或重复串。缺失、过弱或相同则生产入口拒绝启动。未鉴权请求返回 401，角色错误返回 403。

| 接口 | INGEST | ADMIN |
| --- | --- | --- |
| `GET /v1/telemetry/health` | 精简探活 | 存储状态和计数 |
| `POST /v1/telemetry/ingest` | 仅追加 | 403 |
| `GET /v1/telemetry/stats` | 403 | 汇总计数 |

安装结束自动核对 401、200、403、200 四项结果。可用 `sudo systemctl status portrait-craft-telemetry` 检查状态。管理密钥只留在受控服务端，管理路由建议额外配置边缘访问控制。打包写入密钥可被提取，不作为客户端身份凭证。轮换后旧客户端需更新。

- 单进程服务每个来源上限为 10 次/10 秒和 30 次/分钟，全局为 100 次/10 秒和 600 次/分钟。来源只用进程随机密钥散列，在内存中做短期计数。请求必须提供唯一的 Content-Length，流式读取最多 5 秒，并发上限 48。
- 每 UTC 日最多接收 20,000 条。数据库 `export_events_v2.sqlite3` 的默认 256 MiB 预算中一半预留给回滚日志，其余用 SQLite 页数限制。另保留 5 GiB 磁盘空间，空间不足返回 507。每小时清除超过 30 天的事件并复用空页。多实例部署前需集中限流和配额管理。
- 桌面队列最多 100 条，10.2 秒内最多发送 2 次，60.5 秒内最多 8 次。429 参考 Retry-After，507 退避 30 分钟。过期、无效或过大的事件丢弃。关闭遥测后也可清空新版队列。

## 桌面配置和发布

本机授权接口见[路由定义](../../backend/src/portrait_craft/api/telemetry_routes.py)。[Windows 发布工作流](../../.github/workflows/release.yml)使用 Actions Secret `PORTRAIT_CRAFT_TELEMETRY_KEY`，只能提供 INGEST 令牌。Repository Variable `PORTRAIT_CRAFT_TELEMETRY_URL` 可覆盖域名，省略时使用共享默认地址。[Windows](../../scripts/build_offline_installer.ps1)和 [macOS](../../scripts/build_offline_installer_macos.sh)打包脚本使用同一[生成器](../../scripts/prepare_telemetry_defaults.py)，无密钥时不生成配置，旧配置残留会阻止打包。独立 Mac 工作流未注入该密钥。

运行时可用同名环境变量配置。只接受公网 HTTPS 域名根地址及默认端口，拒绝 IP、用户信息、路径、查询串、片段和重定向。发送时检查全部 DNS 结果，连接已核准的地址并按原始域名验证 TLS。更换目标不会自动携带其他域名的内置令牌。
