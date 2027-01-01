# Microsoft Store 桌面版

截至 2027-01-01，[PR #51](https://github.com/chenhaolove89/portrait-craft/pull/51) 已合入 Windows x64 个人版的 [Tauri 配置](../apps/desktop/src-tauri/tauri.store.conf.json)与 [MSIX 打包脚本](../scripts/package_windows_store.py)。**尚未绑定 Partner Center 产品身份、运行 Windows App Certification Kit（WACK）或上架**。本地预览包只供检查。公开下载仍使用 [GitHub Releases](../README.md)。

商店分发和 [Windows EXE / MSI 发布流程](../.github/workflows/release.yml)保持独立。通过 Microsoft Store 分发的 MSIX 由商店签名，店外 EXE 和 MSI 仍需独立的代码签名。

## 构建

在独立、干净的工作树中从仓库根目录执行。需要 Python 3.12、uv、Go、Node.js、Rust MSVC、Visual Studio C++ 构建工具和带 x64 MakeAppx 的 Windows SDK。预先确认没有给本次构建注入遥测配置或本地开发地址。

```powershell
$ErrorActionPreference = 'Stop'
$env:UV_FROZEN = '1'
$env:UV_PYTHON = '3.12'
$env:CARGO_TARGET_DIR = Join-Path $PWD 'apps/desktop/src-tauri/target'
$env:Path = "$(Split-Path -Parent (Get-Command node.exe).Source);$env:Path"
pwsh -NoProfile -File scripts/build_offline_installer.ps1 -SidecarOnly -GpuBackend cuda
if ($LASTEXITCODE) { throw '后端构建失败' }

Push-Location apps/desktop
try {
  npm.cmd ci --ignore-scripts
  if ($LASTEXITCODE) { throw '前端依赖安装失败' }
  node node_modules/typescript/bin/tsc --noEmit
  if ($LASTEXITCODE) { throw '类型检查失败' }
  node node_modules/@tauri-apps/cli/tauri.js build --ci --no-bundle --config src-tauri/tauri.store.conf.json -- --locked
  if ($LASTEXITCODE) { throw '商店版桌面程序构建失败' }
} finally {
  Pop-Location
}

$python = 'backend/.venv/Scripts/python.exe'
& $python -m unittest discover -s scripts -p test_package_windows_store.py
if ($LASTEXITCODE) { throw '打包测试失败' }
& $python scripts/package_windows_store.py --preview --version 1.0.0.0 --out .runtime/store-check
```

商店配置同时设置 Vite 构建模式、Rust 功能和独立的 Tauri 标识。它关闭独立安装包的更新入口，优先使用本机 8766 端口，端口占用时自动协商。如果同时运行 MCP HTTP 服务，可为后者指定其他端口。商店与独立版使用各自的应用数据目录。商店程序只从同目录启动随包程序，退出时清理自己启动的进程树。

## 核对包身份

`PREVIEW` 只用于本地检查，不能上传。打包脚本不签名、不安装、不上传。它会调用 MakeAppx 校验清单，核对内容清单、块映射文件列表与源文件哈希，输出 MSIX 和同名 JSON。输出已存在时，请选择新目录或新版本。

在 Partner Center 预留产品名称，选择 MSIX 原生应用。从产品标识页逐项复制以下四个字段到仓库外的 UTF-8 JSON 文件。不要放入证件、密码、令牌、私钥或其他账号资料。

| JSON 字段 | 取值 |
| --- | --- |
| Name | Package/Identity/Name |
| Publisher | Package/Identity/Publisher，保留完整 CN 值 |
| PublisherDisplayName | Package/Properties/PublisherDisplayName |
| DisplayName | 已预留且与商店条目一致的产品显示名称 |

设置 `$identityFile` 和 `$storeVersion` 后执行。版本取四段整数，首段大于零，各段不超过 65535，末段由商店保留，填 0。保持后续提交的版本递增。示例中的 `1.0.0.0` 仅供预览，应用内部在 `9dbab24` 仍使用 `0.4.2-beta.2`。

```powershell
& $python scripts/package_windows_store.py --identity-file $identityFile --version $storeVersion --out .runtime/store-submission
```

脚本只能检查字段格式和明显的临时值。人工复核产品身份、显示名称、发布者、目标市场和待发版本。提交前在隔离设备上测试安装、冷启动、项目导入、预览、导出、协议激活、更新和卸载，并跑 Windows App Certification Kit。检查原生运行库与 WebView2 依赖、模型和第三方再分发许可、隐私政策公网地址、评级、商店截图及受限能力理由。

## 微软文档

- [开发者注册](https://learn.microsoft.com/zh-cn/windows/apps/publish/partner-center/open-a-developer-account)
- [MSIX 包要求](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/app-package-requirements)
- [代码签名方式](https://learn.microsoft.com/zh-cn/windows/apps/package-and-deploy/code-signing-options)
- [隐私政策要求](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/enter-app-properties)
- [商店图片规格](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msix/screenshots-and-images)
- [Microsoft Store 政策](https://learn.microsoft.com/en-us/windows/apps/publish/store-policies)
