[English](README.md) | [简体中文](README.zh-CN.md) | 日本語

# Portrait Craft

[![Release](https://img.shields.io/github/v/release/chenhaolove89/portrait-craft)](https://github.com/chenhaolove89/portrait-craft/releases/latest)
[![CI](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Portrait Craft は、Windows、Apple シリコン搭載 Mac、Android 向けの**ローカル処理を基本とする非破壊のポートレート編集ソフト**です。連写した写真を見比べ、人物ごとにレタッチして、別のフォルダーに一括で書き出せます。Android 単体でも、負荷の高い処理を PC に任せても使えます。定型作業は [CLI と MCP](#エンジンと自動化) で自動化できます。

[公式ダウンロード](https://chenhaolove89.github.io/portrait-craft/ja/#download) · [GitHub リリース](https://github.com/chenhaolove89/portrait-craft/releases) · [サポート](SUPPORT.md#日本語) · [開発への参加](CONTRIBUTING.md#日本語)

[![Portrait Craft の肌の質感を紹介する映像より、窓辺のポートレート](website/public/assets/window-light.jpg)](website/public/videos/promo-trueskin.mp4)

*[紹介映像](website/public/videos/promo-trueskin.mp4)の一場面です。映像内の字幕は中国語です。* 写真の仕上げに役立ったら、GitHub でスターを付けていただけるとうれしいです。

## ダウンロードとインストール

公式サイトと README は英語、簡体字中国語、日本語に対応しています。**以下のデスクトップ版と Android 版の画面は現在、主に簡体字中国語です。** クライアントの翻訳は進行中です。

| 配布版（2027-01-01 時点） | Windows x64 | Apple シリコン搭載 Mac | Android arm64 |
| --- | --- | --- | --- |
| [安定版 v0.4.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1) | NSIS EXE または MSI | Personal DMG、macOS 14.0 以降 | APK |
| [ベータ版 v0.4.2-beta.2](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.2) | NSIS EXE | 下記の別配布版 | APK |
| [Mac Metal プレビュー版 b7b9d2e4](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-metal-0.4.2-beta.2-b7b9d2e4) | — | Preview DMG、macOS 14.5 以降 | — |

- **Windows** — エンジンと Go ブリッジが同梱されています。どちらか一方をダウンロードし、実際のファイル名で `Get-FileHash .\installer.exe -Algorithm SHA256` を実行します。同じリリースの `SHA256SUMS.txt` と照合してからインストールしてください。
- **Mac** — [安定版](https://github.com/chenhaolove89/portrait-craft/blob/mac-stable-0.4.1/docs/apple-silicon-gpu.md)は `SHA256SUMS_macOS.txt` で照合します。人物調整スライダーのプレビューを試す場合は、**同じ Metal リリース**から DMG と `SHA256SUMS.txt` を取得し、同じフォルダーで `shasum -a 256 -c SHA256SUMS.txt` を実行します。アプリを「アプリケーション」にドラッグしてください。どちらもアドホック署名のみで、Developer ID 署名と Apple の公証はありません。出所が不明な場合やハッシュが一致しない場合は中止してください。[Mac 版の検証記録（中国語）](docs/apple-silicon-gpu.md)
- **Android** — バージョン番号付きの `arm64-v8a.apk` を取得し、SHA-256 を照合してからインストールします。もう一つの APK は同じ版の固定名リンクです。端末間で連携する場合は両方を更新してください。ベータ版はプロジェクトをバックアップしてから写真のコピーでお試しください。

[変更履歴](CHANGELOG.md)には開発中の変更も含まれます。`main` と配布版は異なる場合があります。[Microsoft Store 用パッケージ](docs/windows-store.md)は準備中です。

## 撮影から納品まで

| 工程 | できること |
| --- | --- |
| 整理 | ファイルやフォルダーを読み込み、RAW を関連付け、連写をグループ化。鮮明さや目つぶりを確認し、顔を比較して評価や編集履歴を保存します。 |
| 編集 | rawpy/LibRaw で現像し、プリセット、レシピ、ブラシ、領域マスクで肌、光、衣服、背景を調整します。`child_safe` は輪郭補正と美肌補正を制限します。 |
| 確認 | 原本、プレビュー、レンダリング結果を比較できます。スライダー操作中の表示は近似なので、書き出す前に等倍でご確認ください。 |
| 出力 | 設定の同期、色合わせ、3D LUT の書き出し、証明写真の配置に対応。JPEG、PNG、TIFF、WebP を一括処理できます。16 ビットには PNG または TIFF を選択します。納品リストから不足ファイルを確認できます。 |
| 接続 | [Android](apps/mobile/README.md) でのプロジェクト管理、USB カメラ接続、FTP 取り込みに対応。PC とのペアリング、レビューリンク、アカウント連携も選べます。事前に機種とファームウェアを確認してください。 |

デスクトップ版は React 18、WebGL2、Tauri 2、Python 3.12 を使います。レイヤー付き PSD には PhotoCraft、外部 RAW 現像と XMP には darktable を利用できます。実行ファイルの指定には `PHOTOCRAFT_CLI` と `DARKTABLE_CLI` を使います。[構成と使い方](docs/architecture-and-usage.md)

## モデルとライセンス

このリポジトリでビルドできるのはオープンソースの [Personal 版](backend/src/portrait_craft/core/edition.py)です。個人向けモデル、FiveK 関連の処理、実験的な生成機能には、対応する機材、ランタイム、重み、適切な利用許諾が必要です。

| 配布元 | 内容（`9dbab24` 時点） |
| --- | --- |
| [同梱の重み](backend/src/portrait_craft/models/README.md) | ONNX 小型モデル 13 個と SigLIP 2 IQA ヘッド 1 個、合計 11.85 MiB |
| [MediaPipe 基本アセット](backend/src/portrait_craft/retouch/foundation_models.py) | デスクトップ版のパッケージ作成時に 5 ファイルを取得・検証 |
| [基本カタログ](backend/src/portrait_craft/ai_runtime/models_manifest.json) | `commercial_safe` が 35 件 |
| [個人向けカタログ](backend/src/portrait_craft/ai_runtime/personal_models_manifest.json) | 条件付き、非商用、クラウドを含む 28 件 |
| [拡張 ONNX](backend/src/portrait_craft/ai_runtime/extended_onnx_manifest.json) | `personal_non_commercial` が 14 件 |

デスクトップ版のモデルセンターで機材を確認し、推奨パックを導入してください。件数には派生版と重複 ID を含みます。別途ファイルやランタイムが必要な項目もあります。Apple シリコンのプレビュー試験では Pro、Pro Max、Ultra 各パックの 14 機能中 12 機能が MLX、2 機能が CPU を使用しました。GitHub の M1 仮想マシンは 7 GiB です。16 GB、32 GB の実機での検証は残っています。

コードは [Apache-2.0](LICENSE) です。重みの使用や配布前に[第三者ライセンス](THIRD_PARTY_LICENSES.md)と[モデルの注意事項](backend/src/portrait_craft/models/NOTICE.md)を確認してください。[肌モデルの実験](docs/skin-model/README.md)は休止中です。

## ソースからの開発

Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 22 と npm、安定版 Rust、[Tauri の前提環境](https://v2.tauri.app/start/prerequisites/)を用意します。パッケージ作成には [go.mod](native/tsnet-bridge/go.mod) 指定の Go も必要です。リポジトリのルートから開始し、サンプルのパスは手元の環境に合わせてください。

### エンジンと自動化

```powershell
cd backend
uv sync --frozen --dev
uv run portrait-craft doctor
uv run portrait-craft inspect D:\Photos\Shoot --recursive
uv run portrait-craft cull D:\Photos\Shoot --apply --strategy best_per_burst --json
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Shoot --preset natural_family --compute local --format tiff --bit-depth 16
uv run portrait-craft benchmark D:\Photos\Shoot --preset commercial_portrait --json
```

レシピを再利用する場合は `batch --recipe`、見本に色を合わせる場合は `--reference` と `--match-strength 0.75 --protect-skin` を使います。出力先は入力元とは別にしてください。デスクトップ版は自動でバックエンドに接続します。単独サーバーや MCP クライアントを使う場合は `backend` でいずれかを実行します。

```powershell
uv run portrait-craft serve --host 127.0.0.1 --port 8765
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports
```

`serve` は FastAPI と WebSocket を提供し、MCP は標準で stdio を利用します。HTTP 認証と接続設定は [CLI と MCP の資料](docs/architecture-and-usage.md)をご覧ください。

### ビルドと確認

| 対象 | 手順 |
| --- | --- |
| デスクトップ | `apps/desktop` で `npm ci`、`npm run typecheck`、`npm test`、`npm run build`。開発用の起動は `npm run tauri dev`。 |
| Python | `backend` で依存関係を同期後、`uv run ruff check src tests`。Linux CI の CPU 版 PyTorch と pytest の手順は[英語のテスト手順](README.md#desktop-and-tests)を参照。 |
| Windows | ルートで `pwsh -File scripts/build_offline_installer.ps1`。エンジンのみなら `-SidecarOnly` を追加。 |
| macOS | ルートで `bash scripts/build_offline_installer_macos.sh`。エンジンのみなら `--sidecar-only` を追加。[プレビュー用ワークフロー](.github/workflows/mac-preview.yml)も利用可能。 |
| Android | [モバイル版の手順](apps/mobile/README.md)で SDK/NDK、tsnet AAR、ブリッジ、署名を準備。 |
| ウェブサイト | `website` で `npm ci`、`npm test`、`npm run build`。別途 `website/worker` で `npm ci`、`npm run typecheck`。 |

パッケージ作成前にデスクトップ用の依存関係を導入してください。基本アセットの取得にはネット接続が必要です。[リリース処理](.github/workflows/release.yml)は Windows と Android を対象にします。[Mac 安定版](.github/workflows/mac-stable.yml)、Mac プレビュー版、[APK 単体](.github/workflows/mobile-apk.yml)は別のワークフローです。[Pages](.github/workflows/pages.yml) はサイトとリリース一覧を生成します。

## 通信とコミュニティ

必要なモデルを取得すればオフラインで編集できます。モデルの取得や更新確認には通信が発生します。リモート処理、クラウド推論、レビューや共有を使うと、選択したサービスや相手に写真が送信される場合があります。利用統計は初期設定でオフです。任意の書き出し統計には写真、パス、EXIF、レシピを含みません。[クラウド GPU](cloud_worker/README.md) · [Google Cloud への導入](deploy/gcp-gpu-worker/README.md) · [統計の受信処理](deploy/oracle-telemetry/README.md)

[サポート](SUPPORT.md#日本語) · [翻訳の報告](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml) · [参加方法](CONTRIBUTING.md#日本語) · [行動規範](CODE_OF_CONDUCT.md#日本語) · [セキュリティ](SECURITY.md#日本語)

非公開の連絡には公式サイトのフォームをご利用ください。GitHub の Issue と投稿したプリセットは公開されます。名前、説明、メタデータ、写真の権利を確認してから共有してください。
