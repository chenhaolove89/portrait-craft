"""Small offline message catalog. Codes and parameters are part of the wire contract."""

from __future__ import annotations

import re
from typing import Literal

type Locale = Literal["en", "zh-CN", "ja"]


def accept_language(header: str | None) -> Locale:
    """Prefer higher quality, preserving the sender's order for equal weights."""
    best: Locale = "en"
    weight = 0.0
    supported: dict[str, Locale] = {"en": "en", "ja": "ja", "zh": "zh-CN", "*": "en"}
    for entry in (header or "").lower().split(","):
        tag, _, options = entry.partition(";")
        match = supported.get(tag.strip().split("-")[0])
        if not match:
            continue
        q = 1.0
        if options:
            found = re.fullmatch(r"\s*q\s*=\s*(0(?:\.\d{0,3})?|1(?:\.0{0,3})?|\.\d{1,3})\s*", options)
            if not found:
                continue
            q = float(found[1])
        if q > weight:
            best, weight = match, q
    return best


# English, Simplified Chinese, Japanese. No raw exception, path, URL or token is a parameter.
MESSAGES = {
    "request.invalid": ("Check the request parameters.", "请检查请求参数。", "入力内容を確認してください。"),
    "request.validation": ("Some fields are invalid.", "部分字段不符合要求。", "入力項目に誤りがあります。"),
    "request.failed": ("The operation failed. Please try again.", "操作失败，请重试。", "処理に失敗しました。再試行してください。"),
    "request.not_found": ("Resource not found.", "找不到请求的资源。", "対象が見つかりません。"),
    "request.conflict": ("The data has changed. Refresh and retry.", "数据已更改，请刷新后重试。", "データが変更されました。更新して再試行してください。"),
    "request.too_large": ("The upload exceeds the size limit.", "上传内容超过大小限制。", "アップロードのサイズ上限を超えています。"),
    "request.rate_limited": ("Too many requests. Try again later.", "请求过于频繁，请稍后重试。", "リクエストが多すぎます。しばらくしてから再試行してください。"),
    "request.cancelled": ("Request cancelled.", "请求已取消。", "処理をキャンセルしました。"),
    "auth.required": ("A valid access token is required.", "请提供有效的访问令牌。", "有効なアクセストークンが必要です。"),
    "auth.admin_required": ("Photographer access is required.", "需要摄影师管理权限。", "撮影者の管理権限が必要です。"),
    "auth.forbidden": ("Access denied.", "没有访问权限。", "アクセスが拒否されました。"),
    "license.invalid": ("Commercial license validation failed.", "商业授权验证失败。", "商用ライセンスの検証に失敗しました。"),
    "license.expired": ("The commercial license has expired.", "商业授权已过期。", "商用ライセンスの有効期限が切れました。"),
    "license.restricted": ("This edition cannot use non-commercial models.", "本版本无法使用非商业模型。", "このエディションでは非商用モデルを利用できません。"),
    "path.denied": ("Select a permitted local path. Originals are read-only.", "请选择允许访问的本地路径，原片只读。", "許可されたローカルパスを選択してください。元画像は読み取り専用です。"),
    "project.not_found": ("Project not found.", "未找到项目。", "プロジェクトが見つかりません。"),
    "project.invalid": ("Check the project name and settings.", "请检查项目名称和设置。", "プロジェクト名と設定を確認してください。"),
    "project.conflict": ("The project changed. Refresh before saving.", "项目已更新，请刷新后再保存。", "プロジェクトが更新されました。再読み込みしてから保存してください。"),
    "project.workspace": ("Could not read workspace.json. The saved project was preserved.", "无法读取 workspace.json，已保留原存档。", "workspace.json を読み込めません。元のデータは保持されています。"),
    "project.cover_missing": ("Project cover unavailable.", "项目封面不可用。", "プロジェクトの表紙がありません。"),
    "image.conflict": ("A newer edit exists. Refresh before saving.", "照片已有较新编辑，请刷新后保存。", "新しい編集があります。再読み込みしてから保存してください。"),
    "model.unavailable": ("Model unavailable. Check installation and permissions.", "模型不可用，请检查安装和权限。", "モデルのインストールと権限を確認してください。"),
    "model.download": ("Model download failed. Check the network and mirror.", "模型下载失败，请检查网络和镜像源。", "モデルをダウンロードできません。接続とミラーを確認してください。"),
    "model.mirror": ("Check the model mirror settings.", "请检查模型下载镜像设置。", "モデルのミラー設定を確認してください。"),
    "model.busy": ("The model is busy. Try again later.", "模型正忙，请稍后重试。", "モデルを使用中です。しばらくしてから再試行してください。"),
    "model.local_only": ("This operation is available only on the local computer.", "此操作仅限本机电脑。", "この操作はローカル PC でのみ利用できます。"),
    "model.result_expired": ("The result expired. Run removal again.", "原尺寸结果已过期，请重新消除。", "結果の有効期限が切れました。再度除去してください。"),
    "model.local_removal": ("Only local object removal is supported.", "仅支持局部消除，不支持整图重绘。", "部分消去のみ対応しています。"),
    "model.cloud": ("Couldn’t reach the cloud worker. Check its configuration.", "无法连接云端算力，请检查配置。", "クラウドワーカーの設定と接続を確認してください。"),
    "model.runtime_invalid": ("Check the installed sd-cli runtime.", "请检查已安装的 sd-cli 运行库。", "インストール済みの sd-cli ランタイムを確認してください。"),
    "edit.invalid_context": ("Invalid current-edit context. Select the photo again.", "当前编辑信息无效，请重新选择照片。", "編集情報が無効です。写真を選び直してください。"),
    "export.psd_saved": ("Saved a layered PSD with the original and cleanup layer.", "已导出无损分层 PSD（原片与 AI 消除图层）。", "元画像と AI 消去レイヤーを含む PSD を保存しました。"),
    "export.psd_missing": ("photocraft-cli is unavailable. Saved a lossless PNG layer instead.", "未找到 photocraft-cli，已保存无损 PNG 图层。", "photocraft-cli が見つからないため、レイヤーをロスレス PNG で保存しました。"),
    "export.psd_fallback": ("Could not create the PSD. Saved a lossless PNG layer instead.", "PSD 合成失败，已保存无损 PNG 图层。", "PSD を作成できなかったため、レイヤーをロスレス PNG で保存しました。"),
    "export.psd_disk_full": ("Saved a lossless PNG layer (disk full during psd write).", "写入 PSD 时磁盘空间不足，已保存无损 PNG 图层。", "PSD の書き込み中にディスク容量が不足したため、レイヤーをロスレス PNG で保存しました。"),
    "preset.failed": ("Could not process this preset.", "无法处理此预设。", "プリセットを処理できません。"),
    "preset.local_color": ("A masked color match cannot be exported as a global LUT.", "局部追色无法导出为全局 LUT。", "部分的な色合わせは全体の LUT として書き出せません。"),
    "review.not_found": ("Review link or photo not found.", "找不到审片链接或照片。", "レビューリンクまたは写真が見つかりません。"),
    "review.expired": ("This review link has expired or been revoked.", "审片链接已过期或撤销。", "レビューリンクの期限が切れたか無効になっています。"),
    "review.invalid": ("Check the review selection and try again.", "请检查审片选择并重试。", "レビューの選択内容を確認してください。"),
    "remote.not_found": ("Remote photo or project not found.", "未找到远程照片或项目。", "リモートの写真またはプロジェクトが見つかりません。"),
    "remote.failed": ("The computer could not process the photo.", "电脑端无法处理照片。", "パソコンで写真を処理できません。"),
    "upload.expired": ("Upload session expired. Start again.", "上传会话已过期，请重新上传。", "アップロードの期限が切れました。やり直してください。"),
    "upload.incomplete": ("Missing chunks. Resume the upload.", "分片不完整，请续传。", "未送信のデータがあります。転送を再開してください。"),
    "upload.integrity": ("SHA-256 verification failed. Upload again.", "SHA-256 校验失败，请重新上传。", "SHA-256 検証に失敗しました。再送信してください。"),
    "upload.invalid": ("Check the file format and upload parameters.", "请检查文件格式和上传参数。", "ファイル形式と転送設定を確認してください。"),
    "face_swap.failed": ("Check the source and donor photos for eye replacement.", "请检查睁眼合成的原片和参考照片。", "目の合成に使う元画像と参照画像を確認してください。"),
    "face_swap.save": ("Could not save the composite. Choose another destination.", "合成图保存失败，请更换输出位置。", "合成画像を保存できません。保存先を変更してください。"),
    "preview.expired": ("Preview expired. Refresh it.", "预览已过期，请刷新。", "プレビューの期限が切れました。更新してください。"),
    "update.offline": ("Cannot reach the update server.", "无法连接更新服务器（当前处于离线或网络受限环境）", "更新サーバーに接続できません。"),
    "update.rate_limited": ("Update checks are rate limited. Try again later.", "更新检查触发接口频控，请稍后再试", "更新確認の回数制限に達しました。後で再試行してください。"),
    "update.http": ("Update server returned HTTP {status}.", "更新服务器返回状态码 HTTP {status}", "更新サーバーの応答は HTTP {status} です。"),
    "update.format": ("Invalid update response format.", "更新服务响应格式异常", "更新情報の形式が正しくありません。"),
    "update.structure": ("Unexpected update response structure.", "更新服务响应结构无效", "更新情報の構造が正しくありません。"),
}


def translate(code: str, locale: Locale, **params: int) -> str:
    return MESSAGES[code][{"en": 0, "zh-CN": 1, "ja": 2}[locale]].format(**params)
