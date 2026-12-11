import { useRef } from "react";
import { Download, X } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import type { GitHubSyncState } from "../hooks/useGitHubSync";
import { useModalDialog } from "../hooks/useModalDialog";

interface QrDownloadDialogProps {
  lang: Lang;
  gh: GitHubSyncState;
  open: boolean;
  onClose: () => void;
  onCopy: (text: string, msg?: string) => void;
}

export function QrDownloadDialog({ lang, gh, open, onClose, onCopy }: QrDownloadDialogProps) {
  const t = COPY[lang];
  const isEn = lang === "en";
  const dialogRef = useRef<HTMLDialogElement>(null);
  const { requestClose } = useModalDialog(dialogRef, open, onClose);

  return (
    <dialog
      ref={dialogRef}
      className="site-dialog qr-dialog"
      aria-labelledby="qr-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-sheet">
        <div className="dialog-head">
          <h1 id="qr-dialog-title" className="dialog-title">
            {t.qrTitle}
          </h1>
          <button
            type="button"
            className="dialog-close"
            onClick={requestClose}
            aria-label={isEn ? "Close QR modal" : "关闭二维码弹窗"}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        <div className="qr-dialog-body">
          <a
            href={gh.apkUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="qr-card"
            title={t.qrCaption}
          >
            <img
              src="./assets/mobile-apk-qr.svg"
              width={200}
              height={200}
              alt={isEn ? "Portrait Craft Android APK QR code" : "Portrait Craft Android APK 下载二维码"}
            />
            <span>{t.qrCaption}</span>
          </a>

          <p className="qr-tip">{t.qrTip}</p>

          <div className="qr-actions">
            <a href={gh.apkUrl} target="_blank" rel="noopener noreferrer" className="btn btn--primary btn--sm">
              <Download size={14} aria-hidden="true" />
              <span>{gh.apkSize ? `Android .apk (${gh.apkSize})` : "Android .apk"}</span>
            </a>
            <button
              type="button"
              className="btn btn--surface btn--sm"
              onClick={() => onCopy(gh.apkUrl, t.toastCopiedApk)}
            >
              {t.dlCopyApk}
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
