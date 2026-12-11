import { useEffect, useRef, useState } from "react";
import { Download, ExternalLink, X } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import type { PresetItem } from "../data/presets";
import { useModalDialog } from "../hooks/useModalDialog";

interface PresetDeepLinkModalProps {
  lang: Lang;
  presetParam: string;
  onCopy: (text: string, msg?: string) => void;
  onToast: (msg: string) => void;
}

export function PresetDeepLinkModal({ lang, presetParam, onCopy, onToast }: PresetDeepLinkModalProps) {
  const isEn = lang === "en";
  const t = COPY[lang];
  const dialogRef = useRef<HTMLDialogElement>(null);

  const [open, setOpen] = useState(false);
  const [item, setItem] = useState<PresetItem | null>(null);
  const [shareCode, setShareCode] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    void import("../data/presets")
      .then(async (mod) => {
        const parsed = await mod.parsePresetInputAsync(presetParam);
        let code = presetParam;
        try {
          code = await mod.encodePc2ShareCode(mod.toPc2PresetData(parsed));
        } catch {
          if (!parsed.pc2) code = mod.encodeShareCode(parsed);
        }
        if (!active) return;
        setItem(parsed);
        setShareCode(code);
        setOpen(true);
      })
      .catch(() => {
        if (!active) return;
        setError(isEn ? "Invalid preset share code in URL." : "链接中的预设分享码无效。");
        setOpen(true);
      });
    return () => {
      active = false;
    };
  }, [presetParam, isEn]);

  const { requestClose } = useModalDialog(dialogRef, open, () => setOpen(false));

  const handleInstallDesktop = async () => {
    if (!item || !shareCode) return;
    const mod = await import("../data/presets");
    const link = document.createElement("a");
    link.href = mod.buildDeepLinkInstallUrl(shareCode);
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    onToast(
      isEn
        ? `Launching Portrait Craft Desktop to install "${item.name}"`
        : `已唤起桌面端安装「${item.name}」`
    );
  };

  const handleDownloadFile = async () => {
    if (!item) return;
    const mod = await import("../data/presets");
    mod.downloadPcPresetFile(mod.toPc2PresetData(item));
    onToast(isEn ? `Downloaded ${item.name}.pcpreset` : `已下载「${item.name}」.pcpreset`);
  };

  return (
    <dialog
      ref={dialogRef}
      className="site-dialog preset-dialog"
      aria-labelledby="preset-deeplink-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-sheet">
        <div className="dialog-head">
          <h1 id="preset-deeplink-title" className="dialog-title">
            {item ? item.name : isEn ? "Shared Preset" : "预设分享码"}
          </h1>
          <button
            type="button"
            className="dialog-close"
            onClick={requestClose}
            aria-label={isEn ? "Close preset dialog" : "关闭预设弹窗"}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        {error ? (
          <p className="field-error" role="alert">
            {error}
          </p>
        ) : item ? (
          <div className="preset-deeplink-body">
            <p className="dialog-sub">
              {item.category}
              {item.author ? ` · @${item.author}` : ""}
            </p>
            <div className="qr-actions">
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => void handleInstallDesktop()}
              >
                <ExternalLink size={14} aria-hidden="true" />
                <span>{isEn ? "Install in Desktop" : "装入桌面端"}</span>
              </button>
              <button
                type="button"
                className="btn btn--surface btn--sm"
                onClick={() => void handleDownloadFile()}
              >
                <Download size={14} aria-hidden="true" />
                <span>.pcpreset</span>
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={() => onCopy(shareCode, t.toastCopiedCode)}
              >
                {isEn ? "Copy Code" : "复制分享码"}
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </dialog>
  );
}
