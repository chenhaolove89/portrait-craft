import { useEffect, useRef, useState } from "react";
import { Download, ExternalLink, X } from "lucide-react";
import { COPY, format, type Lang } from "../i18n";
import { PresetError } from "../data/presetError";
import { fetchOfficialDisplay } from "../data/officialPresets";
import type { PresetItem } from "../data/presets";
import { useModalDialog } from "../hooks/useModalDialog";

interface PresetDeepLinkModalProps {
  lang: Lang;
  presetParam: string;
  onCopy: (text: string, msg?: string) => void;
  onToast: (msg: string) => void;
}

export function PresetDeepLinkModal({ lang, presetParam, onCopy, onToast }: PresetDeepLinkModalProps) {
  const t = COPY[lang].preset;
  const dialogRef = useRef<HTMLDialogElement>(null);

  const [display, setDisplay] = useState<Awaited<ReturnType<typeof fetchOfficialDisplay>>>();
  const [open, setOpen] = useState(false);
  const [item, setItem] = useState<PresetItem | null>(null);
  const [shareCode, setShareCode] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void import("../data/presets")
      .then(async (mod) => {
        const parsed = await mod.parsePresetInputAsync(presetParam);
        if (signal.aborted) return;
        let code = presetParam;
        if (/^PC2-[A-Za-z0-9_-]+$/.test(code)) {
          void fetchOfficialDisplay(code, lang, signal)
            .then((labels) => { if (!signal.aborted) setDisplay(labels); })
            .catch(() => {}); // Offline visitors still get the original preset.
        } else {
          try {
            code = await mod.encodePc2ShareCode(mod.toPc2PresetData(parsed));
          } catch (error) {
            if (parsed.pc2) throw error;
            code = mod.encodeShareCode(parsed);
          }
        }
        if (signal.aborted) return;
        setItem(parsed);
        setShareCode(code);
        setOpen(true);
      })
      .catch((error) => {
        if (signal.aborted) return;
        setError(t.errors[error instanceof PresetError ? error.code : "invalid"]);
        setOpen(true);
      });
    return () => controller.abort();
  }, [presetParam, lang, t]);

  const name = display?.name || item?.name || t.unnamed;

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
    onToast(format(t.launching, { name }));
  };

  const handleDownloadFile = async () => {
    if (!item) return;
    const mod = await import("../data/presets");
    const file = mod.downloadPcPresetFile(mod.toPc2PresetData(item));
    onToast(format(t.downloaded, { file }));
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
            {item ? name : t.title}
          </h1>
          <button
            type="button"
            className="dialog-close"
            onClick={requestClose}
            aria-label={t.close}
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
              {display?.category || item.category || t.category}
              {item.author ? ` · @${item.author}` : ""}
            </p>
            <div className="qr-actions">
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => void handleInstallDesktop()}
              >
                <ExternalLink size={14} aria-hidden="true" />
                <span>{t.install}</span>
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
                onClick={() => onCopy(shareCode, COPY[lang].toastCopiedCode)}
              >
                {t.copy}
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </dialog>
  );
}
