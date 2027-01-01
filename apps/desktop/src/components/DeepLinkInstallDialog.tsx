import { tr } from "../i18n";
import { useEffect, useRef } from "react";
import { AlertTriangle, Check, Layers, Palette, ShieldCheck, Sparkles, User, X } from "lucide-react";
import { PRESET_SCOPE_META } from "../services/presetStack";
import type { CommunityInstallPreview, PresetKind } from "../types/api";

const KIND_META: Record<PresetKind, { label: string; slotHint: string; Icon: typeof User }> = {
  portrait: { get label() { return tr("deepLinkInstallDialog.portraitPreset"); }, get slotHint() { return tr("deepLinkInstallDialog.appliesToPortraitsOnlySceneColors"); }, Icon: User },
  scene: { get label() { return tr("deepLinkInstallDialog.sceneColor"); }, get slotHint() { return tr("deepLinkInstallDialog.appliesToSceneColorOnlyRetouching"); }, Icon: Palette },
  combo: { get label() { return tr("deepLinkInstallDialog.comboPreset"); }, get slotHint() { return tr("deepLinkInstallDialog.fillsBothPortraitAndSceneSlots"); }, Icon: Layers },
  modifier: { get label() { return tr("deepLinkInstallDialog.targetedAdjustment"); }, get slotHint() { return tr("deepLinkInstallDialog.layersATargetedChange"); }, Icon: Sparkles },
};

const scopeById = new Map(PRESET_SCOPE_META.map((item) => [item.scope, item]));

interface DeepLinkInstallDialogProps {
  preview: CommunityInstallPreview | null;
  installing: boolean;
  error?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function DeepLinkInstallDialog({
  preview,
  installing,
  error,
  onConfirm,
  onCancel,
}: DeepLinkInstallDialogProps) {
  const pressedBackdropRef = useRef(false);
  const cancelRef = useRef(onCancel);
  cancelRef.current = onCancel;

  useEffect(() => {
    if (!preview) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        if (!installing) cancelRef.current();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [installing, preview]);

  if (!preview) return null;

  const { preset } = preview;
  const meta = KIND_META[preset.kind] || KIND_META.scene;
  const KindIcon = meta.Icon;

  return (
    <div
      className="modal-backdrop deep-link-install-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={tr("deepLinkInstallDialog.reviewCommunityPresetInstallation")}
      onKeyDown={(event) => event.stopPropagation()}
      onPointerDown={(event) => {
        pressedBackdropRef.current = event.target === event.currentTarget;
      }}
      onPointerUp={(event) => {
        if (pressedBackdropRef.current && event.target === event.currentTarget && !installing) {
          onCancel();
        }
        pressedBackdropRef.current = false;
      }}
    >
      <div className="modal-card deep-link-install-dialog">
        <div className="deep-link-install-head">
          <div className="deep-link-install-title">
            <KindIcon size={16} aria-hidden="true" />
            <h3>{tr("deepLinkInstallDialog.confirmInstallation")}</h3>
            <span className="deep-link-kind-chip">{meta.label}</span>
          </div>
          <button
            type="button"
            className="preset-slot-icon-btn"
            aria-label={tr("deepLinkInstallDialog.closeConfirmation")}
            disabled={installing}
            onClick={onCancel}
          >
            <X size={15} />
          </button>
        </div>

        <div className="deep-link-install-body">
          <div className="deep-link-preset-summary">
            <strong>{preset.name}</strong>
            <p>{preset.description || meta.slotHint}</p>
          </div>

          <dl className="deep-link-meta-grid">
            <div>
              <dt>{tr("deepLinkInstallDialog.source")}</dt>
              <dd title={preview.source_url || preview.source_label}>{preview.source_label}</dd>
            </div>
            <div>
              <dt>{tr("deepLinkInstallDialog.author")}</dt>
              <dd>{preset.author?.name || tr("deepLinkInstallDialog.communityCreator")}</dd>
            </div>
            <div>
              <dt>{tr("deepLinkInstallDialog.destinationSlot")}</dt>
              <dd>{meta.slotHint}</dd>
            </div>
            <div>
              <dt>{tr("deepLinkInstallDialog.external3dLut")}</dt>
              <dd>{preview.has_external_lut ? tr("deepLinkInstallDialog.referencesALutCheckThatIt") : tr("deepLinkInstallDialog.noneEditableSlidersOnly")}</dd>
            </div>
          </dl>

          <div className="deep-link-scopes-block">
            <div className="deep-link-scopes-label">
              {tr("deepLinkInstallDialog.affectedSections")} {preset.scopes.length} {tr("deepLinkInstallDialog.itemsEditableAfterInstallation")}
            </div>
            <div className="deep-link-scopes-chips">
              {preset.scopes.map((scope) => (
                <span key={scope} className="deep-link-scope-chip">
                  {scopeById.get(scope)?.label || scope}
                </span>
              ))}
              {preset.child_safe && (
                <span className="deep-link-scope-chip is-safe">
                  <ShieldCheck size={11} aria-hidden="true" /> {tr("deepLinkInstallDialog.childSafeguardsOn")}
                </span>
              )}
            </div>
          </div>

          {preview.warnings.length > 0 && (
            <div className="deep-link-warnings" role="note">
              {preview.warnings.map((w, idx) => (
                <div key={idx} className="deep-link-warning-row">
                  <AlertTriangle size={12} aria-hidden="true" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}

          {error && (
            <div className="text-warn deep-link-error" role="alert">
              {error}
            </div>
          )}
        </div>

        <div className="deep-link-install-foot">
          <button type="button" className="btn btn-glass btn-sm" disabled={installing} onClick={onCancel}>
            {tr("aiModelCenterDialog.cancel")}
          </button>
          <button type="button" className="btn btn-primary btn-sm" disabled={installing} onClick={onConfirm}>
            <Check size={13} aria-hidden="true" /> {installing ? tr("deepLinkInstallDialog.verifyingAndSaving") : tr("deepLinkInstallDialog.installAndApply")}
          </button>
        </div>
      </div>
    </div>
  );
}
