import { useEffect, useRef } from "react";
import { AlertTriangle, Check, Layers, Palette, ShieldCheck, Sparkles, User, X } from "lucide-react";
import { PRESET_SCOPE_META } from "../services/presetStack";
import type { CommunityInstallPreview, PresetKind } from "../types/api";

const KIND_META: Record<PresetKind, { label: string; slotHint: string; Icon: typeof User }> = {
  portrait: { label: "人物预设", slotHint: "将装入「人物预设」槽位（不改场景色彩）", Icon: User },
  scene: { label: "场景色彩", slotHint: "将装入「场景色彩」槽位（不改人像精修）", Icon: Palette },
  combo: { label: "组合预设", slotHint: "将展开至「人物 + 场景」双槽位", Icon: Layers },
  modifier: { label: "专项微调", slotHint: "将作为局部补丁叠加", Icon: Sparkles },
};

const SCOPE_LABELS = new Map(PRESET_SCOPE_META.map((item) => [item.scope, item.label]));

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
      aria-label="安全确认安装社区开放预设"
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
            <h3>确认安装开放预设</h3>
            <span className="deep-link-kind-chip">{meta.label}</span>
          </div>
          <button
            type="button"
            className="preset-slot-icon-btn"
            aria-label="关闭安装确认框"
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
              <dt>来源渠道</dt>
              <dd title={preview.source_url || preview.source_label}>{preview.source_label}</dd>
            </div>
            <div>
              <dt>作者署名</dt>
              <dd>{preset.author?.name || "Community Creator"}</dd>
            </div>
            <div>
              <dt>入库槽位</dt>
              <dd>{meta.slotHint}</dd>
            </div>
            <div>
              <dt>外部 3D LUT</dt>
              <dd>{preview.has_external_lut ? "包含 LUT 引用（请确认伴生 LUT 已安装）" : "无（100% 纯白盒真实滑块）"}</dd>
            </div>
          </dl>

          <div className="deep-link-scopes-block">
            <div className="deep-link-scopes-label">
              将影响的参数板块（共 {preset.scopes.length} 项，入库后右侧滑块均可继续微调）：
            </div>
            <div className="deep-link-scopes-chips">
              {preset.scopes.map((scope) => (
                <span key={scope} className="deep-link-scope-chip">
                  {SCOPE_LABELS.get(scope) || scope}
                </span>
              ))}
              {preset.child_safe && (
                <span className="deep-link-scope-chip is-safe">
                  <ShieldCheck size={11} aria-hidden="true" /> 护童锁已启用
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
            取消
          </button>
          <button type="button" className="btn btn-primary btn-sm" disabled={installing} onClick={onConfirm}>
            <Check size={13} aria-hidden="true" /> {installing ? "正在校验入库…" : "确认安装并叠加"}
          </button>
        </div>
      </div>
    </div>
  );
}
