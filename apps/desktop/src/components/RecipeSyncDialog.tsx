import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, CheckSquare, Sparkles, Upload, Users } from "lucide-react";
import { SYNC_CATEGORIES } from "../services/recipeSync";
import type { SyncField } from "../services/recipeSync";

export interface SyncRunOptions {
  matchFaceByIdentity: boolean;
  sessionToneConsistency: boolean;
}

interface RecipeSyncDialogProps {
  sourceName: string;
  targetCount: number;
  hasFaceEdits?: boolean;
  defaultSessionConsistency?: boolean;
  busy?: boolean;
  onClose: () => void;
  onSync: (fields: SyncField[], enqueueDelivery?: boolean, options?: SyncRunOptions) => void;
}

export function RecipeSyncDialog({
  sourceName,
  targetCount,
  hasFaceEdits = false,
  defaultSessionConsistency = false,
  busy = false,
  onClose,
  onSync,
}: RecipeSyncDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const backdropPointerDownRef = useRef(false);
  const [fields, setFields] = useState<SyncField[]>([
    "presetBase",
    "skinAndWhitening",
    "wrinklesAndDetails",
    "colorAndRegions",
  ]);
  const [matchFaceByIdentity, setMatchFaceByIdentity] = useState(true);
  const [sessionToneConsistency, setSessionToneConsistency] = useState(defaultSessionConsistency);

  useEffect(() => {
    const node = dialog.current;
    if (!node) return;
    if (!node.open) {
      try {
        node.showModal?.();
      } catch {
        node.setAttribute("open", "true");
      }
    }
  }, []);

  const isPointerOutsideDialog = (event: React.PointerEvent<HTMLDialogElement>): boolean => {
    if (event.target !== event.currentTarget) return false;
    const rect = event.currentTarget.getBoundingClientRect();
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    );
  };

  const allSelected = SYNC_CATEGORIES.every(([key]) => fields.includes(key));
  const canSubmit = !busy && (fields.length > 0 || (matchFaceByIdentity && hasFaceEdits)) && targetCount > 0;
  const runOptions: SyncRunOptions = { matchFaceByIdentity, sessionToneConsistency };

  return (
    <dialog
      ref={dialog}
      className="recipe-sync-dialog pc-glass-dialog"
      aria-labelledby="sync-title"
      {...({ closedby: busy ? "none" : "any" } as Record<string, unknown>)}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = !busy && isPointerOutsideDialog(event);
      }}
      onPointerUp={(event) => {
        const shouldClose = backdropPointerDownRef.current && !busy && isPointerOutsideDialog(event);
        backdropPointerDownRef.current = false;
        if (shouldClose) onClose();
      }}
      onPointerCancel={() => {
        backdropPointerDownRef.current = false;
      }}
      onKeyDown={(event) => event.stopPropagation()}
      onCancel={(event) => { event.preventDefault(); if (!busy) onClose(); }}
      onClose={(event) => {
        if (event.currentTarget.open) return;
        if (busy) {
          const node = event.currentTarget;
          try {
            node.showModal?.();
          } catch {
            node.setAttribute("open", "true");
          }
          return;
        }
        onClose();
      }}
    >
      <form onSubmit={(event) => { event.preventDefault(); if (canSubmit) onSync(fields, false, runOptions); }}>
        <div className="sync-dialog-header">
          <h1 id="sync-title">{tr("recipeSyncDialog.batchSync")}</h1>
          <button
            type="button"
            className="link-btn"
            disabled={busy}
            onClick={() => setFields(allSelected ? [] : SYNC_CATEGORIES.map(([key]) => key))}
          >
            <CheckSquare size={13} /> {allSelected ? tr("recipeSyncDialog.clearSelection") : tr("recipeSyncDialog.allCategories")}
          </button>
        </div>

        <div className="sync-destination">
          <strong title={sourceName}>{sourceName}</strong>
          <ArrowRight size={15} aria-hidden="true" />
          <span>{tr("recipeSyncDialog.applyTo")} {targetCount} {tr("recipeSyncDialog.selectedPhotos")}</span>
        </div>

        <div className="sync-fields sync-category-list" role="group" aria-label={tr("recipeSyncDialog.settingsToSync")}>
          {SYNC_CATEGORIES.map(([key, labelKey, hintKey]) => {
            const checked = fields.includes(key);
            return (
              <label key={key} className="sync-category-item">
                <input
                  type="checkbox"
                  disabled={busy}
                  checked={checked}
                  onChange={(event) => {
                    const isChecked = event.target.checked;
                    setFields((current) => isChecked ? [...current, key] : current.filter((field) => field !== key));
                  }}
                />
                <span className="sync-category-copy">
                  <strong>{tr(labelKey)}</strong>
                  <small>{tr(hintKey)}</small>
                </span>
              </label>
            );
          })}
        </div>

        <div className="sync-identity-options" role="group" aria-label={tr("recipeSyncDialog.identityAndSkinToneAcrossPhotos")}>
          <label className="sync-category-item sync-identity-item">
            <input
              type="checkbox"
              disabled={busy}
              checked={matchFaceByIdentity}
              onChange={(event) => setMatchFaceByIdentity(event.target.checked)}
            />
            <span className="sync-category-copy">
              <strong><Users size={13} aria-hidden="true" /> {tr("recipeSyncDialog.matchPerPersonSettingsByIdentity")}</strong>
              <small>
                {hasFaceEdits
                  ? tr("recipeSyncDialog.matchesFaceEmbeddingsEvenWhenPeople")
                  : tr("recipeSyncDialog.noIndividualOverridesYetMatchingStarts")}
              </small>
            </span>
          </label>
          <label className="sync-category-item sync-identity-item">
            <input
              type="checkbox"
              disabled={busy}
              checked={sessionToneConsistency}
              onChange={(event) => setSessionToneConsistency(event.target.checked)}
            />
            <span className="sync-category-copy">
              <strong><Sparkles size={13} aria-hidden="true" /> {tr("recipeSyncDialog.consistentSkinAcrossSession")}</strong>
              <small>{tr("recipeSyncDialog.batchExportUsesEachPersonS")}</small>
            </span>
          </label>
        </div>

        <div className="sync-dialog-actions">
          <button type="button" className="btn btn-glass" disabled={busy} onClick={onClose}>{tr("aiModelCenterDialog.cancel")}</button>
          <button type="submit" className="btn btn-glass" disabled={!canSubmit}>
            {busy ? tr("recipeSyncDialog.matchingFaces") : tr("recipeSyncDialog.syncToPhotos", { targetCount })}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canSubmit}
            onClick={() => { if (canSubmit) onSync(fields, true, runOptions); }}
          >
            <Upload size={14} aria-hidden="true" /> {busy ? tr("recipeSyncDialog.processing") : tr("recipeSyncDialog.syncAndExportBatch")}
          </button>
        </div>
      </form>
    </dialog>
  );
}
