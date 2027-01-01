import type { HistoryLabel } from "../../i18n/history";
import { tr } from "../../i18n";
import { useEffect, useRef, useState } from "react";
import { Crop, Sparkles } from "lucide-react";
import { analyzeAutoUpright } from "../../services/client";
import { normalizeFraming } from "../../services/framing";
import type { DodgeBurnEditorState } from "../DodgeBurnCanvas";
import type { FrequencySeparationEditorState } from "../FrequencySeparationCanvas";
import { FrequencySeparationControls } from "../FrequencySeparationControls";
import { IdPhotoPanel } from "../IdPhotoPanel";
import type { LiquifyEditorState } from "../LiquifyCanvas";
import { LocalBrushControls } from "../LocalBrushControls";
import type { LocalEditorState } from "../LocalBrushControls";
import { ManualDodgeBurnControls } from "../ManualDodgeBurnControls";
import { ManualLiquifyControls } from "../ManualLiquifyControls";
import { ManualRepairControls } from "../ManualRepairControls";
import type { ManualRepairActions } from "../ManualRepairControls";
import { OpticalSlider } from "../OpticalSlider";
import type {
  EditSettings,
  Framing,
  FrequencySeparationSettings,
  WorkbenchRecipe,
} from "../../types/api";

const ASPECT_RATIOS: Framing["aspect_ratio"][] = [
  "free",
  "original",
  "1:1",
  "3:2",
  "2:3",
  "4:3",
  "3:4",
  "4:5",
  "16:9",
];

export interface BrushFramingPanelProps {
  section?: "all" | "local" | "crop";
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  previewReady: boolean;
  faceCount: number;
  localEditorState: LocalEditorState;
  onLocalEditorState: (patch: Partial<LocalEditorState>) => void;
  onLocalSettings: (settings: EditSettings, label?: HistoryLabel) => void;
  manualRepair: ManualRepairActions;
  cropMode: boolean;
  draftFraming?: Framing | null;
  onDraftFramingChange?: (framing: Framing) => void;
  onToggleCropMode?: () => void;
  liquifyState: LiquifyEditorState;
  onLiquifyState?: (patch: Partial<LiquifyEditorState>) => void;
  onUndoLiquify?: () => void;
  onUndoFreeze?: () => void;
  onClearLiquify?: () => void;
  onClearFreeze?: () => void;
  dodgeBurnState: DodgeBurnEditorState;
  onDodgeBurnState?: (patch: Partial<DodgeBurnEditorState>) => void;
  onUndoDodgeBurn?: () => void;
  onClearDodgeBurn?: () => void;
  freqSepState: FrequencySeparationEditorState;
  onFreqSepState?: (patch: Partial<FrequencySeparationEditorState>) => void;
  onUpdateFreqSepConfig?: (
    patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>,
    label: string,
  ) => void;
  onUndoFreqSepLow?: () => void;
  onUndoFreqSepHigh?: () => void;
  onClearFreqSep?: () => void;
  onOpenCleanup?: () => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  updateFraming: (partial: Partial<Framing>, label?: string) => void;
  inputPath?: string;
  activeVirtualCopyId?: string;
  outputDir?: string;
  onNotice?: (message: string) => void;
}

export function BrushFramingPanel({
  section = "all",
  recipe,
  presetDefaults,
  previewReady,
  faceCount,
  localEditorState,
  onLocalEditorState,
  onLocalSettings,
  manualRepair,
  cropMode,
  draftFraming = null,
  onDraftFramingChange,
  onToggleCropMode,
  liquifyState,
  onLiquifyState,
  onUndoLiquify,
  onUndoFreeze,
  onClearLiquify,
  onClearFreeze,
  dodgeBurnState,
  onDodgeBurnState,
  onUndoDodgeBurn,
  onClearDodgeBurn,
  freqSepState,
  onFreqSepState,
  onUpdateFreqSepConfig,
  onUndoFreqSepLow,
  onUndoFreqSepHigh,
  onClearFreqSep,
  onOpenCleanup,
  onChange,
  updateFraming,
  inputPath,
  activeVirtualCopyId,
  outputDir,
  onNotice,
}: BrushFramingPanelProps) {
  const [uprightBusy, setUprightBusy] = useState(false);
  const uprightAbortRef = useRef<AbortController | null>(null);
  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;
  const activeFraming = cropMode && draftFraming ? draftFraming : settings.framing;
  const latestRef = useRef({
    inputPath,
    cleanupId: settings.cleanup_id,
    activeVirtualCopyId,
    updateFraming,
    onNotice,
  });
  latestRef.current = {
    inputPath,
    cleanupId: settings.cleanup_id,
    activeVirtualCopyId,
    updateFraming,
    onNotice,
  };
  const showLocal = section === "all" || section === "local";
  const showCrop = section === "all" || section === "crop";

  useEffect(() => {
    return () => {
      uprightAbortRef.current?.abort();
      uprightAbortRef.current = null;
      setUprightBusy(false);
    };
  }, [inputPath, settings.cleanup_id, activeVirtualCopyId]);

  return (
    <div className="slider-stack">
      {showLocal && (
        <>
          <LocalBrushControls
            settings={settings}
            state={localEditorState}
            onState={onLocalEditorState}
            onChange={onLocalSettings}
            previewReady={previewReady}
          />
          {onLiquifyState && (
            <>
              <div className="edit-subdivider">{tr("brushFramingPanel.liquifyAndFreeze")}</div>
              <ManualLiquifyControls
                settings={settings}
                state={liquifyState}
                previewReady={previewReady}
                onState={onLiquifyState}
                onUndoLiquify={onUndoLiquify ?? (() => undefined)}
                onUndoFreeze={onUndoFreeze ?? (() => undefined)}
                onClearLiquify={onClearLiquify ?? (() => undefined)}
                onClearFreeze={onClearFreeze ?? (() => undefined)}
              />
            </>
          )}
          {onFreqSepState && (
            <>
              <div className="edit-subdivider">{tr("brushFramingPanel.frequencySeparationBrushes")}</div>
              <FrequencySeparationControls
                settings={settings}
                state={freqSepState}
                previewReady={previewReady}
                onState={onFreqSepState}
                onUpdateConfig={onUpdateFreqSepConfig ?? (() => undefined)}
                onUndoLow={onUndoFreqSepLow ?? (() => undefined)}
                onUndoHigh={onUndoFreqSepHigh ?? (() => undefined)}
                onClearAll={onClearFreqSep ?? (() => undefined)}
              />
            </>
          )}
          {onDodgeBurnState && (
            <>
              <div className="edit-subdivider">{tr("brushFramingPanel.dodgeAndBurn")}</div>
              <ManualDodgeBurnControls
                settings={settings}
                state={dodgeBurnState}
                previewReady={previewReady}
                onState={onDodgeBurnState}
                onUndo={onUndoDodgeBurn ?? (() => undefined)}
                onClear={onClearDodgeBurn ?? (() => undefined)}
              />
            </>
          )}
          <div className="edit-subdivider">{tr("brushFramingPanel.protectHealCloneAndRefineMasks")}</div>
          <ManualRepairControls
            {...manualRepair}
            settings={settings}
            previewReady={previewReady}
            faceCount={faceCount}
            onOpenCleanup={onOpenCleanup}
          />
        </>
      )}
      {showCrop && (
        <>
          <div className="edit-subdivider framing-header-row">
            <span>{tr("brushFramingPanel.cropStraightenAndPerspective")}</span>
            {onToggleCropMode && (
              <button
                type="button"
                className={`btn btn-xs ${cropMode ? "btn-accent" : "btn-glass"}`}
                aria-pressed={cropMode}
                disabled={!previewReady}
                onClick={onToggleCropMode}
              >
                <Crop size={13} aria-hidden="true" /> {cropMode ? tr("brushFramingPanel.finishCrop") : tr("brushFramingPanel.cropOnCanvas")}
              </button>
            )}
          </div>
          <div className="edit-fields">
            <label className="field">
              <span>{tr("brushFramingPanel.cropRatio")}</span>
              <select
                aria-label={tr("brushFramingPanel.cropRatio")}
                value={activeFraming.aspect_ratio}
                onChange={(event) => {
                  const nextRatio = event.target.value as Framing["aspect_ratio"];
                  updateFraming(
                    {
                      aspect_ratio: nextRatio,
                      ...(nextRatio !== "free" ? { crop_box: null } : {}),
                    },
                    tr("brushFramingPanel.adjustAspectRatio"),
                  );
                }}
              >
                {ASPECT_RATIOS.map((ratio) => (
                  <option key={ratio} value={ratio}>
                    {ratio === "original" ? tr("cropStraightenOverlay.originalRatio") : ratio === "free" ? tr("cropStraightenOverlay.free") : ratio}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>{tr("brushFramingPanel.rotate")}</span>
              <select
                aria-label={tr("brushFramingPanel.rotate")}
                value={activeFraming.rotation}
                onChange={(event) => {
                  const nextRot = Number(event.target.value) as Framing["rotation"];
                  updateFraming(
                    {
                      rotation: nextRot,
                      ...(activeFraming.aspect_ratio !== "free" ? { crop_box: null } : {}),
                    },
                    tr("brushFramingPanel.rotateImage"),
                  );
                }}
              >
                {[0, 90, 180, 270].map((angle) => <option key={angle} value={angle}>{angle}°</option>)}
              </select>
            </label>
          </div>
          <div className="edit-checks framing-flips-row">
            <label className="atelier-switch-row">
              <span>{tr("brushFramingPanel.mirrorHorizontally")}</span>
              <input
                type="checkbox"
                checked={activeFraming.flip_horizontal}
                onChange={(event) => updateFraming({ flip_horizontal: event.target.checked }, tr("brushFramingPanel.flipImageHorizontally"))}
              />
            </label>
            <label className="atelier-switch-row">
              <span>{tr("brushFramingPanel.mirrorVertically")}</span>
              <input
                type="checkbox"
                checked={activeFraming.flip_vertical === true}
                onChange={(event) => updateFraming({ flip_vertical: event.target.checked }, tr("brushFramingPanel.flipImageVertically"))}
              />
            </label>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={!inputPath || !previewReady || uprightBusy}
              onClick={async () => {
                if (!inputPath || uprightBusy) return;
                const reqPath = inputPath;
                const reqCleanupId = settings.cleanup_id;
                const reqCopyId = activeVirtualCopyId;
                uprightAbortRef.current?.abort();
                const controller = new AbortController();
                uprightAbortRef.current = controller;
                setUprightBusy(true);
                try {
                  const res = await analyzeAutoUpright(reqPath, controller.signal, reqCleanupId);
                  const current = latestRef.current;
                  if (
                    controller.signal.aborted ||
                    current.inputPath !== reqPath ||
                    current.cleanupId !== reqCleanupId ||
                    current.activeVirtualCopyId !== reqCopyId
                  ) {
                    return;
                  }
                  current.updateFraming(
                    {
                      straighten_angle: Math.round(res.straighten_angle * 10) / 10,
                      perspective_vertical: Math.round(res.perspective_vertical),
                    },
                    tr("brushFramingPanel.aiLevelAndPerspective"),
                  );
                  current.onNotice?.(
                    tr("brushFramingPanel.aiStraightenLevelVertical", { value: res.straighten_angle >= 0 ? "+" : "", value2: res.straighten_angle.toFixed(1), value3: res.perspective_vertical >= 0 ? "+" : "", value4: Math.round(res.perspective_vertical) }),
                  );
                } catch (err) {
                  if (controller.signal.aborted) return;
                  latestRef.current.onNotice?.(tr("brushFramingPanel.autoStraightenFailed", { value: err instanceof Error ? err.message : String(err) }));
                } finally {
                  if (uprightAbortRef.current === controller) {
                    uprightAbortRef.current = null;
                    setUprightBusy(false);
                  }
                }
              }}
            >
              <Sparkles size={12} />
              {uprightBusy ? tr("editWorkbench.analyzing") : tr("brushFramingPanel.aiStraighten")}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => {
                const resetFraming = {
                  ...normalizeFraming(defaultSettings.framing),
                  ...(activeFraming.lens_distortion !== undefined
                    ? { lens_distortion: activeFraming.lens_distortion }
                    : {}),
                };
                if (cropMode && onDraftFramingChange) {
                  onDraftFramingChange(resetFraming);
                  return;
                }
                onChange({
                  ...recipe,
                  adjustments: { ...settings, framing: resetFraming },
                }, tr("brushFramingPanel.resetCrop"));
              }}
            >
              {tr("brushFramingPanel.resetFraming")}
            </button>
          </div>
          <OpticalSlider
            label={tr("brushFramingPanel.straighten")}
            min={-45}
            max={45}
            step={0.1}
            scale={1}
            defaultValue={defaultSettings.framing.straighten_angle ?? 0}
            value={activeFraming.straighten_angle ?? 0}
            onChange={(value) => updateFraming({ straighten_angle: Math.round(value * 10) / 10 }, tr("brushFramingPanel.fineStraighten"))}
          />
          <OpticalSlider
            label={tr("brushFramingPanel.horizontalKeystone")}
            min={-100}
            max={100}
            step={1}
            scale={1}
            defaultValue={defaultSettings.framing.perspective_horizontal ?? 0}
            value={activeFraming.perspective_horizontal ?? 0}
            onChange={(value) => updateFraming({ perspective_horizontal: Math.round(value) }, tr("brushFramingPanel.horizontalPerspectiveCorrection"))}
          />
          <OpticalSlider
            label={tr("brushFramingPanel.verticalKeystone")}
            min={-100}
            max={100}
            step={1}
            scale={1}
            defaultValue={defaultSettings.framing.perspective_vertical ?? 0}
            value={activeFraming.perspective_vertical ?? 0}
            onChange={(value) => updateFraming({ perspective_vertical: Math.round(value) }, tr("brushFramingPanel.verticalPerspectiveCorrection"))}
          />
          <div className="edit-subdivider">{tr("brushFramingPanel.idAndBusinessPortraitFramingWith")}</div>
          <IdPhotoPanel
            recipe={recipe}
            inputPath={inputPath}
            activeVirtualCopyId={activeVirtualCopyId}
            outputDir={outputDir}
            previewReady={previewReady}
            cropMode={cropMode}
            draftFraming={draftFraming}
            onDraftFramingChange={onDraftFramingChange}
            onChange={onChange}
            onNotice={onNotice}
          />
        </>
      )}
    </div>
  );
}
