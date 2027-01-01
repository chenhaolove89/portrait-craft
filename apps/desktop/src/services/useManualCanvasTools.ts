import { tr } from "../i18n";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { DodgeBurnEditorState } from "../components/DodgeBurnCanvas";
import { DEFAULT_FREQ_SEP_STATE } from "../components/FrequencySeparationCanvas";
import type { FrequencySeparationEditorState } from "../components/FrequencySeparationCanvas";
import type { LiquifyEditorState } from "../components/LiquifyCanvas";
import type { LocalEditorState } from "../components/LocalBrushControls";
import { sampleLocalColor, sampleWhiteBalance } from "./client";
import { normalizeFraming } from "./framing";
import { createLocalLayer, defaultRangeMask, updateLocalLayer } from "./local";
import type { RepairEditorState } from "./manualRepair";
import { defaultFrequencySeparation } from "./recipes";
import type { ZoomMode } from "./viewport";
import type {
  BrushStroke,
  DodgeBurnStroke,
  Framing,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FrequencySeparationSettings,
  LocalAdjustment,
  ManualLiquifyStroke,
  SourcePoint,
  WorkbenchRecipe,
} from "../types/api";

export type QuickToolKind =
  | "hand"
  | "heal"
  | "protect"
  | "dodge_burn"
  | "frequency_separation"
  | "local"
  | "crop"
  | "liquify"
  | "eyedropper";

export interface UseManualCanvasToolsParams {
  recipe: WorkbenchRecipe;
  previewSource: string;
  commit: (next: WorkbenchRecipe, label: string, coalesced?: boolean) => void;
  setZoomMode: (mode: ZoomMode) => void;
  setEditorFeedback: (message: string | null) => void;
}

export function useManualCanvasTools({
  recipe,
  previewSource,
  commit,
  setZoomMode,
  setEditorFeedback,
}: UseManualCanvasToolsParams) {
  const [brushFocusRequest, setBrushFocusRequest] = useState(0);
  const [localEditorState, setLocalEditorState] = useState<LocalEditorState>({
    layerId: null,
    toolActive: false,
    showMask: true,
    brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
    pressureSensitivity: 0.85,
  });
  const [repairEditor, setRepairEditor] = useState<RepairEditorState>({
    tool: null,
    brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
    cloneSource: null,
    showMask: true,
    healEngine: "cv",
    pressureSensitivity: 0.85,
  });
  const [cropMode, setCropMode] = useState(false);
  const [draftFraming, setDraftFraming] = useState<Framing | null>(null);
  const [liquifyState, setLiquifyState] = useState<LiquifyEditorState>({
    active: false,
    mode: "push",
    radius: 0.06,
    strength: 0.45,
    showFreezeMask: true,
  });
  const [dodgeBurnState, setDodgeBurnState] = useState<DodgeBurnEditorState>({
    active: false,
    mode: "dodge",
    range: "midtones",
    radius: 0.04,
    feather: 0.65,
    flow: 0.35,
    showOverlay: true,
    pressureSensitivity: 0.85,
  });
  const [freqSepState, setFreqSepState] = useState<FrequencySeparationEditorState>(DEFAULT_FREQ_SEP_STATE);
  const [wbEyedropperActive, setWbEyedropperActive] = useState(false);

  const resetTransientCanvasTools = useCallback(() => {
    setCropMode(false);
    setDraftFraming(null);
    setWbEyedropperActive(false);
  }, []);

  const resetCanvasToolsOnPhotoChange = useCallback(() => {
    setCropMode(false);
    setDraftFraming(null);
    setWbEyedropperActive(false);
    setLocalEditorState((current) => ({
      ...current,
      layerId: null,
      toolActive: false,
      brushRefine: false,
      colorRangePicker: false,
    }));
    setRepairEditor((current) => ({ ...current, cloneSource: null }));
    setFreqSepState((current) => ({
      ...current,
      soloView: "composite",
      cloneSource: null,
      lowSamplePoint: null,
    }));
  }, []);

  const deactivateInteractiveTools = useCallback((options?: { resetFreqSolo?: boolean }) => {
    setCropMode(false);
    setDraftFraming(null);
    setWbEyedropperActive(false);
    setLiquifyState((current) => ({ ...current, active: false }));
    setDodgeBurnState((current) => ({ ...current, active: false }));
    setFreqSepState((current) => ({
      ...current,
      active: false,
      ...(options?.resetFreqSolo ? { soloView: "composite" } : {}),
    }));
    setRepairEditor((current) => ({ ...current, tool: null }));
    setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
  }, []);

  const handleLocalStroke = useCallback((layerId: string, stroke: BrushStroke) => {
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        local_adjustments: updateLocalLayer(
          recipe.adjustments.local_adjustments,
          layerId,
          (layer) => ({ ...layer, strokes: [...layer.strokes, stroke].slice(-64) }),
        ),
      },
    }, stroke.mode === "erase" ? tr("useManualCanvasTools.eraseLocalMask") : tr("useManualCanvasTools.paintLocalMask"), false);
  }, [commit, recipe]);

  const handleLocalUpdateLayer = useCallback((updatedLayer: LocalAdjustment, doCommit: boolean, label: string) => {
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        local_adjustments: updateLocalLayer(
          recipe.adjustments.local_adjustments,
          updatedLayer.id,
          () => updatedLayer,
        ),
      },
    }, label, !doCommit);
  }, [commit, recipe]);

  const rangeAbortRef = useRef<AbortController | null>(null);
  const rangeLayerId = localEditorState.colorRangePicker && localEditorState.toolActive && !cropMode && !wbEyedropperActive
    ? localEditorState.layerId
    : null;

  // A pending pick belongs to one photo, recipe and selected layer. Cancel
  // before a new canvas can accept input, including Escape and undo.
  useLayoutEffect(() => () => {
    rangeAbortRef.current?.abort();
    rangeAbortRef.current = null;
  }, [previewSource, recipe, rangeLayerId, commit]);

  const handlePickRangeColor = useCallback(async (point: SourcePoint, fullResolutionRoi: boolean) => {
    if (!previewSource || !rangeLayerId) return;
    const layers = recipe.adjustments.local_adjustments;
    const selected = layers.find((layer) => layer.id === rangeLayerId);
    if (selected?.range_mask?.mode !== "color") return;
    rangeAbortRef.current?.abort();
    const controller = new AbortController();
    rangeAbortRef.current = controller;
    try {
      const rgb = await sampleLocalColor(
        previewSource, recipe, rangeLayerId, point, fullResolutionRoi, controller.signal,
      );
      if (controller.signal.aborted) return;
      const nextLayers = updateLocalLayer(layers, rangeLayerId, (layer) => ({
        ...layer,
        range_mask: { ...(layer.range_mask ?? defaultRangeMask()), mode: "color", target_rgb: rgb },
      }));
      commit(
        { ...recipe, adjustments: { ...recipe.adjustments, local_adjustments: nextLayers } },
        tr("useManualCanvasTools.sampleColorRange"),
        false,
      );
      setLocalEditorState((current) => ({ ...current, colorRangePicker: false, showMask: true }));
    } catch (err) {
      if (!controller.signal.aborted) {
        setEditorFeedback(err instanceof Error ? err.message : tr("useManualCanvasTools.couldNotSampleColorTryAgain"));
      }
    } finally {
      if (rangeAbortRef.current === controller) rangeAbortRef.current = null;
    }
  }, [commit, previewSource, rangeLayerId, recipe, setEditorFeedback]);

  const updateLocalEditorState = useCallback((patch: Partial<LocalEditorState>) => {
    if (patch.toolActive) {
      setCropMode(false);
      setDraftFraming(null);
      setWbEyedropperActive(false);
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
      setRepairEditor((current) => ({ ...current, tool: null }));
    }
    setLocalEditorState((current) => ({ ...current, ...patch }));
  }, []);

  const updateLiquifyState = useCallback((patch: Partial<LiquifyEditorState>) => {
    setLiquifyState((current) => ({ ...current, ...patch }));
  }, []);

  const handleLiquifyStroke = useCallback((stroke: ManualLiquifyStroke) => {
    const existing = recipe.adjustments.liquify_strokes ?? [];
    if (existing.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_strokes: [...existing, stroke],
      },
    }, stroke.mode === "reconstruct" ? tr("useManualCanvasTools.liquifyReconstructBrush") : tr("useManualCanvasTools.manualLiquifyPush"), false);
  }, [commit, recipe]);

  const handleFreezeStroke = useCallback((stroke: BrushStroke) => {
    const existing = recipe.adjustments.liquify_freeze_strokes ?? [];
    if (existing.length >= 64) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_freeze_strokes: [...existing, stroke],
      },
    }, stroke.mode === "erase" ? tr("useManualCanvasTools.eraseLiquifyFreezeMask") : tr("useManualCanvasTools.paintLiquifyFreezeMask"), false);
  }, [commit, recipe]);

  const handleUndoLiquify = useCallback(() => {
    const existing = recipe.adjustments.liquify_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_strokes: existing.slice(0, -1),
      },
    }, tr("useManualCanvasTools.undoLastLiquifyStroke"), false);
  }, [commit, recipe]);

  const handleUndoFreeze = useCallback(() => {
    const existing = recipe.adjustments.liquify_freeze_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_freeze_strokes: existing.slice(0, -1),
      },
    }, tr("useManualCanvasTools.undoLastFreezeStroke"), false);
  }, [commit, recipe]);

  const handleClearLiquify = useCallback(() => {
    if (!recipe.adjustments.liquify_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, liquify_strokes: [] },
    }, tr("useManualCanvasTools.clearManualLiquify"), false);
  }, [commit, recipe]);

  const handleClearFreeze = useCallback(() => {
    if (!recipe.adjustments.liquify_freeze_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, liquify_freeze_strokes: [] },
    }, tr("useManualCanvasTools.clearLiquifyFreezeMask"), false);
  }, [commit, recipe]);

  const updateDodgeBurnState = useCallback((patch: Partial<DodgeBurnEditorState>) => {
    setDodgeBurnState((current) => ({ ...current, ...patch }));
  }, []);

  const handleDodgeBurnStroke = useCallback((stroke: DodgeBurnStroke) => {
    const existing = recipe.adjustments.dodge_burn_strokes ?? [];
    if (existing.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        dodge_burn_strokes: [...existing, stroke],
      },
    }, stroke.mode === "dodge" ? tr("useManualCanvasTools.dodgeHighlights") : tr("useManualCanvasTools.burnContours"), false);
  }, [commit, recipe]);

  const handleUndoDodgeBurn = useCallback(() => {
    const existing = recipe.adjustments.dodge_burn_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        dodge_burn_strokes: existing.slice(0, -1),
      },
    }, tr("useManualCanvasTools.undoLastDodgeOrBurnStroke"), false);
  }, [commit, recipe]);

  const handleClearDodgeBurn = useCallback(() => {
    if (!recipe.adjustments.dodge_burn_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, dodge_burn_strokes: [] },
    }, tr("useManualCanvasTools.clearAllDodgeAndBurnStrokes"), false);
  }, [commit, recipe]);

  const updateFreqSepState = useCallback((patch: Partial<FrequencySeparationEditorState>) => {
    setFreqSepState((current) => ({ ...current, ...patch }));
  }, []);

  const handleUpdateFreqSepConfig = useCallback((
    patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>,
    label: string,
  ) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: { ...current, ...patch },
      },
    }, label, true);
  }, [commit, recipe]);

  const handleFreqSepLowStroke = useCallback((stroke: FreqSepLowStroke) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (current.low_strokes.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: [...current.low_strokes, stroke],
        },
      },
    }, stroke.mode === "mixer_smooth" ? tr("useManualCanvasTools.lowFrequencyEvenLighting") : tr("useManualCanvasTools.lowFrequencySampleAndBlend"), false);
  }, [commit, recipe]);

  const handleFreqSepHighStroke = useCallback((stroke: FreqSepHighStroke) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (current.high_strokes.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          high_strokes: [...current.high_strokes, stroke],
        },
      },
    }, stroke.mode === "high_clone" ? tr("useManualCanvasTools.highFrequencyCloneStamp") : tr("useManualCanvasTools.highFrequencyBlemishesAndFlyaways"), false);
  }, [commit, recipe]);

  const handleUndoFreqSepLow = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.low_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: current.low_strokes.slice(0, -1),
        },
      },
    }, tr("useManualCanvasTools.undoLastLowFrequencyStroke"), false);
  }, [commit, recipe]);

  const handleUndoFreqSepHigh = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.high_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          high_strokes: current.high_strokes.slice(0, -1),
        },
      },
    }, tr("useManualCanvasTools.undoLastHighFrequencyStroke"), false);
  }, [commit, recipe]);

  const handleClearFreqSep = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.low_strokes.length && !current.high_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: [],
          high_strokes: [],
        },
      },
    }, tr("useManualCanvasTools.clearAllFrequencySeparationStrokes"), false);
  }, [commit, recipe]);

  const enterCropMode = useCallback(() => {
    deactivateInteractiveTools({ resetFreqSolo: true });
    setDraftFraming(normalizeFraming(recipe.adjustments.framing));
    setZoomMode("fit");
    setCropMode(true);
  }, [deactivateInteractiveTools, recipe.adjustments.framing, setZoomMode]);

  const confirmCropMode = useCallback(() => {
    if (draftFraming) {
      commit({
        ...recipe,
        adjustments: {
          ...recipe.adjustments,
          framing: normalizeFraming(draftFraming),
        },
      }, tr("useManualCanvasTools.cropAndPerspectiveCorrection"));
    }
    setCropMode(false);
    setDraftFraming(null);
  }, [commit, draftFraming, recipe]);

  const cancelCropMode = useCallback(() => {
    setCropMode(false);
    setDraftFraming(null);
  }, []);

  const resetDraftCrop = useCallback(() => {
    setDraftFraming(normalizeFraming(null));
  }, []);

  const wbAbortRef = useRef<AbortController | null>(null);
  const wbLatestRef = useRef({ previewSource, recipe, commit });
  wbLatestRef.current = { previewSource, recipe, commit };

  useEffect(() => {
    return () => {
      wbAbortRef.current?.abort();
      wbAbortRef.current = null;
    };
  }, [previewSource]);

  const handleSampleWhiteBalance = useCallback(async (point: SourcePoint) => {
    if (!previewSource) return;
    const reqSource = previewSource;
    wbAbortRef.current?.abort();
    const controller = new AbortController();
    wbAbortRef.current = controller;
    setWbEyedropperActive(false);
    try {
      const sample = await sampleWhiteBalance(reqSource, wbLatestRef.current.recipe, point, "framed", controller.signal);
      const current = wbLatestRef.current;
      if (controller.signal.aborted || current.previewSource !== reqSource) return;
      current.commit({
        ...current.recipe,
        adjustments: {
          ...current.recipe.adjustments,
          color: {
            ...current.recipe.adjustments.color,
            temperature: sample.temperature,
            tint: sample.tint,
          },
        },
      }, tr("useManualCanvasTools.whiteBalanceEyedropper"));
      setEditorFeedback(
        tr("useManualCanvasTools.whiteBalanceSetTemperatureTint", { value: Math.round(sample.temperature * 100), value2: Math.round(sample.tint * 100) }),
      );
    } catch (err) {
      if (controller.signal.aborted) return;
      setEditorFeedback(err instanceof Error ? err.message : tr("useManualCanvasTools.whiteBalanceSamplingFailedTryAgain"));
    } finally {
      if (wbAbortRef.current === controller) {
        wbAbortRef.current = null;
      }
    }
  }, [previewSource, setEditorFeedback]);

  const updateRepairEditor = useCallback((patch: Partial<RepairEditorState>) => {
    if (patch.tool) {
      setCropMode(false);
      setDraftFraming(null);
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
      setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
      setWbEyedropperActive(false);
    }
    setRepairEditor((current) => ({ ...current, ...patch }));
  }, []);

  const handleRepairStroke = useCallback((stroke: BrushStroke) => {
    const { tool, cloneSource } = repairEditor;
    const adjustments = recipe.adjustments;
    if (tool === "skin" || tool === "hairline" || tool === "protect") {
      const current = adjustments.mask_corrections[tool] ?? [];
      if (current.length >= 64) return;
      const mask_corrections = { ...adjustments.mask_corrections, [tool]: [...current, stroke] };
      const label = tool === "protect"
        ? (stroke.mode === "erase" ? tr("useManualCanvasTools.eraseMoleProtection") : tr("useManualCanvasTools.paintMoleProtection"))
        : (stroke.mode === "erase" ? tr("useManualCanvasTools.erasePortraitMask") : tr("useManualCanvasTools.addPortraitMask"));
      commit({ ...recipe, adjustments: { ...adjustments, mask_corrections } }, label, false);
    } else if (tool === "heal" || tool === "clone") {
      if (adjustments.repairs.length >= 64 || (tool === "clone" && !cloneSource)) return;
      const { size, feather, flow, points, pressures } = stroke;
      const repairs: typeof adjustments.repairs = [...adjustments.repairs, {
        kind: tool,
        size,
        feather,
        flow,
        points,
        ...(pressures ? { pressures } : {}),
        source: tool === "clone" ? cloneSource : null,
        engine: tool === "heal" ? "cv" : undefined,
      }];
      commit({ ...recipe, adjustments: { ...adjustments, repairs } }, tool === "heal" ? tr("useManualCanvasTools.healStroke") : tr("useManualCanvasTools.cloneStroke"), false);
    }
  }, [commit, recipe, repairEditor]);

  const undoRepairStroke = useCallback(() => {
    const { tool } = repairEditor;
    if (!tool) return;
    const adjustments = recipe.adjustments;
    if (tool === "skin" || tool === "hairline" || tool === "protect") {
      const current = adjustments.mask_corrections[tool] ?? [];
      if (!current.length) return;
      const mask_corrections = { ...adjustments.mask_corrections, [tool]: current.slice(0, -1) };
      commit({ ...recipe, adjustments: { ...adjustments, mask_corrections } }, tr("useManualCanvasTools.undoLastMaskStroke"), false);
      return;
    }
    const lastIdx = [...adjustments.repairs].map((s) => s.kind).lastIndexOf(tool);
    if (lastIdx < 0) return;
    const repairs = [...adjustments.repairs.slice(0, lastIdx), ...adjustments.repairs.slice(lastIdx + 1)];
    commit({ ...recipe, adjustments: { ...adjustments, repairs } }, tr("useManualCanvasTools.undoLastRepairStroke"), false);
  }, [commit, recipe, repairEditor]);

  const clearRepairStrokes = useCallback(() => {
    const { tool } = repairEditor;
    if (!tool) return;
    const adjustments = recipe.adjustments;
    const cleared = tool === "skin" || tool === "hairline" || tool === "protect"
      ? { ...adjustments, mask_corrections: { ...adjustments.mask_corrections, [tool]: [] } }
      : { ...adjustments, repairs: adjustments.repairs.filter((stroke) => stroke.kind !== tool) };
    commit({ ...recipe, adjustments: cleared }, tr("useManualCanvasTools.clearRepairStrokes"), false);
  }, [commit, recipe, repairEditor]);

  const handleQuickToolAction = useCallback((kind: QuickToolKind) => {
    if (kind === "hand") {
      if (cropMode) confirmCropMode();
      deactivateInteractiveTools({ resetFreqSolo: true });
      return;
    }
    if (kind === "crop") {
      if (cropMode) confirmCropMode();
      else enterCropMode();
      return;
    }
    if (kind === "eyedropper") {
      const next = !wbEyedropperActive;
      deactivateInteractiveTools({ resetFreqSolo: true });
      setWbEyedropperActive(next);
      return;
    }
    deactivateInteractiveTools({ resetFreqSolo: kind !== "frequency_separation" });
    if (kind === "liquify") {
      setLiquifyState((current) => ({ ...current, active: true }));
    } else if (kind === "dodge_burn") {
      setDodgeBurnState((current) => ({ ...current, active: true }));
    } else if (kind === "frequency_separation") {
      setFreqSepState((current) => ({ ...current, active: true }));
    } else if (kind === "protect") {
      setRepairEditor((current) => ({
        ...current,
        tool: "protect",
        showMask: true,
        brush: { ...current.brush, mode: "paint" },
      }));
    } else if (kind === "heal") {
      setRepairEditor((current) => ({
        ...current,
        tool: "heal",
        brush: { ...current.brush, mode: "paint" },
      }));
    } else {
      const existingLayers = recipe.adjustments.local_adjustments;
      const targetLayer = existingLayers.find((layer) => layer.id === localEditorState.layerId) ?? existingLayers[0];
      if (targetLayer) {
        setLocalEditorState((current) => ({ ...current, layerId: targetLayer.id, toolActive: true, showMask: true }));
      } else {
        const created = createLocalLayer(crypto.randomUUID(), existingLayers.length);
        commit({ ...recipe, adjustments: { ...recipe.adjustments, local_adjustments: [created] } }, tr("useManualCanvasTools.newLocalAdjustment"));
        setLocalEditorState((current) => ({ ...current, layerId: created.id, toolActive: true, showMask: true }));
      }
    }
    setBrushFocusRequest((n) => n + 1);
  }, [
    commit,
    confirmCropMode,
    cropMode,
    deactivateInteractiveTools,
    enterCropMode,
    localEditorState.layerId,
    recipe,
    wbEyedropperActive,
  ]);

  return {
    brushFocusRequest,
    setBrushFocusRequest,
    localEditorState,
    setLocalEditorState,
    updateLocalEditorState,
    handleLocalStroke,
    handleLocalUpdateLayer,
    handlePickRangeColor,
    repairEditor,
    setRepairEditor,
    updateRepairEditor,
    handleRepairStroke,
    undoRepairStroke,
    clearRepairStrokes,
    cropMode,
    setCropMode,
    draftFraming,
    setDraftFraming,
    enterCropMode,
    confirmCropMode,
    cancelCropMode,
    resetDraftCrop,
    liquifyState,
    setLiquifyState,
    updateLiquifyState,
    handleLiquifyStroke,
    handleFreezeStroke,
    handleUndoLiquify,
    handleUndoFreeze,
    handleClearLiquify,
    handleClearFreeze,
    dodgeBurnState,
    setDodgeBurnState,
    updateDodgeBurnState,
    handleDodgeBurnStroke,
    handleUndoDodgeBurn,
    handleClearDodgeBurn,
    freqSepState,
    setFreqSepState,
    updateFreqSepState,
    handleUpdateFreqSepConfig,
    handleFreqSepLowStroke,
    handleFreqSepHighStroke,
    handleUndoFreqSepLow,
    handleUndoFreqSepHigh,
    handleClearFreqSep,
    wbEyedropperActive,
    setWbEyedropperActive,
    handleSampleWhiteBalance,
    handleQuickToolAction,
    deactivateInteractiveTools,
    resetTransientCanvasTools,
    resetCanvasToolsOnPhotoChange,
  };
}
