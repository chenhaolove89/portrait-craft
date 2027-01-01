import { tr } from "../i18n";
import { useEffect } from "react";
import type { Dispatch, MutableRefObject, SetStateAction } from "react";
import type { DodgeBurnEditorState } from "../components/DodgeBurnCanvas";
import type { FrequencySeparationEditorState } from "../components/FrequencySeparationCanvas";
import type { LiquifyEditorState } from "../components/LiquifyCanvas";
import type { LocalEditorState } from "../components/LocalBrushControls";
import type { WorkbenchMode } from "../components/WorkbenchPanels";
import { getCulling, resolveVisibleLibraryTarget } from "./culling";
import type { CullingPatch, CullingState } from "./culling";
import { withoutManualEdits } from "./manualRepair";
import type { RepairEditorState } from "./manualRepair";
import type { PhotoSelection } from "./photoSelection";
import { syncRecipeFields } from "./recipeSync";
import { extractShortcutContext, resolveEditorKeyDown, resolveLibraryKeyDown } from "./shortcuts";
import type { ZoomMode } from "./viewport";
import type { Framing, FreqSepSoloView, PresetConfig, WorkbenchRecipe } from "../types/api";

export interface UseWorkbenchShortcutsParams {
  mode: WorkbenchMode;
  editPoolEmptyGate?: boolean;
  syncScopeOpen: boolean;
  shortcutsOpen: boolean;
  setShortcutsOpen: Dispatch<SetStateAction<boolean>>;
  visiblePaths: string[];
  previewSource: string;
  recipe: WorkbenchRecipe;
  presets: PresetConfig[];
  culling: CullingState;
  copiedRecipeRef: MutableRefObject<WorkbenchRecipe | null>;
  canUndo: boolean;
  canRedo: boolean;
  undo: () => void;
  redo: () => void;
  commit: (next: WorkbenchRecipe, label: string, coalesced?: boolean) => void;
  setSelection: Dispatch<SetStateAction<PhotoSelection | null>>;
  setPreviewPath: Dispatch<SetStateAction<string>>;
  discardPreview: () => void;
  handleCull: (path: string, patch: CullingPatch) => void;
  setEditorFeedback: (message: string | null) => void;
  setHoldingBefore: Dispatch<SetStateAction<boolean>>;
  setPanKeyActive: Dispatch<SetStateAction<boolean>>;
  setZoomMode: Dispatch<SetStateAction<ZoomMode>>;
  setClippingWarning: Dispatch<SetStateAction<boolean>>;
  cropMode: boolean;
  setCropMode: Dispatch<SetStateAction<boolean>>;
  setDraftFraming: Dispatch<SetStateAction<Framing | null>>;
  enterCropMode: () => void;
  confirmCropMode: () => void;
  cancelCropMode: () => void;
  liquifyActive: boolean;
  setLiquifyState: Dispatch<SetStateAction<LiquifyEditorState>>;
  dodgeBurnActive: boolean;
  setDodgeBurnState: Dispatch<SetStateAction<DodgeBurnEditorState>>;
  freqSepActive: boolean;
  freqSepSoloView: FreqSepSoloView;
  setFreqSepState: Dispatch<SetStateAction<FrequencySeparationEditorState>>;
  repairTool: RepairEditorState["tool"];
  setRepairEditor: Dispatch<SetStateAction<RepairEditorState>>;
  localToolActive: boolean;
  localColorRangePicker?: boolean;
  localBrushRefine?: boolean;
  setLocalEditorState: Dispatch<SetStateAction<LocalEditorState>>;
  wbEyedropperActive: boolean;
  setWbEyedropperActive: Dispatch<SetStateAction<boolean>>;
  setBrushFocusRequest: Dispatch<SetStateAction<number>>;
}

export function useWorkbenchShortcuts({
  mode,
  editPoolEmptyGate = false,
  syncScopeOpen,
  shortcutsOpen,
  setShortcutsOpen,
  visiblePaths,
  previewSource,
  recipe,
  presets,
  culling,
  copiedRecipeRef,
  canUndo,
  canRedo,
  undo,
  redo,
  commit,
  setSelection,
  setPreviewPath,
  discardPreview,
  handleCull,
  setEditorFeedback,
  setHoldingBefore,
  setPanKeyActive,
  setZoomMode,
  setClippingWarning,
  cropMode,
  setCropMode,
  setDraftFraming,
  enterCropMode,
  confirmCropMode,
  cancelCropMode,
  liquifyActive,
  setLiquifyState,
  dodgeBurnActive,
  setDodgeBurnState,
  freqSepActive,
  freqSepSoloView,
  setFreqSepState,
  repairTool,
  setRepairEditor,
  localToolActive,
  localColorRangePicker = false,
  localBrushRefine = false,
  setLocalEditorState,
  wbEyedropperActive,
  setWbEyedropperActive,
  setBrushFocusRequest,
}: UseWorkbenchShortcutsParams) {
  useEffect(() => {
    const isTextEntryTarget = (el: HTMLElement): boolean => {
      if (el.isContentEditable) return true;
      if (el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
      if (el.tagName === "INPUT") {
        const type = (el as HTMLInputElement).type?.toLowerCase() || "text";
        return !["range", "checkbox", "radio", "button", "submit", "reset", "color"].includes(type);
      }
      return false;
    };

    const hasAnyOpenModal = (): boolean => {
      if (syncScopeOpen || shortcutsOpen) return true;
      if (typeof document === "undefined") return false;
      return Boolean(document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]'));
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      const inAssistant = target instanceof HTMLElement && !!target.closest("#workbench-assistant");
      const modalOpen = hasAnyOpenModal();
      const key = event.key.toLowerCase();
      const editGateBlocked = mode === "edit" && editPoolEmptyGate;

      if ((event.ctrlKey || event.metaKey) && !event.altKey && !modalOpen && !editGateBlocked) {
        if (target instanceof HTMLElement && isTextEntryTarget(target)) return;
        if (inAssistant) return;
        if (key === "a" && !event.shiftKey && mode !== "delivery" && visiblePaths.length) {
          if (target instanceof HTMLElement && target.tagName === "INPUT") return;
          event.preventDefault();
          setSelection({ paths: visiblePaths, anchor: previewSource || visiblePaths[0] });
          return;
        } else if (key === "c" && event.shiftKey && previewSource && mode !== "delivery") {
          event.preventDefault();
          copiedRecipeRef.current = structuredClone({
            ...recipe,
            adjustments: withoutManualEdits(recipe.adjustments),
          });
          setEditorFeedback(tr("useWorkbenchShortcuts.copiedEditsWithoutPerPhotoBrushes"));
          return;
        } else if (key === "v" && event.shiftKey && previewSource && mode !== "delivery") {
          event.preventDefault();
          if (!copiedRecipeRef.current) {
            setEditorFeedback(tr("useWorkbenchShortcuts.noEditsCopiedYetPressCtrl"));
            return;
          }
          const childSafePresets = new Set(presets.filter((preset) => preset.child_safe).map((preset) => preset.name));
          const pasted = syncRecipeFields(
            recipe,
            copiedRecipeRef.current,
            ["presetBase", "skinAndWhitening", "wrinklesAndDetails", "reshape", "colorAndRegions"],
            undefined,
            { childSafePresets },
          );
          if (pasted !== recipe) {
            commit(pasted, tr("useWorkbenchShortcuts.pasteEdits"), false);
          }
          setEditorFeedback(tr("useWorkbenchShortcuts.pastedEditsToTheCurrentPhoto"));
          return;
        } else if (key === "z" && !event.shiftKey && canUndo) {
          event.preventDefault();
          undo();
          return;
        } else if ((key === "y" || (key === "z" && event.shiftKey)) && canRedo) {
          event.preventDefault();
          redo();
          return;
        }
      }

      if (inAssistant) return;
      const otherModalOpen = modalOpen && !shortcutsOpen;
      const ctx = extractShortcutContext(target, modalOpen, mode);
      if (mode === "library") {
        const libAction = resolveLibraryKeyDown(event, ctx);
        if (!libAction) return;
        switch (libAction.type) {
          case "toggle_shortcuts_help":
            if (otherModalOpen) return;
            event.preventDefault();
            setShortcutsOpen((open) => !open);
            break;
          case "flag": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            const nextFlag = cur.flag === libAction.flag && libAction.flag !== "none" ? "none" : libAction.flag;
            handleCull(targetPath, { flag: nextFlag });
            break;
          }
          case "rating": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            handleCull(targetPath, { rating: cur.rating === libAction.rating ? 0 : libAction.rating });
            break;
          }
          case "color_label": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            handleCull(targetPath, {
              color_label: cur.color_label === libAction.colorLabel ? "none" : libAction.colorLabel,
            });
            break;
          }
          case "navigate": {
            if (!visiblePaths.length) return;
            event.preventDefault();
            const idx = visiblePaths.indexOf(previewSource);
            const nextIdx = idx < 0
              ? 0
              : (idx + libAction.delta + visiblePaths.length) % visiblePaths.length;
            const nextPath = visiblePaths[nextIdx];
            if (nextPath && nextPath !== previewSource) {
              setSelection(null);
              setPreviewPath(nextPath);
              discardPreview();
            }
            break;
          }
        }
        return;
      }

      const action = resolveEditorKeyDown(event, ctx);
      if (!action) return;
      if (editGateBlocked && action.type !== "toggle_shortcuts_help") return;
      switch (action.type) {
        case "toggle_shortcuts_help":
          if (otherModalOpen) return;
          event.preventDefault();
          setShortcutsOpen((open) => !open);
          break;
        case "hold_before_start":
          event.preventDefault();
          setHoldingBefore(true);
          break;
        case "hold_pan_start":
          event.preventDefault();
          setPanKeyActive(true);
          break;
        case "zoom":
          event.preventDefault();
          setZoomMode(action.mode);
          break;
        case "toggle_clipping_warning":
          event.preventDefault();
          setClippingWarning((enabled) => !enabled);
          break;
        case "tool":
          event.preventDefault();
          if (action.tool === "crop") {
            if (cropMode) confirmCropMode();
            else enterCropMode();
          } else if (action.tool === "liquify") {
            setCropMode(false);
            setDraftFraming(null);
            setWbEyedropperActive(false);
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
            setLiquifyState((current) => ({ ...current, active: !current.active }));
          } else if (action.tool === "frequency_separation") {
            setCropMode(false);
            setDraftFraming(null);
            setWbEyedropperActive(false);
            setLiquifyState((current) => ({ ...current, active: false }));
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
            setFreqSepState((current) => ({
              ...current,
              active: !current.active,
              ...(current.active ? { soloView: "composite" as FreqSepSoloView } : {}),
            }));
            setBrushFocusRequest((n) => n + 1);
          } else if (action.tool === "eyedropper") {
            setCropMode(false);
            setDraftFraming(null);
            setLiquifyState((current) => ({ ...current, active: false }));
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
            setWbEyedropperActive((active) => !active);
          }
          break;
        case "brush_size":
          event.preventDefault();
          if (liquifyActive) {
            setLiquifyState((current) => ({
              ...current,
              radius: Math.round(Math.max(0.008, Math.min(0.28, current.radius + action.delta * 0.01)) * 1000) / 1000,
            }));
          } else if (dodgeBurnActive) {
            setDodgeBurnState((current) => ({
              ...current,
              radius: Math.round(Math.max(0.004, Math.min(0.28, current.radius + action.delta * 0.008)) * 1000) / 1000,
            }));
          } else if (freqSepActive) {
            setFreqSepState((current) => {
              const maxR = current.tool === "high_clone" || current.tool === "high_heal" ? 0.25 : 0.30;
              const stepR = current.tool === "high_clone" || current.tool === "high_heal" ? 0.004 : 0.008;
              return {
                ...current,
                radius: Math.round(Math.max(0.004, Math.min(maxR, current.radius + action.delta * stepR)) * 1000) / 1000,
              };
            });
          } else if (repairTool) {
            setRepairEditor((current) => ({
              ...current,
              brush: {
                ...current.brush,
                size: Math.round(Math.max(0.005, Math.min(0.35, current.brush.size + action.delta * 0.005)) * 1000) / 1000,
              },
            }));
          } else if (localToolActive) {
            setLocalEditorState((current) => ({
              ...current,
              brush: {
                ...current.brush,
                size: Math.round(Math.max(0.005, Math.min(0.35, current.brush.size + action.delta * 0.01)) * 1000) / 1000,
              },
            }));
          }
          break;
        case "cancel_active_tool":
          if (cropMode) {
            event.preventDefault();
            cancelCropMode();
          } else if (liquifyActive) {
            event.preventDefault();
            setLiquifyState((current) => ({ ...current, active: false }));
          } else if (dodgeBurnActive) {
            event.preventDefault();
            setDodgeBurnState((current) => ({ ...current, active: false }));
          } else if (freqSepActive || freqSepSoloView !== "composite") {
            event.preventDefault();
            setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
          } else if (wbEyedropperActive) {
            event.preventDefault();
            setWbEyedropperActive(false);
          } else if (repairTool || localToolActive || localColorRangePicker || localBrushRefine) {
            event.preventDefault();
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
          }
          break;
        case "confirm_active_tool":
          if (cropMode) {
            event.preventDefault();
            confirmCropMode();
          }
          break;
        case "navigate": {
          if (visiblePaths.length <= 1) return;
          event.preventDefault();
          const idx = visiblePaths.indexOf(previewSource);
          const nextIdx = idx < 0
            ? 0
            : (idx + action.delta + visiblePaths.length) % visiblePaths.length;
          const nextPath = visiblePaths[nextIdx];
          if (nextPath && nextPath !== previewSource) {
            setSelection(null);
            setPreviewPath(nextPath);
            discardPreview();
          }
          break;
        }
      }
    };

    const handleKeyUp = (event: KeyboardEvent) => {
      if (event.key === "\\" || event.code === "Backslash") setHoldingBefore(false);
      if (event.code === "Space") setPanKeyActive(false);
    };

    const handleWindowBlur = () => {
      setHoldingBefore(false);
      setPanKeyActive(false);
    };

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);
    window.addEventListener("blur", handleWindowBlur);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
      window.removeEventListener("blur", handleWindowBlur);
    };
  }, [
    cancelCropMode,
    canRedo,
    canUndo,
    commit,
    confirmCropMode,
    copiedRecipeRef,
    cropMode,
    culling,
    discardPreview,
    dodgeBurnActive,
    editPoolEmptyGate,
    enterCropMode,
    freqSepActive,
    freqSepSoloView,
    handleCull,
    liquifyActive,
    localBrushRefine,
    localColorRangePicker,
    localToolActive,
    mode,
    presets,
    previewSource,
    recipe,
    redo,
    repairTool,
    setBrushFocusRequest,
    setClippingWarning,
    setCropMode,
    setDodgeBurnState,
    setDraftFraming,
    setEditorFeedback,
    setFreqSepState,
    setHoldingBefore,
    setLiquifyState,
    setLocalEditorState,
    setPanKeyActive,
    setPreviewPath,
    setRepairEditor,
    setSelection,
    setShortcutsOpen,
    setWbEyedropperActive,
    setZoomMode,
    shortcutsOpen,
    syncScopeOpen,
    undo,
    visiblePaths,
    wbEyedropperActive,
  ]);
}
