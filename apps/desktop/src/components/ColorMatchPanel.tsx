import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { BookmarkPlus, Download, FolderOpen, Sparkles, X } from "lucide-react";
import { exportColorMatchLut } from "../services/client";
import { isNetworkOrDevicePath, setColorMatchStrengths } from "../services/recipes";
import type { ColorMatchMethod, ColorMatchSettings, LutAsset, WorkbenchRecipe } from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

interface ColorMatchPanelProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  inputPath?: string;
  activeVirtualCopyId?: string;
  onNotice?: (message: string) => void;
  onLutSaved?: (asset: LutAsset) => void;
}

export function ColorMatchPanel({
  recipe,
  onChange,
  inputPath,
  activeVirtualCopyId,
  onNotice,
  onLutSaved,
}: ColorMatchPanelProps) {
  const match = recipe.color_match;
  const matchArea = match?.match_area ?? "all";
  const limited = matchArea !== "all";
  const regional = limited || !!match?.region_match;
  const areaLutHint = tr("colorMatchPanel.localColorMatchingUsesPhotoMasks");
  const split = match?.tone_strength != null || match?.color_strength != null;
  const tone = match?.tone_strength ?? match?.strength ?? 0.75;
  const color = match?.color_strength ?? match?.strength ?? 0.75;
  const [draftPath, setDraftPath] = useState(match?.reference_path ?? "");
  const [picking, setPicking] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const exportId = useRef(0);
  const [exportError, setExportError] = useState<string | null>(null);
  const [pathError, setPathError] = useState<string | null>(null);
  const [exportFeedback, setExportFeedback] = useState<string | null>(null);
  const latestRef = useRef({
    recipe,
    match,
    onChange,
    onNotice,
    onLutSaved,
    inputPath,
    activeVirtualCopyId,
  });
  latestRef.current = {
    recipe,
    match,
    onChange,
    onNotice,
    onLutSaved,
    inputPath,
    activeVirtualCopyId,
  };

  useEffect(() => {
    setDraftPath(match?.reference_path ?? "");
    setPathError(null);
  }, [inputPath, activeVirtualCopyId, match?.reference_path]);

  useEffect(() => {
    setExportFeedback(null);
    setExportError(null);
    return () => {
      exportId.current += 1;
    };
  }, [inputPath, activeVirtualCopyId, recipe]);

  const update = (patch: Partial<ColorMatchSettings>, label = tr("colorMatchPanel.aiColorMatch")) => {
    const latest = latestRef.current;
    latest.onChange(
      {
        ...latest.recipe,
        color_match: {
          reference_path: draftPath.trim(),
          strength: 0.75,
          histogram_match: false,
          protect_skin: true,
          region_match: false,
          method: latest.match?.method ?? "lut_3d",
          ...latest.match,
          ...patch,
        },
      },
      label,
    );
  };

  const changeStrengths = (nextTone: number, nextColor: number, separate: boolean, label: string) => {
    const latest = latestRef.current;
    if (!latest.match) return;
    const next = setColorMatchStrengths(latest.match, { tone: nextTone, color: nextColor, split: separate });
    latest.onChange({ ...latest.recipe, color_match: next }, label);
  };

  async function handleExportLut(saveToLibrary: boolean) {
    if (!match || limited || !match.reference_path.trim() || exportBusy) return;
    const reqPath = inputPath;
    const pendingId = ++exportId.current;
    const isCurrent = () =>
      pendingId === exportId.current &&
      latestRef.current.recipe === recipe &&
      latestRef.current.inputPath === inputPath &&
      latestRef.current.activeVirtualCopyId === activeVirtualCopyId;
    setExportError(null);
    setExportBusy(true);
    setPathError(null);
    setExportFeedback(null);
    try {
      const res = await exportColorMatchLut({
        color_match: match,
        source_recipe: recipe,
        input_path: reqPath?.trim() || null,
        save_to_library: saveToLibrary,
      });
      const latest = latestRef.current;
      if (saveToLibrary && res.asset) {
        window.dispatchEvent(new CustomEvent("portrait-craft:luts-changed"));
        if (!isCurrent()) return;
        latest.onLutSaved?.(res.asset);
        const msg = tr("colorMatchPanel.savedToTheLutLibrary", { name: res.asset.name, count: res.asset.size });
        setExportFeedback(msg);
        latest.onNotice?.(msg);
      } else {
        const blob = new Blob([res.cube_content], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = res.filename || "ai_color_match.cube";
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        if (!isCurrent()) return;
        const msg = tr("colorMatchPanel.exported3dLut", { download: link.download });
        setExportFeedback(msg);
        latest.onNotice?.(msg);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : tr("colorMatchPanel.lutExportFailedTryAgain");
      const latest = latestRef.current;
      if (!isCurrent()) return;
      setExportError(msg);
      latest.onNotice?.(msg);
    } finally {
      setExportBusy(false);
    }
  }

  const applyPath = (rawPath: string) => {
    const latest = latestRef.current;
    const cleaned = rawPath.trim().replace(/^"(.*)"$/, "$1").trim();
    if (!cleaned) {
      setDraftPath("");
      setPathError(null);
      setExportFeedback(null);
      if (latest.match) latest.onChange({ ...latest.recipe, color_match: null }, tr("colorMatchPanel.clearAiMatch"));
      return;
    }
    if (isNetworkOrDevicePath(cleaned)) {
      setPathError(tr("colorMatchPanel.networkUncAndDevicePathsAre"));
      return;
    }
    setPathError(null);
    setDraftPath(cleaned);
    if (cleaned !== latest.match?.reference_path) {
      update({ reference_path: cleaned }, tr("colorMatchPanel.setReference"));
    }
  };

  async function pickReferenceFile() {
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    setPicking(true);
    try {
      const picked = await open({
        title: tr("colorMatchPanel.selectReference"),
        multiple: false,
        directory: false,
        filters: [{
          name: tr("colorMatchPanel.images"),
          extensions: [
            "jpg", "jpeg", "png", "webp", "heic", "heif", "tif", "tiff",
            "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2",
          ],
        }],
      });
      if (
        latestRef.current.inputPath !== reqPath ||
        latestRef.current.activeVirtualCopyId !== reqCopyId
      ) {
        return;
      }
      if (typeof picked === "string" && picked) applyPath(picked);
    } catch (err) {
      const msg = err instanceof Error ? err.message : tr("centerViewport.couldNotOpenTheReferencePicker");
      if (
        latestRef.current.inputPath === reqPath &&
        latestRef.current.activeVirtualCopyId === reqCopyId
      ) {
        setPathError(msg);
      }
      latestRef.current.onNotice?.(msg);
    } finally {
      setPicking(false);
    }
  }

  return (
    <div className="color-match-controls">
      <div className="folder-field">
        <label className="field">
          <span>{tr("colorMatchPanel.referencePath")}</span>
          <input
            type="text"
            aria-label={tr("colorMatchPanel.referencePath")}
            value={draftPath}
            onChange={(event) => setDraftPath(event.target.value)}
            onBlur={() => applyPath(draftPath)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                applyPath(draftPath);
              }
            }}
            placeholder="D:\Photos\Shoot\final-reference.jpg…"
          />
        </label>
        {isTauri() && (
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title={tr("colorMatchPanel.browseReferences")}
            aria-label={tr("colorMatchPanel.browseReferences")}
            disabled={picking}
            onClick={() => void pickReferenceFile()}
          >
            <FolderOpen size={14} aria-hidden="true" />
          </button>
        )}
        {draftPath && (
          <button
            type="button"
            className="btn btn-glass btn-icon"
            title={tr("centerViewport.clearReference")}
            aria-label={tr("centerViewport.clearReference")}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => applyPath("")}
          >
            <X size={14} aria-hidden="true" />
          </button>
        )}
      </div>

      <div className="color-match-actions-row">
        <button
          type="button"
          className="btn btn-glass btn-xs"
          disabled={!draftPath.trim() || draftPath.trim() === match?.reference_path}
          onClick={() => applyPath(draftPath)}
        >
          <Sparkles size={12} aria-hidden="true" /> {tr("colorMatchPanel.loadAndPreview")}
        </button>
        <span className={pathError ? "hint-error" : "empty-muted"} role={pathError ? "alert" : undefined}>
          {pathError ?? (match?.reference_path ? tr("colorMatchPanel.appliedToPreviewAndExport") : tr("colorMatchPanel.pressEnterOrLoadToPreview"))}
        </span>
      </div>

      {match && (
        <>
          <div className="edit-tabs" role="group" aria-label={tr("colorMatchPanel.matchMode")}>
            {([
              ["neural_lut", tr("colorMatchPanel.neural3dLut")],
              ["lut_3d", tr("colorMatchPanel.smart3dMatch")],
              ["reinhard", tr("colorMatchPanel.classicMatch")],
            ] as const satisfies ReadonlyArray<[ColorMatchMethod, string]>).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={match.method === mode}
                onClick={() => update({ method: mode }, tr("colorMatchPanel.matchMode2", { label }))}
              >
                {label}
              </button>
            ))}
          </div>
          {split ? (
            <>
              <OpticalSlider
                label={tr("colorMatchPanel.toneStrength")}
                min={0}
                max={1}
                step={0.01}
                defaultValue={0.75}
                suffix="%"
                value={tone}
                onChange={(val) => changeStrengths(val, color, true, tr("colorMatchPanel.matchTones"))}
              />
              <OpticalSlider
                label={tr("colorMatchPanel.colorStrength")}
                min={0}
                max={1}
                step={0.01}
                defaultValue={0.75}
                suffix="%"
                value={color}
                onChange={(val) => changeStrengths(tone, val, true, tr("colorMatchPanel.matchColors"))}
              />
            </>
          ) : (
            <OpticalSlider
              label={tr("colorMatchPanel.matchStrength")}
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.75}
              suffix="%"
              value={match.strength}
              onChange={(val) => update({ strength: val }, tr("colorMatchPanel.matchStrength"))}
            />
          )}
          <div className="edit-checks">
            <label title={split ? tr("colorMatchPanel.turnOffToAverageToneAnd") : tr("colorMatchPanel.adjustToneAndColorSeparately")}>
              <input
                type="checkbox"
                checked={split}
                onChange={(event) => changeStrengths(
                  tone, color, event.target.checked, event.target.checked ? tr("colorMatchPanel.splitMatching") : tr("colorMatchPanel.linkMatchStrengths"),
                )}
              />
              {tr("colorMatchPanel.separate")}
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.protect_skin}
                onChange={(event) => update({ protect_skin: event.target.checked }, tr("colorMatchPanel.skinProtectionDuringMatching"))}
              />
              {tr("colorMatchPanel.protectSkinTones")}
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.histogram_match}
                onChange={(event) => update({ histogram_match: event.target.checked }, tr("colorMatchPanel.matchColorHistograms"))}
              />
              {tr("colorMatchPanel.matchHistogram")}
            </label>
            <label>
              <input
                type="checkbox"
                checked={regional}
                onChange={(event) => update(
                  { region_match: event.target.checked, match_area: "all" }, tr("colorMatchPanel.matchSubjectAndBackgroundSeparately"),
                )}
              />
              {tr("colorMatchPanel.matchSubjectAndBackgroundSeparately")}
            </label>
          </div>
          {regional && (
            <div className="edit-tabs" role="group" aria-label={tr("colorMatchPanel.matchArea")}>
              {([
                ["all", tr("aiModelCenterDialog.all")],
                ["subject", tr("colorMatchPanel.subjectOnly")],
                ["background", tr("colorMatchPanel.backgroundOnly")],
              ] as const).map(([area, label]) => (
                <button
                  key={area}
                  type="button"
                  aria-pressed={matchArea === area}
                  onClick={() => update({ match_area: area, region_match: true }, tr("colorMatchPanel.matchArea2") + " " + label)}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <div className="color-match-actions-row">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={limited || exportBusy || !match.reference_path.trim()}
              title={limited ? areaLutHint : tr("colorMatchPanel.saveGlobalMatchWithoutSkinOr")}
              onClick={() => void handleExportLut(true)}
            >
              <BookmarkPlus size={12} aria-hidden="true" />
              {exportBusy ? tr("colorMatchPanel.generating") : tr("colorMatchPanel.saveToLutLibrary")}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={limited || exportBusy || !match.reference_path.trim()}
              title={limited ? areaLutHint : tr("colorMatchPanel.exportGlobalCubeWithoutSkinOr")}
              onClick={() => void handleExportLut(false)}
            >
              <Download size={12} aria-hidden="true" /> {tr("colorMatchPanel.exportCube")}
            </button>
          </div>
          {exportError && <div className="hint-error" role="alert">{exportError}</div>}
          {exportFeedback && (
            <div className="empty-muted" role="status">{exportFeedback}</div>
          )}
        </>
      )}
    </div>
  );
}
