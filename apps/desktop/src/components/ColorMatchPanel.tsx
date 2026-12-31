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
  const areaLutHint = "局部追色依赖照片蒙版，无法导出为全局 LUT";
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

  const update = (patch: Partial<ColorMatchSettings>, label = "AI 追色") => {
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
        const msg = `已生成并存入 3D LUT 库：「${res.asset.name}」(${res.asset.size}³)`;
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
        const msg = `已导出标准 3D LUT 文件：${link.download}`;
        setExportFeedback(msg);
        latest.onNotice?.(msg);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "导出 3D LUT 失败，请重试。";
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
      if (latest.match) latest.onChange({ ...latest.recipe, color_match: null }, "清除 AI 追色");
      return;
    }
    if (isNetworkOrDevicePath(cleaned)) {
      setPathError("不支持网络、UNC 或设备路径，请重新选择本地参考样片。");
      return;
    }
    setPathError(null);
    setDraftPath(cleaned);
    if (cleaned !== latest.match?.reference_path) {
      update({ reference_path: cleaned }, "设置参考样片");
    }
  };

  async function pickReferenceFile() {
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    setPicking(true);
    try {
      const picked = await open({
        title: "选择参考样片",
        multiple: false,
        directory: false,
        filters: [{
          name: "Images",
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
      const msg = err instanceof Error ? err.message : "无法打开参考样片选择窗口。";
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
          <span>参考样片路径</span>
          <input
            type="text"
            aria-label="参考样片路径"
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
            title="浏览参考图"
            aria-label="浏览参考图"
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
            title="清除参考图"
            aria-label="清除参考图"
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
          <Sparkles size={12} aria-hidden="true" /> 载入并实时预览
        </button>
        <span className={pathError ? "hint-error" : "empty-muted"} role={pathError ? "alert" : undefined}>
          {pathError ?? (match?.reference_path ? "已在实时画布与导出链路中同步生效" : "设置后按回车或点击载入即可实时预览")}
        </span>
      </div>

      {match && (
        <>
          <div className="edit-tabs" role="group" aria-label="追色模式">
            {([
              ["neural_lut", "神经 3D LUT"],
              ["lut_3d", "3D 智能追色"],
              ["reinhard", "经典色彩匹配"],
            ] as const satisfies ReadonlyArray<[ColorMatchMethod, string]>).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={match.method === mode}
                onClick={() => update({ method: mode }, `追色模式：${label}`)}
              >
                {label}
              </button>
            ))}
          </div>
          {split ? (
            <>
              <OpticalSlider
                label="影调强度"
                min={0}
                max={1}
                step={0.01}
                defaultValue={0.75}
                suffix="%"
                value={tone}
                onChange={(val) => changeStrengths(val, color, true, "追色影调强度")}
              />
              <OpticalSlider
                label="色彩强度"
                min={0}
                max={1}
                step={0.01}
                defaultValue={0.75}
                suffix="%"
                value={color}
                onChange={(val) => changeStrengths(tone, val, true, "追色色彩强度")}
              />
            </>
          ) : (
            <OpticalSlider
              label="追色强度"
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.75}
              suffix="%"
              value={match.strength}
              onChange={(val) => update({ strength: val }, "追色强度")}
            />
          )}
          <div className="edit-checks">
            <label title={split ? "取消后按影调与色彩的平均强度合并" : "分别调整影调和色彩强度"}>
              <input
                type="checkbox"
                checked={split}
                onChange={(event) => changeStrengths(
                  tone, color, event.target.checked, event.target.checked ? "分开调节追色" : "合并追色强度",
                )}
              />
              分开调节
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.protect_skin}
                onChange={(event) => update({ protect_skin: event.target.checked }, "追色肤色保护")}
              />
              保护肤色
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.histogram_match}
                onChange={(event) => update({ histogram_match: event.target.checked }, "追色直方图匹配")}
              />
              匹配直方图
            </label>
            <label>
              <input
                type="checkbox"
                checked={regional}
                onChange={(event) => update(
                  { region_match: event.target.checked, match_area: "all" }, "人物与背景分区追色",
                )}
              />
              人物与背景分区追色
            </label>
          </div>
          {regional && (
            <div className="edit-tabs" role="group" aria-label="追色范围">
              {([
                ["all", "全部"],
                ["subject", "仅人物"],
                ["background", "仅背景"],
              ] as const).map(([area, label]) => (
                <button
                  key={area}
                  type="button"
                  aria-pressed={matchArea === area}
                  onClick={() => update({ match_area: area, region_match: true }, "追色范围 · " + label)}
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
              title={limited ? areaLutHint : "将全局追色存入 LUT 库，不含肤色和分区蒙版"}
              onClick={() => void handleExportLut(true)}
            >
              <BookmarkPlus size={12} aria-hidden="true" />
              {exportBusy ? "生成中…" : "存入 LUT 库"}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={limited || exportBusy || !match.reference_path.trim()}
              title={limited ? areaLutHint : "导出全局追色为标准 .cube 文件，不含肤色和分区蒙版"}
              onClick={() => void handleExportLut(false)}
            >
              <Download size={12} aria-hidden="true" /> 导出 .cube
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
