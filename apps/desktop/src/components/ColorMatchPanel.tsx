import { useEffect, useState } from "react";
import type { CSSProperties } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { FolderOpen, Sparkles, X } from "lucide-react";
import { isNetworkOrDevicePath } from "../services/recipes";
import type { ColorMatchSettings, WorkbenchRecipe } from "../types/api";

interface ColorMatchPanelProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
}

export function ColorMatchPanel({ recipe, onChange }: ColorMatchPanelProps) {
  const match = recipe.color_match;
  const [draftPath, setDraftPath] = useState(match?.reference_path ?? "");
  const [picking, setPicking] = useState(false);
  const [pathError, setPathError] = useState<string | null>(null);

  useEffect(() => {
    setDraftPath(match?.reference_path ?? "");
    setPathError(null);
  }, [match?.reference_path]);

  useEffect(() => {
    setDraftPath(match?.reference_path ?? "");
  }, [match?.reference_path]);

  const update = (patch: Partial<ColorMatchSettings>, label = "AI 参考仿色") => {
    onChange(
      {
        ...recipe,
        color_match: {
          reference_path: draftPath.trim(),
          strength: 0.75,
          histogram_match: false,
          protect_skin: true,
          region_match: false,
          method: "reinhard",
          ...match,
          ...patch,
        },
      },
      label,
    );
  };

  const applyPath = (rawPath: string) => {
    const cleaned = rawPath.trim().replace(/^"(.*)"$/, "$1");
    if (!cleaned) {
      setDraftPath("");
      setPathError(null);
      if (match) onChange({ ...recipe, color_match: null }, "清除参考仿色");
      return;
    }
    if (isNetworkOrDevicePath(cleaned)) {
      setPathError("不支持网络、UNC 或设备路径，请重新选择本地参考照片。");
      return;
    }
    setPathError(null);
    setDraftPath(cleaned);
    if (cleaned !== match?.reference_path) {
      update({ reference_path: cleaned }, "设置参考仿色图");
    }
  };

  async function pickReferenceFile() {
    setPicking(true);
    try {
      const picked = await open({
        title: "选择参考仿色照片",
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
      if (typeof picked === "string" && picked) applyPath(picked);
    } finally {
      setPicking(false);
    }
  }

  return (
    <div className="color-match-controls">
      <div className="folder-field">
        <label className="field">
          <span>参考照片路径</span>
          <input
            type="text"
            aria-label="参考照片路径"
            value={draftPath}
            onChange={(event) => setDraftPath(event.target.value)}
            onBlur={() => applyPath(draftPath)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                applyPath(draftPath);
              }
            }}
            placeholder="D:\Photos\Shoot\final-reference.jpg"
          />
        </label>
        {isTauri() && (
          <button
            type="button"
            className="btn btn-secondary btn-icon"
            title="浏览参考图"
            aria-label="浏览参考图"
            disabled={picking}
            onClick={() => void pickReferenceFile()}
          >
            <FolderOpen size={14} />
          </button>
        )}
        {draftPath && (
          <button
            type="button"
            className="btn btn-secondary btn-icon"
            title="清除参考图"
            aria-label="清除参考图"
            onClick={() => applyPath("")}
          >
            <X size={14} />
          </button>
        )}
      </div>

      <div className="color-match-actions-row">
        <button
          type="button"
          className="btn btn-secondary btn-xs"
          disabled={!draftPath.trim() || draftPath.trim() === match?.reference_path}
          onClick={() => applyPath(draftPath)}
        >
          <Sparkles size={12} /> 载入并实时预览
        </button>
        <span className={pathError ? "hint-error" : "empty-muted"} role={pathError ? "alert" : undefined}>
          {pathError ?? (match?.reference_path ? "已在实时画布与导出链路中同步生效" : "设置后按回车或点击载入即可实时预览")}
        </span>
      </div>

      {match && (
        <>
          <label className={`edit-range ${match.strength > 0 ? "is-active" : ""}`}>
            <span className="range-label-wrap"><span>仿色强度</span></span>
            <output className={match.strength > 0 ? "active-value" : undefined}>{Math.round(match.strength * 100)}%</output>
            <input
              type="range"
              aria-label="仿色强度"
              min={0}
              max={1}
              step={0.05}
              value={match.strength}
              style={{ "--fill-start": "0%", "--fill-end": `${Math.round(match.strength * 100)}%` } as CSSProperties}
              onChange={(event) => update({ strength: Number(event.target.value) }, "仿色强度")}
            />
          </label>
          <div className="edit-checks">
            <label>
              <input
                type="checkbox"
                checked={match.protect_skin}
                onChange={(event) => update({ protect_skin: event.target.checked }, "仿色肤色保护")}
              />
              保护肤色
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.histogram_match}
                onChange={(event) => update({ histogram_match: event.target.checked }, "仿色直方图匹配")}
              />
              匹配直方图
            </label>
            <label>
              <input
                type="checkbox"
                checked={!!match.region_match}
                onChange={(event) => update({ region_match: event.target.checked }, "仿色主体/背景分区")}
              />
              主体/背景分区仿色
            </label>
          </div>
        </>
      )}
    </div>
  );
}
