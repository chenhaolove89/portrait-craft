import type { CSSProperties } from "react";
import type { ColorMatchSettings, WorkbenchRecipe } from "../types/api";

interface ColorMatchPanelProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe) => void;
}

export function ColorMatchPanel({ recipe, onChange }: ColorMatchPanelProps) {
  const match = recipe.color_match;
  const update = (patch: Partial<ColorMatchSettings>) => {
    onChange({
      ...recipe,
      color_match: {
        reference_path: "",
        strength: 0.75,
        histogram_match: false,
        protect_skin: true,
        method: "reinhard",
        ...match,
        ...patch,
      },
    });
  };

  return (
    <div className="color-match-controls">
      <label className="field">
        <span>参考照片路径</span>
        <input
          type="text"
          aria-label="参考照片路径"
          value={match?.reference_path ?? ""}
          onChange={(event) => {
            const referencePath = event.target.value;
            if (!referencePath) {
              onChange({ ...recipe, color_match: null });
            } else {
              update({ reference_path: referencePath });
            }
          }}
          placeholder="D:\Photos\Shoot\final-reference.jpg"
        />
      </label>
      <div className="empty-muted">仿色在导出时应用。</div>
      {match && (
        <>
          <label className={`edit-range ${match.strength > 0 ? "is-active" : ""}`}>
            <span className="range-label-wrap"><span>仿色强度</span></span>
            <output className={match.strength > 0 ? "active-value" : undefined}>{Math.round(match.strength * 100)}%</output>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={match.strength}
              style={{ "--fill-start": "0%", "--fill-end": `${Math.round(match.strength * 100)}%` } as CSSProperties}
              onChange={(event) => update({ strength: Number(event.target.value) })}
            />
          </label>
          <div className="edit-checks">
            <label>
              <input
                type="checkbox"
                checked={match.protect_skin}
                onChange={(event) => update({ protect_skin: event.target.checked })}
              />
              保护肤色
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.histogram_match}
                onChange={(event) => update({ histogram_match: event.target.checked })}
              />
              匹配直方图
            </label>
            <label>
              <input
                type="checkbox"
                checked={!!match.region_match}
                onChange={(event) => update({ region_match: event.target.checked })}
              />
              主体/背景分区仿色
            </label>
          </div>
        </>
      )}
    </div>
  );
}
