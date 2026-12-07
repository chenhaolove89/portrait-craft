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
    <section className="section-card">
      <div className="section-header-row">
        <div className="section-label">AI Color Match</div>
        <span className="badge">LAB · Reinhard</span>
      </div>
      <label className="field">
        <span>Reference image (optional)</span>
        <input
          type="text"
          aria-label="Reference image"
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
      <div className="empty-muted">Applied after retouching during batch export.</div>
      {match && (
        <>
          <label className="edit-range">
            <span>Match strength</span>
            <output>{Math.round(match.strength * 100)}%</output>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={match.strength}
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
              Protect skin
            </label>
            <label>
              <input
                type="checkbox"
                checked={match.histogram_match}
                onChange={(event) => update({ histogram_match: event.target.checked })}
              />
              Histogram match
            </label>
          </div>
        </>
      )}
    </section>
  );
}
