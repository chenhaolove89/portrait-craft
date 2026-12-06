import { useRef, useState } from "react";
import { validateRecipe } from "../services/client";
import { loadRecipes, storeRecipes } from "../services/recipes";
import type { WorkbenchRecipe } from "../types/api";

export function PresetLibrary({
  recipe, onApply,
}: {
  recipe: WorkbenchRecipe;
  onApply: (value: WorkbenchRecipe) => void;
}) {
  const [saved, setSaved] = useState(loadRecipes);
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState("");
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  const [importing, setImporting] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  function remember(label: string, value: WorkbenchRecipe) {
    const updated = [...saved, { name: label, recipe: value }];
    storeRecipes(updated);
    setSaved(updated);
    setSelected(label);
  }

  function save() {
    const label = name.trim();
    if (!label) return;
    if (saved.some((item) => item.name.toLowerCase() === label.toLowerCase())) {
      setError("A preset with this name already exists.");
      return;
    }
    try {
      remember(label, recipe);
      setName("");
      setAdding(false);
      setError("");
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not save this preset.");
    }
  }

  async function importRecipe(file: File) {
    setImporting(true);
    setError("");
    try {
      if (file.size > 128_000) throw new Error("Preset file is too large.");
      const input: unknown = JSON.parse(await file.text());
      if (!input || typeof input !== "object" || !("preset" in input) || typeof input.preset !== "string") {
        throw new Error("Choose a Portrait Craft recipe JSON file.");
      }
      const imported = await validateRecipe(input);
      const title = "name" in input && typeof input.name === "string" ? input.name : file.name.replace(/\.json$/i, "");
      const base = title.trim().slice(0, 60) || imported.preset;
      let label = base;
      for (let index = 2; saved.some((item) => item.name === label); index++) label = `${base} (${index})`;
      remember(label, imported);
      onApply(imported);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not import this preset.");
    } finally {
      setImporting(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  function download() {
    const title = selected || recipe.preset;
    const blob = new Blob([JSON.stringify({ version: 1, name: title, ...recipe }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${title.replace(/[<>:"/\\|?*]/g, "_")}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <div className="preset-library">
      {saved.length > 0 && (
        <select aria-label="Saved presets" value={selected} onChange={(event) => {
          setSelected(event.target.value);
          const item = saved.find((entry) => entry.name === event.target.value);
          if (item) onApply(item.recipe);
        }}>
          <option value="">My presets</option>
          {saved.map((item) => <option value={item.name} key={item.name}>{item.name}</option>)}
        </select>
      )}
      <div className="preset-actions">
        <button type="button" className="link-btn" onClick={() => { setAdding(!adding); setError(""); }}>Save preset</button>
        <button type="button" className="link-btn" disabled={importing} onClick={() => fileInput.current?.click()}>Import</button>
        <button type="button" className="link-btn" onClick={download}>Export</button>
      </div>
      <input ref={fileInput} type="file" accept=".json,application/json" hidden
        onChange={(event) => { if (event.target.files?.[0]) void importRecipe(event.target.files[0]); }} />
      {adding && (
        <form className="input-row" onSubmit={(event) => { event.preventDefault(); save(); }}>
          <input aria-label="Preset name" placeholder="Preset name" value={name} maxLength={60}
            onChange={(event) => setName(event.target.value)} />
          <button type="submit" className="btn btn-secondary" disabled={!name.trim()}>Save</button>
        </form>
      )}
      {error && <div role="alert" className="text-warn">{error}</div>}
    </div>
  );
}
