import { useRef, useState } from "react";
import { Star } from "lucide-react";
import { validateRecipe } from "../services/client";
import {
  createPresetThumbnail,
  createRecipeBundle,
  createSavedRecipe,
  loadRecipes,
  parseRecipeBundle,
  storeRecipes,
  uniquePresetName,
} from "../services/recipes";
import type { PresetExportEntry, SavedRecipe } from "../services/recipes";
import type { WorkbenchRecipe } from "../types/api";

const MAX_FILE_BYTES = 16_000_000;

export function PresetLibrary({
  recipe, onApply, previewImage,
}: {
  recipe: WorkbenchRecipe;
  onApply: (value: WorkbenchRecipe, label?: string) => void;
  previewImage?: string;
}) {
  const [saved, setSaved] = useState(loadRecipes);
  const [selected, setSelected] = useState("");
  const [query, setQuery] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [editorId, setEditorId] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [category, setCategory] = useState("Uncategorized");
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [importing, setImporting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [includeLocalMasks, setIncludeLocalMasks] = useState(false);
  const [deleteId, setDeleteId] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const busy = importing || saving;

  function commit(entries: SavedRecipe[]): boolean {
    try {
      storeRecipes(entries);
      setSaved(entries);
      return true;
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Preset storage is full; export and remove unused presets.");
      return false;
    }
  }

  function openEditor(item?: SavedRecipe) {
    setEditorId(item?.id ?? "");
    setName(item?.name ?? "");
    setCategory(item?.category ?? "Uncategorized");
    setError("");
    setStatus("");
  }

  async function save() {
    const title = name.trim();
    if (!title || editorId === null) return;
    const existing = saved.find((item) => item.id === editorId);
    if (saved.some((item) => item.id !== editorId && item.name.toLocaleLowerCase() === title.toLocaleLowerCase())) {
      setError("A preset with this name already exists.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      let thumbnail: string | undefined;
      let thumbnailFailed = false;
      if (!existing && previewImage) {
        try {
          thumbnail = await createPresetThumbnail(previewImage);
        } catch {
          thumbnailFailed = true;
        }
      }
      const item = existing ? {
        ...existing, name: title, category: category.trim() || "Uncategorized",
        updated_at: new Date().toISOString(),
      } : createSavedRecipe(title, recipe, { category, thumbnail });
      if (!commit(existing ? saved.map((entry) => entry.id === item.id ? item : entry) : [...saved, item])) return;
      setSelected(item.id);
      setEditorId(null);
      setStatus((existing ? `Renamed “${item.name}”.` : `Saved “${item.name}”.`) +
        (thumbnailFailed ? " Thumbnail unavailable; the complete recipe was saved." : ""));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not save this preset.");
    } finally {
      setSaving(false);
    }
  }

  async function importFiles(files: File[]) {
    setImporting(true);
    setError("");
    setStatus("");
    const pending: Array<{ name: string; category: string; favorite: boolean; thumbnail?: string; recipe: unknown }> = [];
    const problems: string[] = [];
    if (files.length > 16) problems.push("Only the first 16 files were read; import smaller batches.");
    try {
      for (const file of files.slice(0, 16)) {
        try {
          if (file.size > MAX_FILE_BYTES) throw new Error("Preset file exceeds the 16 MB limit.");
          const entries = parseRecipeBundle(await file.text());
          if (pending.length + entries.length > 64) throw new Error("An import may contain at most 64 presets.");
          pending.push(...entries);
        } catch (problem) {
          problems.push(`${file.name}: ${problem instanceof Error ? problem.message : "Invalid preset file"}`);
        }
      }
      const additions: SavedRecipe[] = [];
      for (const entry of pending) {
        try {
          const imported = await validateRecipe(entry.recipe);
          additions.push(createSavedRecipe(
            uniquePresetName(entry.name, [...saved, ...additions]), imported, entry,
          ));
        } catch (problem) {
          problems.push(`${entry.name}: ${problem instanceof Error ? problem.message : "Recipe validation failed"}`);
        }
      }
      if (additions.length) {
        if (!commit([...saved, ...additions])) return;
        setSelected(additions[0].id);
        setStatus(`Imported ${additions.length} preset${additions.length === 1 ? "" : "s"}.`);
        if (additions.length === 1) onApply(additions[0].recipe, `Preset: ${additions[0].name}`);
      }
      if (problems.length) {
        setError(`${problems.length} item${problems.length === 1 ? "" : "s"} skipped. ${problems[0]}`);
      } else if (!additions.length) {
        setError("No presets were imported.");
      }
    } finally {
      setImporting(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  function download(entries: PresetExportEntry[], title: string) {
    const blob = new Blob([createRecipeBundle(entries, includeLocalMasks)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${title.replace(/[<>:"/\\|?*]/g, "_").slice(0, 80)}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(`Exported ${entries.length} preset${entries.length === 1 ? "" : "s"}${includeLocalMasks ? " with local masks" : ""}.`);
  }

  function exportCurrent() {
    const item = saved.find((entry) => entry.id === selected);
    if (item) download([item], item.name);
    else download([createSavedRecipe(recipe.preset, recipe, {
      thumbnail: previewImage && previewImage.startsWith("data:image/jpeg;base64,") ? previewImage : undefined,
    })], recipe.preset);
  }

  function duplicate(item: SavedRecipe) {
    try {
      const copy = createSavedRecipe(uniquePresetName(`${item.name} copy`, saved), item.recipe, item);
      commit([...saved, copy]);
      setSelected(copy.id);
      setStatus(`Duplicated “${item.name}”.`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not duplicate this preset.");
    }
  }

  const categories = [...new Set(saved.map((item) => item.category))].sort();
  const visible = saved.filter((item) =>
    (!favoritesOnly || item.favorite) && (categoryFilter === "all" || item.category === categoryFilter) &&
    `${item.name} ${item.category}`.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()),
  ).sort((left, right) => Number(right.favorite) - Number(left.favorite) ||
    right.updated_at.localeCompare(left.updated_at) || left.name.localeCompare(right.name));

  return (
    <div className="preset-library">
      <div className="preset-actions">
        <button type="button" className="link-btn" disabled={busy} onClick={() => openEditor()}>Save preset</button>
        <button type="button" className="link-btn" disabled={busy} onClick={() => fileInput.current?.click()}>
          {importing ? "Importing…" : "Import"}
        </button>
        <button type="button" className="link-btn" disabled={busy} onClick={exportCurrent}>Export</button>
        <button type="button" className="link-btn" disabled={busy || !saved.length}
          onClick={() => download(saved, "portrait-craft-presets")}>Export all</button>
      </div>
      <input ref={fileInput} type="file" accept=".json,application/json" multiple hidden
        onChange={(event) => { if (event.target.files?.length) void importFiles([...event.target.files]); }} />
      {editorId !== null && (
        <form className="preset-editor" onSubmit={(event) => { event.preventDefault(); void save(); }}>
          <div className="input-row">
            <input aria-label="Preset name" placeholder="Preset name" value={name} maxLength={60}
              disabled={saving} onChange={(event) => setName(event.target.value)} />
            <button type="submit" className="btn btn-secondary" disabled={!name.trim() || saving}>
              {saving ? "Saving…" : editorId ? "Rename" : "Save"}
            </button>
            <button type="button" className="link-btn" disabled={saving} onClick={() => setEditorId(null)}>Cancel</button>
          </div>
          <input aria-label="Preset category" placeholder="Category (for example Wedding)" value={category}
            maxLength={40} disabled={saving} onChange={(event) => setCategory(event.target.value)} />
        </form>
      )}
      {saved.length > 0 && (
        <details className="preset-catalog" open>
          <summary>My presets <span>{saved.length}</span></summary>
          <div className="preset-filters">
            <input aria-label="Search presets" type="search" placeholder="Search presets" value={query}
              onChange={(event) => setQuery(event.target.value)} />
            <select aria-label="Preset category filter" value={categoryFilter}
              onChange={(event) => setCategoryFilter(event.target.value)}>
              <option value="all">All categories</option>
              {categories.map((item) => <option value={item} key={item}>{item}</option>)}
            </select>
            <label className="geometry-toggle"><input type="checkbox" checked={favoritesOnly}
              onChange={(event) => setFavoritesOnly(event.target.checked)} /> Favorites</label>
          </div>
          <div className="saved-presets">
            {visible.map((item) => (
              <article className={`saved-preset ${selected === item.id ? "selected" : ""}`} key={item.id}>
                <div className="saved-preset-main">
                  <button type="button" className="saved-preset-apply" onClick={() => {
                    setSelected(item.id);
                    onApply(item.recipe, `Preset: ${item.name}`);
                  }}>
                    {item.thumbnail ? <img src={item.thumbnail} alt="" className="preset-thumbnail" />
                      : <span className="preset-thumbnail preset-thumbnail-empty">{item.name.slice(0, 1).toUpperCase()}</span>}
                    <span><strong>{item.name}</strong><small>{item.category} · {item.recipe.preset}</small></span>
                  </button>
                  <button type="button" className={`preset-favorite ${item.favorite ? "active" : ""}`}
                    aria-label={`${item.favorite ? "Remove" : "Add"} ${item.name} ${item.favorite ? "from" : "to"} favorites`}
                    aria-pressed={item.favorite} onClick={() => commit(saved.map((entry) => entry.id === item.id
                      ? { ...entry, favorite: !entry.favorite, updated_at: new Date().toISOString() } : entry))}>
                    <Star size={15} fill={item.favorite ? "currentColor" : "none"} />
                  </button>
                </div>
                {deleteId === item.id ? (
                  <div className="preset-item-actions"><span>Delete this preset?</span>
                    <button type="button" className="link-btn text-warn" onClick={() => {
                      if (!commit(saved.filter((entry) => entry.id !== item.id))) return;
                      if (selected === item.id) setSelected("");
                      setDeleteId("");
                      setStatus(`Deleted “${item.name}”. Original photos were not changed.`);
                    }}>Delete</button>
                    <button type="button" className="link-btn" onClick={() => setDeleteId("")}>Cancel</button>
                  </div>
                ) : (
                  <div className="preset-item-actions">
                    <button type="button" className="link-btn" onClick={() => openEditor(item)}>Rename</button>
                    <button type="button" className="link-btn" onClick={() => duplicate(item)}>Duplicate</button>
                    <button type="button" className="link-btn" onClick={() => setDeleteId(item.id)}>Delete</button>
                  </div>
                )}
              </article>
            ))}
            {!visible.length && <div className="empty-muted">No presets match these filters.</div>}
          </div>
        </details>
      )}
      <label className="geometry-toggle preset-mask-export"><input type="checkbox" checked={includeLocalMasks}
        onChange={(event) => setIncludeLocalMasks(event.target.checked)} /> Include brush masks in exports</label>
      {includeLocalMasks && <small className="person-hint">Local masks are image-specific; use only with matching compositions.</small>}
      {status && <div role="status" className="preset-status">{status}</div>}
      {error && <div role="alert" className="text-warn">{error}</div>}
    </div>
  );
}
