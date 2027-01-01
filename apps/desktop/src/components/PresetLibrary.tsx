import { presetDefaults } from "../i18n/protocol";
import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import { Star } from "lucide-react";
import { validateRecipe } from "../services/client";
import {
  createPresetThumbnail,
  createRecipeBundle,
  createSavedRecipe,
  encodePresetShareCode,
  loadRecipes,
  parsePresetShareCode,
  parseRecipeBundle,
  storeRecipes,
  uniquePresetName,
} from "../services/recipes";
import type { PresetExportEntry, SavedRecipe } from "../services/recipes";
import { isLikelyXmpPreset, parseXmpPresetToRecipe } from "../services/xmpPresetImporter";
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
  const [category, setCategory] = useState(tr("presetLibrary.uncategorized"));
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [importing, setImporting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [includeLocalMasks, setIncludeLocalMasks] = useState(false);
  const [deleteId, setDeleteId] = useState("");
  const [shareCodeOpen, setShareCodeOpen] = useState(false);
  const [shareCodeText, setShareCodeText] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const savedRef = useRef(saved);
  savedRef.current = saved;
  const busy = importing || saving;

  function commit(entries: SavedRecipe[]): boolean {
    try {
      storeRecipes(entries);
      savedRef.current = entries;
      setSaved(entries);
      return true;
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : tr("presetLibrary.presetStorageFullExportAndRemove"));
      return false;
    }
  }

  function openEditor(item?: SavedRecipe) {
    if (busy) return;
    setEditorId(item?.id ?? "");
    setName(item?.name ?? "");
    setCategory(item?.category ?? tr("presetLibrary.uncategorized"));
    setError("");
    setStatus("");
  }

  async function save() {
    if (busy) return;
    const title = name.trim();
    if (!title || editorId === null) return;
    const isRename = editorId !== "";
    const existing = isRename ? savedRef.current.find((item) => item.id === editorId) : undefined;
    if (isRename && !existing) {
      setEditorId(null);
      setError(tr("presetLibrary.deletedPresetsCannotBeRenamed"));
      return;
    }
    if (savedRef.current.some((item) => item.id !== editorId && item.name.toLocaleLowerCase() === title.toLocaleLowerCase())) {
      setError(tr("presetLibrary.nameAlreadyInUseChooseAnother"));
      return;
    }
    setSaving(true);
    setError("");
    try {
      let thumbnail: string | undefined;
      let thumbnailFailed = false;
      if (!isRename && previewImage) {
        try {
          thumbnail = await createPresetThumbnail(previewImage);
        } catch {
          thumbnailFailed = true;
        }
      }
      const latest = savedRef.current;
      const latestExisting = existing ? latest.find((item) => item.id === existing.id) : undefined;
      if (isRename && !latestExisting) {
        setEditorId(null);
        setError(tr("presetLibrary.deletedPresetsCannotBeRenamed"));
        return;
      }
      const item = latestExisting ? {
        ...latestExisting, name: title, category: category.trim() || tr("presetLibrary.uncategorized"),
        updated_at: new Date().toISOString(),
      } : createSavedRecipe(title, recipe, { category, thumbnail });
      if (!commit(latestExisting ? latest.map((entry) => entry.id === item.id ? item : entry) : [...latest, item])) return;
      setSelected(item.id);
      setEditorId(null);
      setStatus((latestExisting ? tr("presetLibrary.renamedTo", { name: item.name }) : tr("presetLibrary.saved", { name: item.name })) +
        (thumbnailFailed ? " " + tr("presetLibrary.thumbnailUnavailableAllSettingsSaved") : ""));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : tr("presetLibrary.couldNotSavePreset"));
    } finally {
      setSaving(false);
    }
  }

  async function importFiles(files: File[]) {
    if (busy) return;
    setImporting(true);
    setError("");
    setStatus("");
    const pending: Array<{ name: string; category: string; favorite: boolean; thumbnail?: string; recipe: unknown }> = [];
    const problems: string[] = [];
    if (files.length > 16) problems.push(tr("presetLibrary.onlyTheFirst16FilesAre"));
    try {
      for (const file of files.slice(0, 16)) {
        try {
          if (file.size > MAX_FILE_BYTES) throw new Error(tr("presetLibrary.presetExceeds16Mb"));
          const rawText = await file.text();
          if (isLikelyXmpPreset(rawText, file.name)) {
            const parsedXmp = parseXmpPresetToRecipe(rawText, recipe, file.name);
            if (pending.length + 1 > 64) throw new Error(tr("presetLibrary.importUpTo64PresetsAt"));
            pending.push({
              name: parsedXmp.name,
              category: parsedXmp.category,
              favorite: false,
              recipe: parsedXmp.recipe,
            });
          } else {
            const entries = parseRecipeBundle(rawText);
            if (pending.length + entries.length > 64) throw new Error(tr("presetLibrary.importUpTo64PresetsAt"));
            pending.push(...entries);
          }
        } catch (problem) {
          problems.push(`${file.name}: ${problem instanceof Error ? problem.message : tr("presetLibrary.invalidPresetFormat")}`);
        }
      }
      const additions: SavedRecipe[] = [];
      let clearedNonPortableRefs = 0;
      for (const entry of pending) {
        try {
          const hadColorRef = Boolean(
            entry.recipe && typeof entry.recipe === "object" &&
            (entry.recipe as { color_match?: { reference_path?: string } }).color_match?.reference_path?.trim(),
          );
          const imported = await validateRecipe(entry.recipe);
          if (hadColorRef && !imported.color_match) {
            clearedNonPortableRefs += 1;
          }
          additions.push(createSavedRecipe(
            uniquePresetName(entry.name, [...savedRef.current, ...additions]), imported, entry,
          ));
        } catch (problem) {
          problems.push(`${entry.name}: ${problem instanceof Error ? problem.message : tr("presetLibrary.invalidPresetSettings")}`);
        }
      }
      if (additions.length) {
        if (!commit([...savedRef.current, ...additions])) return;
        setSelected(additions[0].id);
        setStatus(
          tr("presetLibrary.importedPresets", { count: additions.length }) +
          (clearedNonPortableRefs > 0
            ? tr("presetLibrary.removedUnavailablePathsSelectLocalReferences", { clearedNonPortableRefs })
            : ""),
        );
        if (additions.length === 1) onApply(additions[0].recipe, tr("app.preset", { localizePresetName: additions[0].name }));
      }
      if (problems.length) {
        setError(tr("presetLibrary.skipped", { count: problems.length, problems: problems[0] }));
      } else if (!additions.length) {
        setError(tr("presetLibrary.noPresetsImported"));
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
    setStatus(tr("presetLibrary.exportedPresets", { count: entries.length, value: includeLocalMasks ? tr("presetLibrary.includesLocalBrushMasks") : "" }));
  }

  function exportCurrent() {
    const item = saved.find((entry) => entry.id === selected);
    if (item) download([item], item.name);
    else download([createSavedRecipe(recipe.preset, recipe, {
      thumbnail: previewImage && previewImage.startsWith("data:image/jpeg;base64,") ? previewImage : undefined,
    })], recipe.preset);
  }

  function duplicate(item: SavedRecipe) {
    if (busy) return;
    try {
      const latest = savedRef.current;
      const copy = createSavedRecipe(uniquePresetName(tr("presetLibrary.copy", { name: item.name }), latest), item.recipe, item);
      if (!commit([...latest, copy])) return;
      setSelected(copy.id);
      setStatus(tr("presetLibrary.duplicated", { name: item.name }));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : tr("presetLibrary.couldNotDuplicatePreset"));
    }
  }

  async function importShareCode() {
    if (busy) return;
    const raw = shareCodeText.trim();
    if (!raw) return;
    setImporting(true);
    setError("");
    setStatus("");
    try {
      const entry = parsePresetShareCode(raw);
      const imported = await validateRecipe(entry.recipe);
      const latest = savedRef.current;
      const savedEntry = createSavedRecipe(uniquePresetName(entry.name, latest), imported, entry);
      if (!commit([...latest, savedEntry])) return;
      setSelected(savedEntry.id);
      setShareCodeText("");
      setShareCodeOpen(false);
      onApply(savedEntry.recipe, tr("app.preset", { localizePresetName: savedEntry.name }));
      setStatus(tr("presetLibrary.importedAndAppliedFromACode", { name: savedEntry.name }));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : tr("presetLibrary.invalidCodeOrSettings"));
    } finally {
      setImporting(false);
    }
  }

  async function copyShareCode(target?: SavedRecipe) {
    setError("");
    try {
      if (!navigator.clipboard?.writeText) {
        setError(tr("presetLibrary.clipboardUnavailableExportJsonToShare"));
        return;
      }
      const code = target
        ? encodePresetShareCode({ name: target.name, category: target.category, recipe: target.recipe })
        : encodePresetShareCode({ name: recipe.preset, category: presetDefaults.retouch, recipe });
      await navigator.clipboard.writeText(code);
      setStatus(tr("presetLibrary.copiedPc1CodeForCharacters", { preset: target ? target.name : recipe.preset, count: code.length }));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : tr("presetLibrary.couldNotCopyCode"));
    }
  }

  const categories = [...new Set(saved.map((item) => item.category))].sort();
  useEffect(() => {
    if (categoryFilter !== "all" && !categories.includes(categoryFilter)) {
      setCategoryFilter("all");
    }
  }, [categories, categoryFilter]);

  const visible = saved.filter((item) =>
    (!favoritesOnly || item.favorite) && (categoryFilter === "all" || item.category === categoryFilter) &&
    `${item.name} ${item.category}`.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()),
  ).sort((left, right) => Number(right.favorite) - Number(left.favorite) ||
    right.updated_at.localeCompare(left.updated_at) || left.name.localeCompare(right.name));

  return (
    <div className="preset-library">
      <div className="preset-primary-bar">
        <button type="button" className="btn btn-glass btn-xs preset-bar-btn" disabled={busy} onClick={() => openEditor()}>
          {tr("presetLibrary.savePreset")}
        </button>
        <button
          type="button"
          className="btn btn-glass btn-xs preset-bar-btn"
          disabled={busy}
          title={tr("presetLibrary.importPortraitCraftJsonOrLightroom")}
          onClick={() => fileInput.current?.click()}
        >
          {importing ? tr("collaborationPanel.importing") : tr("presetLibrary.importJsonXmp")}
        </button>
      </div>
      <details className="preset-transfer-drawer">
        <summary>{tr("presetLibrary.shareAndExport")}</summary>
        <div className="preset-transfer-body">
          <div className="preset-actions">
            <button type="button" className="link-btn" disabled={busy} onClick={() => {
              setShareCodeOpen((prev) => !prev);
              setError("");
            }}>{tr("presetLibrary.importCode")}</button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => void copyShareCode()}>{tr("presetLibrary.copyShareCode")}</button>
            <button type="button" className="link-btn" disabled={busy} onClick={exportCurrent}>{tr("deliveryPanel.export")}</button>
            <button type="button" className="link-btn" disabled={busy || !saved.length}
              onClick={() => download(saved, "portrait-craft-presets")}>{tr("presetLibrary.exportAll")}</button>
          </div>
          <label className="geometry-toggle preset-mask-export"><input type="checkbox" checked={includeLocalMasks}
            onChange={(event) => setIncludeLocalMasks(event.target.checked)} /> {tr("presetLibrary.includeLocalBrushMasks")}</label>
          {includeLocalMasks && <small className="person-hint">{tr("presetLibrary.brushMasksUseFixedPositionsApply")}</small>}
        </div>
      </details>
      <input ref={fileInput} type="file" accept=".json,.xmp,application/json,application/rdf+xml,text/xml" multiple hidden
        onChange={(event) => { if (event.target.files?.length) void importFiles([...event.target.files]); }} />
      {shareCodeOpen && (
        <form className="preset-editor" onSubmit={(event) => { event.preventDefault(); void importShareCode(); }}>
          <div className="input-row">
            <input
              aria-label={tr("presetLibrary.presetCode")}
              placeholder={tr("presetLibrary.pasteAPc1CodeOrOfficial")}
              value={shareCodeText}
              disabled={importing}
              onChange={(event) => setShareCodeText(event.target.value)}
            />
            <button type="submit" className="btn btn-secondary" disabled={!shareCodeText.trim() || importing}>
              {importing ? tr("presetLibrary.reading") : tr("presetLibrary.import")}
            </button>
            <button type="button" className="link-btn" disabled={importing} onClick={() => setShareCodeOpen(false)}>{tr("aiModelCenterDialog.cancel")}</button>
          </div>
        </form>
      )}
      {editorId !== null && (
        <form className="preset-editor" onSubmit={(event) => { event.preventDefault(); void save(); }}>
          <div className="input-row">
            <input aria-label={tr("presetLibrary.presetName")} placeholder={tr("presetLibrary.enterAPresetName")} value={name} maxLength={60}
              disabled={saving} onChange={(event) => setName(event.target.value)} />
            <button type="submit" className="btn btn-secondary" disabled={!name.trim() || saving}>
              {saving ? tr("presetLibrary.saving") : editorId ? tr("presetLibrary.rename") : tr("presetLibrary.save")}
            </button>
            <button type="button" className="link-btn" disabled={saving} onClick={() => setEditorId(null)}>{tr("aiModelCenterDialog.cancel")}</button>
          </div>
          <input aria-label={tr("presetLibrary.presetGroup")} placeholder={tr("presetLibrary.groupEGOutdoorWedding")} value={category}
            maxLength={40} disabled={saving} onChange={(event) => setCategory(event.target.value)} />
        </form>
      )}
      {saved.length > 0 && (
        <details className="preset-catalog" open>
          <summary>{tr("presetLibrary.myPresets")} <span>{saved.length}</span></summary>
          <div className="preset-filters">
            <input aria-label={tr("presetLibrary.searchPresets")} type="search" placeholder={tr("presetLibrary.searchMyPresets")} value={query}
              onChange={(event) => setQuery(event.target.value)} />
            <select aria-label={tr("presetLibrary.filterCategories")} value={categoryFilter}
              onChange={(event) => setCategoryFilter(event.target.value)}>
              <option value="all">{tr("presetLibrary.allCategories")}</option>
              {categories.map((item) => <option value={item} key={item}>{item}</option>)}
            </select>
            <label className="geometry-toggle"><input type="checkbox" checked={favoritesOnly}
              onChange={(event) => setFavoritesOnly(event.target.checked)} /> {tr("presetLibrary.favoritesOnly")}</label>
          </div>
          <div className="saved-presets">
            {visible.map((item) => (
              <article className={`saved-preset ${selected === item.id ? "selected" : ""}`} key={item.id}>
                <div className="saved-preset-main">
                  <button type="button" className="saved-preset-apply" onClick={() => {
                    setSelected(item.id);
                    onApply(item.recipe, tr("app.preset", { localizePresetName: item.name }));
                  }}>
                    {item.thumbnail ? <img src={item.thumbnail} alt="" className="preset-thumbnail" />
                      : <span className="preset-thumbnail preset-thumbnail-empty">{item.name.slice(0, 1).toUpperCase()}</span>}
                    <span><strong>{item.name}</strong><small>{item.category} · {item.recipe.preset}</small></span>
                  </button>
                  <button type="button" className={`preset-favorite ${item.favorite ? "active" : ""}`}
                    disabled={busy}
                    aria-label={`${item.favorite ? tr("presetLibrary.unfavorite") : tr("presetLibrary.favorite")} ${item.name}`}
                    aria-pressed={item.favorite} onClick={() => {
                      if (busy) return;
                      commit(savedRef.current.map((entry) => entry.id === item.id
                        ? { ...entry, favorite: !entry.favorite, updated_at: new Date().toISOString() } : entry));
                    }}>
                    <Star size={15} fill={item.favorite ? "currentColor" : "none"} />
                  </button>
                </div>
                {deleteId === item.id ? (
                  <div className="preset-item-actions"><span>{tr("presetLibrary.deleteThisPreset")}</span>
                    <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => {
                      if (busy) return;
                      if (!commit(savedRef.current.filter((entry) => entry.id !== item.id))) return;
                      if (selected === item.id) setSelected("");
                      if (editorId === item.id) setEditorId(null);
                      setDeleteId("");
                      setStatus(tr("presetLibrary.deletedOriginalPhotosUntouched", { name: item.name }));
                    }}>{tr("aiModelCenterDialog.confirmDeletion")}</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>{tr("aiModelCenterDialog.cancel")}</button>
                  </div>
                ) : (
                  <div className="preset-item-actions">
                    <button type="button" className="link-btn" disabled={busy} onClick={() => void copyShareCode(item)}>{tr("presetLibrary.shareCode")}</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => openEditor(item)}>{tr("presetLibrary.rename")}</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => duplicate(item)}>{tr("presetLibrary.copy2")}</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => { if (!busy) setDeleteId(item.id); }}>{tr("aiModelCenterDialog.delete2")}</button>
                  </div>
                )}
              </article>
            ))}
            {!visible.length && <div className="empty-muted">{tr("presetLibrary.noMatchingPresets")}</div>}
          </div>
        </details>
      )}
      {status && <div role="status" className="preset-status">{status}</div>}
      {error && <div role="alert" className="text-warn">{error}</div>}
    </div>
  );
}
