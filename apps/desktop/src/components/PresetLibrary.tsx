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
  const [category, setCategory] = useState("未分类");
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
      setError(problem instanceof Error ? problem.message : "预设存储空间已满，请导出并清理旧预设。");
      return false;
    }
  }

  function openEditor(item?: SavedRecipe) {
    if (busy) return;
    setEditorId(item?.id ?? "");
    setName(item?.name ?? "");
    setCategory(item?.category ?? "未分类");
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
      setError("该预设已被删除，无法重命名。");
      return;
    }
    if (savedRef.current.some((item) => item.id !== editorId && item.name.toLocaleLowerCase() === title.toLocaleLowerCase())) {
      setError("已存在同名预设，请更换名称。");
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
        setError("该预设已被删除，无法重命名。");
        return;
      }
      const item = latestExisting ? {
        ...latestExisting, name: title, category: category.trim() || "未分类",
        updated_at: new Date().toISOString(),
      } : createSavedRecipe(title, recipe, { category, thumbnail });
      if (!commit(latestExisting ? latest.map((entry) => entry.id === item.id ? item : entry) : [...latest, item])) return;
      setSelected(item.id);
      setEditorId(null);
      setStatus((latestExisting ? `已重命名为“${item.name}”。` : `已保存预设“${item.name}”。`) +
        (thumbnailFailed ? " 缩略图暂不可用，完整参数已保存。" : ""));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "无法保存该预设。");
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
    if (files.length > 16) problems.push("单次最多读取前 16 个文件，其余请分批导入。");
    try {
      for (const file of files.slice(0, 16)) {
        try {
          if (file.size > MAX_FILE_BYTES) throw new Error("预设文件超出 16 MB 限制。");
          const rawText = await file.text();
          if (isLikelyXmpPreset(rawText, file.name)) {
            const parsedXmp = parseXmpPresetToRecipe(rawText, recipe, file.name);
            if (pending.length + 1 > 64) throw new Error("单次导入最多包含 64 个预设。");
            pending.push({
              name: parsedXmp.name,
              category: parsedXmp.category,
              favorite: false,
              recipe: parsedXmp.recipe,
            });
          } else {
            const entries = parseRecipeBundle(rawText);
            if (pending.length + entries.length > 64) throw new Error("单次导入最多包含 64 个预设。");
            pending.push(...entries);
          }
        } catch (problem) {
          problems.push(`${file.name}: ${problem instanceof Error ? problem.message : "预设文件格式无效"}`);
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
          problems.push(`${entry.name}: ${problem instanceof Error ? problem.message : "预设参数校验失败"}`);
        }
      }
      if (additions.length) {
        if (!commit([...savedRef.current, ...additions])) return;
        setSelected(additions[0].id);
        setStatus(
          `已成功导入 ${additions.length} 个预设。` +
          (clearedNonPortableRefs > 0
            ? `（已清除 ${clearedNonPortableRefs} 项不可用的跨机参考图路径，请在仿色面板重新选择本地参考图）`
            : ""),
        );
        if (additions.length === 1) onApply(additions[0].recipe, `预设：${additions[0].name}`);
      }
      if (problems.length) {
        setError(`已跳过 ${problems.length} 项：${problems[0]}`);
      } else if (!additions.length) {
        setError("未导入任何预设。");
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
    setStatus(`已导出 ${entries.length} 个预设${includeLocalMasks ? "（含局部画笔蒙版）" : ""}。`);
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
      const copy = createSavedRecipe(uniquePresetName(`${item.name} 副本`, latest), item.recipe, item);
      if (!commit([...latest, copy])) return;
      setSelected(copy.id);
      setStatus(`已复制预设“${item.name}”。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "无法复制该预设。");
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
      onApply(savedEntry.recipe, `预设：${savedEntry.name}`);
      setStatus(`已通过分享码导入并应用“${savedEntry.name}”。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "分享码无效或参数校验失败。");
    } finally {
      setImporting(false);
    }
  }

  async function copyShareCode(target?: SavedRecipe) {
    setError("");
    try {
      if (!navigator.clipboard?.writeText) {
        setError("当前环境不支持自动写入剪贴板，请使用导出 JSON 分享。");
        return;
      }
      const code = target
        ? encodePresetShareCode({ name: target.name, category: target.category, recipe: target.recipe })
        : encodePresetShareCode({ name: recipe.preset, category: "商业精修", recipe });
      await navigator.clipboard.writeText(code);
      setStatus(`已复制“${target ? target.name : recipe.preset}”的 PC1 分享码（${code.length} 字符）。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "无法复制分享码。");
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
          保存预设
        </button>
        <button
          type="button"
          className="btn btn-glass btn-xs preset-bar-btn"
          disabled={busy}
          title="支持导入 Portrait Craft (.json) 与 Adobe Lightroom / Camera Raw (.xmp) 调色预设"
          onClick={() => fileInput.current?.click()}
        >
          {importing ? "正在导入…" : "导入 (.json / .xmp)"}
        </button>
      </div>
      <details className="preset-transfer-drawer">
        <summary>预设分享与导出</summary>
        <div className="preset-transfer-body">
          <div className="preset-actions">
            <button type="button" className="link-btn" disabled={busy} onClick={() => {
              setShareCodeOpen((prev) => !prev);
              setError("");
            }}>分享码导入</button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => void copyShareCode()}>复制分享码</button>
            <button type="button" className="link-btn" disabled={busy} onClick={exportCurrent}>导出</button>
            <button type="button" className="link-btn" disabled={busy || !saved.length}
              onClick={() => download(saved, "portrait-craft-presets")}>导出全部</button>
          </div>
          <label className="geometry-toggle preset-mask-export"><input type="checkbox" checked={includeLocalMasks}
            onChange={(event) => setIncludeLocalMasks(event.target.checked)} /> 导出包含局部画笔蒙版</label>
          {includeLocalMasks && <small className="person-hint">局部画笔蒙版与构图位置绑定，仅建议用于构图一致的照片。</small>}
        </div>
      </details>
      <input ref={fileInput} type="file" accept=".json,.xmp,application/json,application/rdf+xml,text/xml" multiple hidden
        onChange={(event) => { if (event.target.files?.length) void importFiles([...event.target.files]); }} />
      {shareCodeOpen && (
        <form className="preset-editor" onSubmit={(event) => { event.preventDefault(); void importShareCode(); }}>
          <div className="input-row">
            <input
              aria-label="预设分享码"
              placeholder="粘贴 PC1-... 分享码或官网分享链接"
              value={shareCodeText}
              disabled={importing}
              onChange={(event) => setShareCodeText(event.target.value)}
            />
            <button type="submit" className="btn btn-secondary" disabled={!shareCodeText.trim() || importing}>
              {importing ? "解析中…" : "解析导入"}
            </button>
            <button type="button" className="link-btn" disabled={importing} onClick={() => setShareCodeOpen(false)}>取消</button>
          </div>
        </form>
      )}
      {editorId !== null && (
        <form className="preset-editor" onSubmit={(event) => { event.preventDefault(); void save(); }}>
          <div className="input-row">
            <input aria-label="预设名称" placeholder="输入预设名称" value={name} maxLength={60}
              disabled={saving} onChange={(event) => setName(event.target.value)} />
            <button type="submit" className="btn btn-secondary" disabled={!name.trim() || saving}>
              {saving ? "保存中…" : editorId ? "重命名" : "保存"}
            </button>
            <button type="button" className="link-btn" disabled={saving} onClick={() => setEditorId(null)}>取消</button>
          </div>
          <input aria-label="预设分组" placeholder="分组名称（如：婚礼外景）" value={category}
            maxLength={40} disabled={saving} onChange={(event) => setCategory(event.target.value)} />
        </form>
      )}
      {saved.length > 0 && (
        <details className="preset-catalog" open>
          <summary>我的预设 <span>{saved.length}</span></summary>
          <div className="preset-filters">
            <input aria-label="搜索预设" type="search" placeholder="搜索我的预设" value={query}
              onChange={(event) => setQuery(event.target.value)} />
            <select aria-label="预设分类筛选" value={categoryFilter}
              onChange={(event) => setCategoryFilter(event.target.value)}>
              <option value="all">全部分类</option>
              {categories.map((item) => <option value={item} key={item}>{item}</option>)}
            </select>
            <label className="geometry-toggle"><input type="checkbox" checked={favoritesOnly}
              onChange={(event) => setFavoritesOnly(event.target.checked)} /> 仅显示收藏</label>
          </div>
          <div className="saved-presets">
            {visible.map((item) => (
              <article className={`saved-preset ${selected === item.id ? "selected" : ""}`} key={item.id}>
                <div className="saved-preset-main">
                  <button type="button" className="saved-preset-apply" onClick={() => {
                    setSelected(item.id);
                    onApply(item.recipe, `预设：${item.name}`);
                  }}>
                    {item.thumbnail ? <img src={item.thumbnail} alt="" className="preset-thumbnail" />
                      : <span className="preset-thumbnail preset-thumbnail-empty">{item.name.slice(0, 1).toUpperCase()}</span>}
                    <span><strong>{item.name}</strong><small>{item.category} · {item.recipe.preset}</small></span>
                  </button>
                  <button type="button" className={`preset-favorite ${item.favorite ? "active" : ""}`}
                    disabled={busy}
                    aria-label={`${item.favorite ? "取消收藏" : "收藏"} ${item.name}`}
                    aria-pressed={item.favorite} onClick={() => {
                      if (busy) return;
                      commit(savedRef.current.map((entry) => entry.id === item.id
                        ? { ...entry, favorite: !entry.favorite, updated_at: new Date().toISOString() } : entry));
                    }}>
                    <Star size={15} fill={item.favorite ? "currentColor" : "none"} />
                  </button>
                </div>
                {deleteId === item.id ? (
                  <div className="preset-item-actions"><span>确认删除该预设？</span>
                    <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => {
                      if (busy) return;
                      if (!commit(savedRef.current.filter((entry) => entry.id !== item.id))) return;
                      if (selected === item.id) setSelected("");
                      if (editorId === item.id) setEditorId(null);
                      setDeleteId("");
                      setStatus(`已删除预设“${item.name}”，原图不受影响。`);
                    }}>确认删除</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>取消</button>
                  </div>
                ) : (
                  <div className="preset-item-actions">
                    <button type="button" className="link-btn" disabled={busy} onClick={() => void copyShareCode(item)}>分享码</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => openEditor(item)}>重命名</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => duplicate(item)}>复制</button>
                    <button type="button" className="link-btn" disabled={busy} onClick={() => { if (!busy) setDeleteId(item.id); }}>删除</button>
                  </div>
                )}
              </article>
            ))}
            {!visible.length && <div className="empty-muted">暂无匹配的预设。</div>}
          </div>
        </details>
      )}
      {status && <div role="status" className="preset-status">{status}</div>}
      {error && <div role="alert" className="text-warn">{error}</div>}
    </div>
  );
}
