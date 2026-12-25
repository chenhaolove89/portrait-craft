import { useEffect, useRef, useState } from "react";
import { deleteLutAsset, importLutAsset, listLutAssets } from "../services/client";
import { readCubeFile, resolveLutSelection } from "../services/lutAssets";
import type { LutSettings } from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export function LutLibrary({
  settings,
  defaultSettings = null,
  inputPath,
  activeVirtualCopyId,
  onChange,
}: {
  settings: LutSettings | null;
  defaultSettings?: LutSettings | null;
  inputPath?: string;
  activeVirtualCopyId?: string;
  onChange: (settings: LutSettings | null, label?: string) => void;
}) {
  const [assets, setAssets] = useState<Awaited<ReturnType<typeof listLutAssets>>>([]);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [deleteId, setDeleteId] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const isMountedRef = useRef(true);
  const latestRef = useRef({ settings, inputPath, activeVirtualCopyId, onChange });
  latestRef.current = { settings, inputPath, activeVirtualCopyId, onChange };
  const selection = resolveLutSelection(assets, settings);
  const selectedMissing = loaded && selection.missing;
  const pendingDeleteAsset = deleteId
    ? assets.find((candidate) => candidate.id === deleteId) ?? null
    : null;
  const defaultStrength =
    settings && defaultSettings?.asset_id === settings.asset_id
      ? defaultSettings.strength
      : 1;

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setDeleteId("");
  }, [settings?.asset_id, inputPath]);

  useEffect(() => {
    setStatus("");
    setError("");
  }, [inputPath]);

  const loadSeqRef = useRef(0);

  useEffect(() => {
    let active = true;
    const reload = () => {
      const seq = ++loadSeqRef.current;
      listLutAssets().then((items) => {
        if (!active || !isMountedRef.current || loadSeqRef.current !== seq) return;
        setAssets(items);
        setLoaded(true);
        setError("");
      }).catch((problem: unknown) => {
        if (active && isMountedRef.current && loadSeqRef.current === seq) {
          setError(problem instanceof Error ? problem.message : "无法加载 3D LUT 资产库。");
        }
      });
    };
    reload();
    window.addEventListener("portrait-craft:luts-changed", reload);
    return () => {
      active = false;
      loadSeqRef.current += 1;
      window.removeEventListener("portrait-craft:luts-changed", reload);
    };
  }, []);

  async function importFile(file: File) {
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    setBusy(true);
    setError("");
    setStatus("");
    try {
      const source = await readCubeFile(file);
      const imported = await importLutAsset(source.content, source.name);
      const seq = ++loadSeqRef.current;
      const items = await listLutAssets();
      if (!isMountedRef.current) return;
      if (loadSeqRef.current === seq) {
        setAssets(items);
        setLoaded(true);
      }
      const latest = latestRef.current;
      const sameTarget =
        latest.inputPath === reqPath && latest.activeVirtualCopyId === reqCopyId;
      if (sameTarget) {
        latest.onChange({
          asset_id: imported.id,
          strength: latest.settings?.asset_id === imported.id ? latest.settings.strength : 1,
        }, `LUT: ${imported.name}`);
        setStatus(`已导入 “${imported.name}” (${imported.size}³)。`);
      } else {
        setStatus(`已导入 “${imported.name}” (${imported.size}³) 至本地 LUT 库（因已切换照片/副本，未自动套用）。`);
      }
    } catch (problem) {
      if (!isMountedRef.current) return;
      if (latestRef.current.inputPath === reqPath) {
        setError(problem instanceof Error ? problem.message : "无法导入此 3D LUT 文件。");
      }
    } finally {
      if (isMountedRef.current) {
        setBusy(false);
        if (fileInput.current) fileInput.current.value = "";
      }
    }
  }

  async function removeAsset() {
    const item = assets.find((candidate) => candidate.id === deleteId);
    if (!item) return;
    const reqPath = inputPath;
    setBusy(true);
    setError("");
    try {
      await deleteLutAsset(item.id);
      if (!isMountedRef.current) return;
      loadSeqRef.current += 1;
      setAssets((prev) => prev.filter((candidate) => candidate.id !== item.id));
      setDeleteId("");
      if (latestRef.current.inputPath === reqPath) {
        setStatus(`已从本地库移除 “${item.name}”。已有配方保留原哈希引用，可重新导入或切换为“不使用 LUT”。`);
      }
    } catch (problem) {
      if (!isMountedRef.current) return;
      if (latestRef.current.inputPath === reqPath) {
        setError(problem instanceof Error ? problem.message : "无法移除此 LUT 资产。");
      }
    } finally {
      if (isMountedRef.current) {
        setBusy(false);
      }
    }
  }

  return (
    <details className="edit-details lut-library" open>
      <summary>3D LUT 调色表 <span className="tnum">{assets.length}</span></summary>
      <div className="lut-controls">
        <div className="lut-actions">
          <button type="button" className="link-btn" disabled={busy} onClick={() => fileInput.current?.click()}>
            {busy ? "处理中…" : "导入 .cube"}
          </button>
          {selection.asset && deleteId !== selection.asset.id && (
            <button type="button" className="link-btn" disabled={busy}
              onClick={() => { setDeleteId(selection.asset!.id); setError(""); }}>
              删除当前 LUT
            </button>
          )}
        </div>
        <input ref={fileInput} type="file" accept=".cube" hidden aria-label="选择 .cube 3D LUT 文件"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void importFile(file);
          }} />
        <label className="field"><span>已安装风格 LUT</span>
          <select aria-label="3D LUT" value={settings?.asset_id ?? ""} disabled={busy}
            onChange={(event) => {
              setStatus("");
              setError("");
              setDeleteId("");
              const asset = assets.find((candidate) => candidate.id === event.target.value);
              onChange(asset ? { asset_id: asset.id, strength: settings?.strength ?? 1 } : null,
                asset ? `LUT: ${asset.name}` : "清除 LUT");
            }}>
            <option value="">不使用 LUT</option>
            {selectedMissing && <option value={settings!.asset_id}>缺失 LUT 文件 ({settings!.asset_id.slice(0, 8)}…)</option>}
            {assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name} · {asset.size}³</option>)}
          </select>
        </label>
        {settings && (
          <OpticalSlider
            label="LUT 强度"
            ariaLabel="LUT strength"
            min={0}
            max={1}
            step={0.01}
            defaultValue={defaultStrength}
            suffix="%"
            disabled={busy}
            value={settings.strength}
            onChange={(val) => onChange({ ...settings, strength: val }, "LUT strength")}
          />
        )}
        {selectedMissing && (
          <div className="person-hint text-warn" role="alert">
            当前配方引用的 .cube 风格文件未安装。请重新导入原 .cube 文件以恢复哈希匹配，或选择“不使用 LUT”。预览与导出不会静默替换为其他风格。
          </div>
        )}
        {pendingDeleteAsset && (
          <div className="lut-delete-confirm" role="group" aria-label="确认删除 LUT">
            <span>确认从所有配方中移除 “{pendingDeleteAsset.name}”？</span>
            <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => void removeAsset()}>
              确认删除
            </button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>取消</button>
          </div>
        )}
        <div className="person-hint">
          仅支持标准 sRGB 3D .cube 文件（≤ 8 MB），配方仅保存内容哈希与强度，跨设备可精准溯源。
        </div>
        {status && <div className="preset-status" role="status">{status}</div>}
        {error && <div className="text-warn" role="alert">{error}</div>}
      </div>
    </details>
  );
}
