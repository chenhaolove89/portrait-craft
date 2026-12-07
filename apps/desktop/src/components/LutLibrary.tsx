import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { deleteLutAsset, importLutAsset, listLutAssets } from "../services/client";
import { readCubeFile, resolveLutSelection } from "../services/lutAssets";
import type { LutSettings } from "../types/api";

export function LutLibrary({
  settings,
  onChange,
}: {
  settings: LutSettings | null;
  onChange: (settings: LutSettings | null, label?: string) => void;
}) {
  const [assets, setAssets] = useState<Awaited<ReturnType<typeof listLutAssets>>>([]);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [deleteId, setDeleteId] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const selection = resolveLutSelection(assets, settings);
  const selectedMissing = loaded && selection.missing;

  useEffect(() => {
    let active = true;
    listLutAssets().then((items) => {
      if (!active) return;
      setAssets(items);
      setLoaded(true);
    }).catch((problem: unknown) => {
      if (active) setError(problem instanceof Error ? problem.message : "Could not load the LUT library.");
    });
    return () => { active = false; };
  }, []);

  async function importFile(file: File) {
    setBusy(true);
    setError("");
    setStatus("");
    try {
      const source = await readCubeFile(file);
      const imported = await importLutAsset(source.content, source.name);
      const items = await listLutAssets();
      setAssets(items);
      setLoaded(true);
      onChange({
        asset_id: imported.id,
        strength: settings?.asset_id === imported.id ? settings.strength : 1,
      }, `LUT: ${imported.name}`);
      setStatus(`Imported “${imported.name}” (${imported.size}³).`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not import this LUT.");
    } finally {
      setBusy(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function removeAsset() {
    const item = assets.find((candidate) => candidate.id === deleteId);
    if (!item) return;
    setBusy(true);
    setError("");
    try {
      await deleteLutAsset(item.id);
      setAssets(assets.filter((candidate) => candidate.id !== item.id));
      setDeleteId("");
      setStatus(`Deleted “${item.name}” from this asset library. Existing recipes keep their asset reference until you choose another LUT or None.`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not delete this LUT.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <details className="edit-details lut-library" open>
      <summary>3D LUT <span>{assets.length}</span></summary>
      <div className="lut-controls">
        <div className="lut-actions">
          <button type="button" className="link-btn" disabled={busy} onClick={() => fileInput.current?.click()}>
            {busy ? "Working…" : "Import .cube"}
          </button>
          {selection.asset && deleteId !== selection.asset.id && (
            <button type="button" className="link-btn" disabled={busy}
              onClick={() => { setDeleteId(selection.asset!.id); setError(""); }}>
              Delete asset
            </button>
          )}
        </div>
        <input ref={fileInput} type="file" accept=".cube" hidden aria-label="Choose a .cube LUT"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void importFile(file);
          }} />
        <label className="field"><span>Installed look</span>
          <select aria-label="3D LUT" value={settings?.asset_id ?? ""} disabled={busy}
            onChange={(event) => {
              setStatus("");
              setError("");
              const asset = assets.find((candidate) => candidate.id === event.target.value);
              onChange(asset ? { asset_id: asset.id, strength: settings?.strength ?? 1 } : null,
                asset ? `LUT: ${asset.name}` : "Clear LUT");
            }}>
            <option value="">None</option>
            {selectedMissing && <option value={settings!.asset_id}>Missing LUT ({settings!.asset_id.slice(0, 8)}…)</option>}
            {assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name} · {asset.size}³</option>)}
          </select>
        </label>
        {settings && (
          <label className={`edit-range ${settings.strength > 0 ? "is-active" : ""}`}>
            <span className="range-label-wrap"><span>LUT 强度</span></span>
            <output className={settings.strength > 0 ? "active-value" : undefined}>{Math.round(settings.strength * 100)}%</output>
            <input aria-label="LUT strength" type="range" min="0" max="1" step="0.01"
              value={settings.strength} disabled={busy}
              style={{ "--fill-start": "0%", "--fill-end": `${Math.round(settings.strength * 100)}%` } as CSSProperties}
              onChange={(event) => onChange({ ...settings, strength: Number(event.target.value) }, "LUT strength")} />
          </label>
        )}
        {selectedMissing && (
          <div className="person-hint text-warn" role="alert">
            This recipe references a LUT that is not installed. Re-import the original .cube file to restore its content hash, or choose None. Preview and export will not silently substitute another look.
          </div>
        )}
        {deleteId && (
          <div className="lut-delete-confirm" role="group" aria-label="Confirm LUT deletion">
            <span>Delete this asset for all recipes?</span>
            <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => void removeAsset()}>
              Confirm delete
            </button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>Cancel</button>
          </div>
        )}
        <div className="person-hint">
          Display-referred sRGB, 3D .cube only, up to 8 MB. No 1D LUTs or automatic scene-linear conversion. Recipes store only the asset hash and strength.
        </div>
        {status && <div className="preset-status" role="status">{status}</div>}
        {error && <div className="text-warn" role="alert">{error}</div>}
      </div>
    </details>
  );
}
