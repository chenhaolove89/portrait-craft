import { tr } from "../i18n";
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
          setError(problem instanceof Error ? problem.message : tr("lutLibrary.couldNotLoadLutLibrary"));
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
        setStatus(tr("lutLibrary.imported", { name: imported.name, count: imported.size }));
      } else {
        setStatus(tr("lutLibrary.importedButNotAppliedBecauseThe", { name: imported.name, count: imported.size }));
      }
    } catch (problem) {
      if (!isMountedRef.current) return;
      if (latestRef.current.inputPath === reqPath) {
        setError(problem instanceof Error ? problem.message : tr("lutLibrary.couldNotImport3dLut"));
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
        setStatus(tr("lutLibrary.removedRecipesRetainTheHashReimport", { name: item.name }));
      }
    } catch (problem) {
      if (!isMountedRef.current) return;
      if (latestRef.current.inputPath === reqPath) {
        setError(problem instanceof Error ? problem.message : tr("lutLibrary.couldNotRemoveLut"));
      }
    } finally {
      if (isMountedRef.current) {
        setBusy(false);
      }
    }
  }

  return (
    <details className="edit-details lut-library" open>
      <summary>{tr("lutLibrary.3dLuts")} <span className="tnum">{assets.length}</span></summary>
      <div className="lut-controls">
        <div className="lut-actions">
          <button type="button" className="link-btn" disabled={busy} onClick={() => fileInput.current?.click()}>
            {busy ? tr("communityPlazaView.processing") : tr("lutLibrary.importCube")}
          </button>
          {selection.asset && deleteId !== selection.asset.id && (
            <button type="button" className="link-btn" disabled={busy}
              onClick={() => { setDeleteId(selection.asset!.id); setError(""); }}>
              {tr("lutLibrary.deleteCurrentLut")}
            </button>
          )}
        </div>
        <input ref={fileInput} type="file" accept=".cube" hidden aria-label={tr("lutLibrary.chooseCubeFile")}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void importFile(file);
          }} />
        <label className="field"><span>{tr("lutLibrary.installedLuts")}</span>
          <select aria-label="3D LUT" value={settings?.asset_id ?? ""} disabled={busy}
            onChange={(event) => {
              setStatus("");
              setError("");
              setDeleteId("");
              const asset = assets.find((candidate) => candidate.id === event.target.value);
              onChange(asset ? { asset_id: asset.id, strength: settings?.strength ?? 1 } : null,
                asset ? `LUT: ${asset.name}` : tr("lutLibrary.clearLut"));
            }}>
            <option value="">{tr("lutLibrary.noLut")}</option>
            {selectedMissing && <option value={settings!.asset_id}>{tr("lutLibrary.missingLut")}{settings!.asset_id.slice(0, 8)}…)</option>}
            {assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name} · {asset.size}³</option>)}
          </select>
        </label>
        {settings && (
          <OpticalSlider
            label={tr("lutLibrary.lutStrength")}
            ariaLabel={tr("lutLibrary.lutStrength2")}
            min={0}
            max={1}
            step={0.01}
            defaultValue={defaultStrength}
            suffix="%"
            disabled={busy}
            value={settings.strength}
            onChange={(val) => onChange({ ...settings, strength: val }, tr("lutLibrary.lutStrength2"))}
          />
        )}
        {selectedMissing && (
          <div className="person-hint text-warn" role="alert">
            {tr("lutLibrary.theReferencedLutIsMissingImport")}
          </div>
        )}
        {pendingDeleteAsset && (
          <div className="lut-delete-confirm" role="group" aria-label={tr("lutLibrary.confirmLutDeletion")}>
            <span>{tr("lutLibrary.removeQuestion", { name: pendingDeleteAsset.name })}</span>
            <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => void removeAsset()}>
              {tr("aiModelCenterDialog.confirmDeletion")}
            </button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>{tr("aiModelCenterDialog.cancel")}</button>
          </div>
        )}
        <div className="person-hint">
          {tr("lutLibrary.standardSrgb3dCubeOnly8")}
        </div>
        {status && <div className="preset-status" role="status">{status}</div>}
        {error && <div className="text-warn" role="alert">{error}</div>}
      </div>
    </details>
  );
}
