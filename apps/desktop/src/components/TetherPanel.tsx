import { useEffect, useState } from "react";
import { Camera, Square } from "lucide-react";
import type { TetherSession } from "../types/api";

export interface TetherPanelProps {
  inputDir: string;
  outputDir: string;
  session: TetherSession | null;
  isStarting: boolean;
  onStart: (watchDir: string, sessionDir: string, recursive: boolean) => void;
  onStop: () => void;
}

export function TetherPanel({ inputDir, outputDir, session, isStarting, onStart, onStop }: TetherPanelProps) {
  const [watchDir, setWatchDir] = useState(inputDir);
  const [sessionDir, setSessionDir] = useState(`${outputDir}\\captures`);
  const [recursive, setRecursive] = useState(false);
  useEffect(() => setWatchDir(inputDir), [inputDir]);
  useEffect(() => setSessionDir(`${outputDir}\\captures`), [outputDir]);
  const watching = session?.status === "watching";
  return (
    <details className="delivery-panel tether-panel">
      <summary><Camera size={14} /> Tethered capture <span>{session ? `${session.captured_count} imported` : "Hot folder"}</span></summary>
      <label className="field"><span>Camera watch folder</span>
        <input aria-label="Camera watch folder" value={watchDir} disabled={watching}
          onChange={(event) => setWatchDir(event.target.value)} />
      </label>
      <label className="field"><span>Verified capture folder (separate from camera files)</span>
        <input aria-label="Capture folder" value={sessionDir} disabled={watching}
          onChange={(event) => setSessionDir(event.target.value)} />
      </label>
      <label className="tether-recursive"><input type="checkbox" checked={recursive} disabled={watching}
        onChange={(event) => setRecursive(event.target.checked)} /> Include subfolders</label>
      <div className="delivery-controls">
        <p className="delivery-note">Point your camera manufacturer's tether software at the watch folder. Only new, stable, decodable RAW/JPEG images are imported; existing files stay untouched.</p>
        <button type="button" className="btn btn-secondary" disabled={isStarting || (!watching && (!watchDir.trim() || !sessionDir.trim()))}
          onClick={() => watching ? onStop() : onStart(watchDir, sessionDir, recursive)}>
          {watching ? <Square size={13} /> : <Camera size={13} />}{watching ? "Stop watching" : isStarting ? "Starting..." : "Start watching"}
        </button>
      </div>
      {session && <div className="delivery-status" role="status">
        <strong>{session.status}</strong> · {session.captured_count} imported{session.failed_count > 0 ? ` · ${session.failed_count} failed` : ""}
        {session.last_error && <span className="delivery-error">{session.last_error}</span>}
      </div>}
    </details>
  );
}
