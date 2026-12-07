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
      <summary><Camera size={14} /> 联机拍摄 {session && <span>已导入 {session.captured_count} 张</span>}</summary>
      <label className="field"><span>相机监视文件夹</span>
        <input aria-label="相机监视文件夹" value={watchDir} disabled={watching}
          onChange={(event) => setWatchDir(event.target.value)} />
      </label>
      <label className="field"><span>拍摄导入文件夹</span>
        <input aria-label="拍摄导入文件夹" value={sessionDir} disabled={watching}
          onChange={(event) => setSessionDir(event.target.value)} />
      </label>
      <label className="tether-recursive"><input type="checkbox" checked={recursive} disabled={watching}
        onChange={(event) => setRecursive(event.target.checked)} /> 包含子文件夹</label>
      <div className="delivery-controls">
        <p className="delivery-note">将相机联机软件的保存路径设为监视文件夹。</p>
        <button type="button" className="btn btn-secondary" disabled={isStarting || (!watching && (!watchDir.trim() || !sessionDir.trim()))}
          onClick={() => watching ? onStop() : onStart(watchDir, sessionDir, recursive)}>
          {watching ? <Square size={13} /> : <Camera size={13} />}{watching ? "停止监视" : isStarting ? "正在启动…" : "开始监视"}
        </button>
      </div>
      {session && <div className="delivery-status" role="status">
        <strong>{session.status}</strong> · {session.captured_count} imported{session.failed_count > 0 ? ` · ${session.failed_count} failed` : ""}
        {session.last_error && <span className="delivery-error">{session.last_error}</span>}
      </div>}
    </details>
  );
}
