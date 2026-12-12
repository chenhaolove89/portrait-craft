import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { Brush, Eraser, Eye, Undo2, X } from "lucide-react";
import { applyCleanup, loadCleanupBase, remapCleanupFaces, runPersonalGenerativeEdit } from "../../services/client";
import type { BrushStroke, CleanupBase, FaceEdit, PersonalGenerativeRunResult, SourcePoint } from "../../types/api";
import "./cleanup.css";

type Props = {
  inputPath?: string;
  cleanupId?: string | null;
  disabled?: boolean;
  faceEdits?: FaceEdit[];
  onApply: (id: string | null, edits: FaceEdit[]) => void;
  onOpenModelCenter?: () => void;
};

export function GenerativeStudioPanel({ inputPath, cleanupId, disabled, faceEdits = [], onApply, onOpenModelCenter }: Props) {
  const [open, setOpen] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), [inputPath, cleanupId, faceEdits]);

  async function clearLayer() {
    if (!inputPath || removing) return;
    const controller = new AbortController();
    pending.current = controller;
    setRemoving(true);
    setError("");
    try {
      const edits = await remapCleanupFaces({ input_path: inputPath, cleanup_id: cleanupId }, null, faceEdits, controller.signal);
      if (!controller.signal.aborted) onApply(null, edits);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemoving(false);
    }
  }
  return (
    <section className="inspector-card cleanup-panel">
      <h2 className="inspector-title">AI 局部消除</h2>
      <button className="btn btn-accent" type="button" disabled={!inputPath || disabled || removing} onClick={() => setOpen(true)}>
        <Eraser size={15} /> {cleanupId ? "继续消除" : "涂抹路人或杂物"}
      </button>
      {cleanupId && <button type="button" className="btn btn-glass" disabled={disabled || removing} onClick={() => void clearLayer()}>
        移除消除图层
      </button>}
      {error && <span role="alert">{error}</span>}
      {disabled && <span role="status">请先结束预设试看。</span>}
      <button type="button" className="link-btn" onClick={onOpenModelCenter}>管理消除模型</button>
      {open && inputPath && !disabled && <CleanupDialog
        inputPath={inputPath} cleanupId={cleanupId} onClose={() => setOpen(false)}
        faceEdits={faceEdits} onApply={(id, edits) => { setOpen(false); onApply(id, edits); }}
      />}
    </section>
  );
}

export function cleanupPoint(x: number, y: number, rect: Pick<DOMRect, "left" | "top" | "width" | "height">): SourcePoint {
  const unit = (n: number) => Math.min(1, Math.max(0, n));
  return [unit((x - rect.left) / rect.width), unit((y - rect.top) / rect.height)];
}

function drawStroke(canvas: HTMLCanvasElement, stroke: BrushStroke) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = canvas;
  ctx.globalCompositeOperation = stroke.mode === "erase" ? "destination-out" : "source-over";
  ctx.strokeStyle = "#ff694d";
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.lineWidth = stroke.size * Math.min(width, height);
  ctx.beginPath();
  const [x, y] = stroke.points[0];
  ctx.moveTo(x * width, y * height);
  for (const [u, v] of stroke.points) ctx.lineTo(u * width, v * height);
  ctx.stroke();
}

function CleanupDialog({ inputPath, cleanupId, faceEdits = [], onApply, onClose }: Props & { inputPath: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const drawing = useRef<BrushStroke | null>(null);
  const request = useRef<AbortController | null>(null);
  const [base, setBase] = useState<CleanupBase>();
  const [result, setResult] = useState<PersonalGenerativeRunResult>();
  const [strokes, setStrokes] = useState<BrushStroke[]>([]);
  const [size, setSize] = useState(6);
  const [mode, setMode] = useState<BrushStroke["mode"]>("paint");
  const [target, setTarget] = useState<"object" | "bystander">("object");
  const [busy, setBusy] = useState("正在读取原片…");
  const [error, setError] = useState("");
  const [compare, setCompare] = useState(false);

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    const controller = new AbortController();
    request.current = controller;
    void loadCleanupBase({ input_path: inputPath, cleanup_id: cleanupId }, controller.signal)
      .then((data) => { if (!controller.signal.aborted) setBase(data); })
      .catch((err) => { if (!controller.signal.aborted) setError(String(err.message ?? err)); })
      .finally(() => { if (!controller.signal.aborted) setBusy(""); });
    return () => {
      request.current?.abort();
      el.close();
    };
  }, [inputPath, cleanupId]);

  function redraw() {
    const canvas = overlay.current;
    if (!canvas) return;
    canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    for (const stroke of strokes) drawStroke(canvas, stroke);
  }
  useEffect(redraw, [strokes, result]);

  function point(e: PointerEvent<HTMLCanvasElement>) {
    return cleanupPoint(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect());
  }
  function start(e: PointerEvent<HTMLCanvasElement>) {
    if (busy || result || !e.isPrimary || e.button !== 0 || drawing.current) return;
    if (strokes.length >= 64) { setError("最多 64 笔，请先撤销或完成本次消除。"); return; }
    setError("");
    e.currentTarget.setPointerCapture(e.pointerId);
    drawing.current = { mode, size: size / 100, flow: 1, feather: 0, points: [point(e)] };
    drawStroke(e.currentTarget, drawing.current);
  }
  function move(e: PointerEvent<HTMLCanvasElement>) {
    const stroke = drawing.current;
    if (!stroke || !e.isPrimary || stroke.points.length >= 1024) return;
    const next = point(e);
    const prev = stroke.points.at(-1)!;
    stroke.points.push(next);
    drawStroke(e.currentTarget, { ...stroke, points: [prev, next] });
  }
  function finish(e: PointerEvent<HTMLCanvasElement>) {
    const stroke = drawing.current;
    if (!stroke || !e.isPrimary) return;
    move(e);
    drawing.current = null;
    setStrokes((items) => [...items, stroke]);
  }

  async function run() {
    if (busy || !base || drawing.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(result ? "正在保存图层…" : "正在检查人脸并消除…");
    setError("");
    const source = { input_path: inputPath, cleanup_id: cleanupId };
    try {
      if (result) {
        const saved = await applyCleanup(source, result.result_id, controller.signal);
        const edits = await remapCleanupFaces(source, saved.cleanup_id, faceEdits, controller.signal);
        if (!controller.signal.aborted) onApply(saved.cleanup_id, edits);
      } else {
        const candidate = await runPersonalGenerativeEdit({
          ...source, source_sha256: base.source_sha256, strokes, target,
        }, { signal: controller.signal });
        if (!controller.signal.aborted) setResult(candidate);
      }
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!controller.signal.aborted) setBusy("");
    }
  }

  return (
    <dialog ref={dialog} className="cleanup-dialog" aria-label="AI 局部消除"
      onKeyDown={(e) => e.stopPropagation()} onCancel={onClose}>
      <header>
        <strong>AI 局部消除</strong>
        <span>{result ? result.model_id + " · " + (result.fraction * 100).toFixed(2) + "%" : "原片坐标 · 单次 ≤ 10% · 累计 ≤ 15%"}</span>
        <button type="button" className="btn btn-glass" aria-label="取消并关闭" onClick={onClose}><X size={16} /></button>
      </header>
      <div className="cleanup-stage">
        {base && <div className="cleanup-image">
          <img src={result && !compare ? result.evaluated : base.baseline} draggable={false}
            alt={result && !compare ? "消除后" : "消除前"}
            onLoad={(e) => {
              if (overlay.current) {
                overlay.current.width = e.currentTarget.naturalWidth;
                overlay.current.height = e.currentTarget.naturalHeight;
                redraw();
              }
            }} />
          <canvas ref={overlay} hidden={!!result} aria-label="涂抹消除区域"
            onPointerDown={start} onPointerMove={move} onPointerUp={finish}
            onPointerCancel={() => { drawing.current = null; redraw(); }}
            onLostPointerCapture={() => { if (drawing.current) { drawing.current = null; redraw(); } }} />
        </div>}
        {busy && <span className="cleanup-busy" role="status">{busy}</span>}
      </div>
      {error && <div role="alert">{error}</div>}
      {!error && base && !base.model_id && <div role="alert">请先在模型中心安装 LaMa 或 MI-GAN。</div>}
      {!result && target === "bystander" && <div>请完整涂抹远处路人的头部和身体，避开保留人物。</div>}
      <footer>
        {!result ? <>
          <select aria-label="消除目标" disabled={!!busy} value={target}
            onChange={(e) => setTarget(e.target.value === "object" ? "object" : "bystander")}>
            <option value="object">去杂物</option><option value="bystander">去远处路人</option>
          </select>
          <button type="button" className="btn btn-glass" aria-pressed={mode === "paint"} onClick={() => setMode("paint")}><Brush size={14} />涂抹</button>
          <button type="button" className="btn btn-glass" aria-pressed={mode === "erase"} onClick={() => setMode("erase")}><Eraser size={14} />擦除</button>
          <input aria-label="笔刷大小" type="range" min={1} max={20} value={size} onChange={(e) => setSize(+e.target.value)} />
          <button type="button" className="btn btn-glass" disabled={!!busy || !strokes.length}
            onClick={() => { setError(""); setStrokes((s) => s.slice(0, -1)); }}><Undo2 size={14} />撤销</button>
        </> : <>
          <button type="button" className="btn btn-glass" disabled={!!busy} onClick={() => { setResult(undefined); setCompare(false); setError(""); }}>调整选区</button>
          <button type="button" className="btn btn-glass" aria-pressed={compare} onClick={() => setCompare(!compare)}>
            <Eye size={14} />{compare ? "查看结果" : "查看消除前"}
          </button>
        </>}
        <button type="button" className="btn btn-accent" onClick={() => void run()}
          disabled={!!busy || !base?.model_id || !strokes.length || compare}>{result ? "应用到精修" : "预览消除"}</button>
      </footer>
    </dialog>
  );
}
