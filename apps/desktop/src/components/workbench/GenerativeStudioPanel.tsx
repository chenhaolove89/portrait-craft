import { tr } from "../../i18n";
import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { Brush, Eraser, Eye, Lasso, MousePointer2, Undo2, Users, X } from "lucide-react";
import { applyCleanup, loadCleanupBase, remapCleanupFaces, runPersonalGenerativeEdit, selectCleanupRegion } from "../../services/client";
import type { BrushStroke, CleanupBase, CleanupOutline, FaceEdit, PersonalGenerativeRunResult, SourcePoint } from "../../types/api";
import "./cleanup.css";

type Props = {
  inputPath?: string;
  cleanupId?: string | null;
  disabled?: boolean;
  faceEdits?: FaceEdit[];
  onApply: (id: string | null, edits: FaceEdit[]) => void;
  onOpenModelCenter?: () => void;
};

const EMPTY_FACE_EDITS: FaceEdit[] = [];

export function GenerativeStudioPanel({ inputPath, cleanupId, disabled, faceEdits = EMPTY_FACE_EDITS, onApply, onOpenModelCenter }: Props) {
  const [open, setOpen] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef<AbortController | null>(null);
  const onApplyRef = useRef(onApply);
  onApplyRef.current = onApply;
  const faceEditsRef = useRef(faceEdits);
  faceEditsRef.current = faceEdits;
  const faceEditsKey = useMemo(() => JSON.stringify(faceEdits), [faceEdits]);
  useEffect(() => () => {
    pending.current?.abort();
    pending.current = null;
    setRemoving(false);
  }, [inputPath, cleanupId, faceEditsKey, disabled]);

  async function clearLayer() {
    if (!inputPath || disabled || removing) return;
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setRemoving(true);
    setError("");
    try {
      const edits = await remapCleanupFaces({ input_path: inputPath, cleanup_id: cleanupId }, null, faceEditsRef.current, controller.signal);
      if (!controller.signal.aborted) onApplyRef.current(null, edits);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setRemoving(false);
      }
    }
  }
  return (
    <section className="inspector-card cleanup-panel">
      <h2 className="inspector-title">{tr("editWorkbench.aiRemoval")}</h2>
      <button className="btn btn-accent" type="button" disabled={!inputPath || disabled || removing} onClick={() => setOpen(true)}>
        <Eraser size={15} /> {cleanupId ? tr("generativeStudioPanel.continueRemoving") : tr("generativeStudioPanel.selectPeopleOrClutter")}
      </button>
      {cleanupId && <button type="button" className="btn btn-glass" disabled={disabled || removing} onClick={() => void clearLayer()}>
        {tr("generativeStudioPanel.removeCleanupLayer")}
      </button>}
      {error && <span role="alert">{error}</span>}
      {disabled && <span role="status">{tr("generativeStudioPanel.endThePresetTrialFirst")}</span>}
      <button type="button" className="link-btn" onClick={onOpenModelCenter}>{tr("generativeStudioPanel.manageRemovalModels")}</button>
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

type Tool = BrushStroke["mode"] | "people" | "point" | "lasso";

export function outlinePath(outline: CleanupOutline) {
  return outline.map((ring) => "M" + ring.map(([x, y]) => x + "," + y).join("L") + "Z").join("");
}

function drawOutline(canvas: HTMLCanvasElement, outline: CleanupOutline, expand: number) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !outline.length) return;
  const { width, height } = canvas;
  ctx.globalCompositeOperation = "source-over";
  ctx.strokeStyle = ctx.fillStyle = "#ff694d";
  ctx.lineJoin = "round";
  ctx.beginPath();
  for (const ring of outline) {
    ring.forEach(([x, y], i) => {
      if (i) ctx.lineTo(x * width, y * height);
      else ctx.moveTo(x * width, y * height);
    });
    ctx.closePath();
  }
  ctx.fill("evenodd");
  if (expand > 0) {
    ctx.lineWidth = 2 * expand * Math.min(width, height);
    ctx.stroke();
  }
}

function drawStroke(canvas: HTMLCanvasElement, stroke: BrushStroke, expand = 0) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = canvas;
  ctx.globalCompositeOperation = stroke.mode === "erase" ? "destination-out" : "source-over";
  ctx.strokeStyle = "#ff694d";
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.lineWidth = (stroke.size + (stroke.mode === "paint" ? 2 * expand : 0)) * Math.min(width, height);
  ctx.beginPath();
  const [x, y] = stroke.points[0];
  ctx.moveTo(x * width, y * height);
  for (const [u, v] of stroke.points) ctx.lineTo(u * width, v * height);
  ctx.stroke();
}

function CleanupDialog({ inputPath, cleanupId, faceEdits = EMPTY_FACE_EDITS, onApply, onClose }: Props & { inputPath: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const drawing = useRef<BrushStroke | null>(null);
  const request = useRef<AbortController | null>(null);
  const [base, setBase] = useState<CleanupBase>();
  const [result, setResult] = useState<PersonalGenerativeRunResult>();
  const [strokes, setStrokes] = useState<BrushStroke[]>([]);
  const [size, setSize] = useState(6);
  const [mode, setMode] = useState<Tool>("paint");
  const [outline, setOutline] = useState<CleanupOutline>([]);
  const [people, setPeople] = useState<CleanupOutline[]>([]);
  const [expand, setExpand] = useState(0);
  const selected = !!(outline.length || strokes.length);
  const brushMargin = outline.length ? 0 : expand;
  const [area, setArea] = useState(0);
  const [target, setTarget] = useState<"object" | "bystander">("object");
  const [busy, setBusy] = useState(tr("generativeStudioPanel.readingOriginal"));
  const [error, setError] = useState("");
  const [compare, setCompare] = useState(false);

  useEffect(() => {
    const el = dialog.current;
    if (!el) return;
    if (!el.open) {
      el.showModal?.();
    }
    const controller = new AbortController();
    request.current = controller;
    void loadCleanupBase({ input_path: inputPath, cleanup_id: cleanupId }, controller.signal)
      .then((data) => { if (!controller.signal.aborted) setBase(data); })
      .catch((err) => { if (!controller.signal.aborted) setError(String(err.message ?? err)); })
      .finally(() => { if (!controller.signal.aborted) setBusy(""); });
    return () => {
      request.current?.abort();
      if (el.open) el.close?.();
    };
  }, [inputPath, cleanupId]);

  function redraw() {
    const canvas = overlay.current;
    if (!canvas) return;
    canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    drawOutline(canvas, outline, expand);
    for (const stroke of strokes) drawStroke(canvas, stroke, brushMargin);
  }
  useEffect(() => {
    redraw();
    const canvas = overlay.current;
    if (!canvas || !selected || result) return;
    // Estimate only the coloured overlay. Native mask validation remains authoritative.
    const sample = document.createElement("canvas");
    const scale = Math.min(1, 384 / Math.max(canvas.width, canvas.height));
    sample.width = Math.max(1, Math.round(canvas.width * scale));
    sample.height = Math.max(1, Math.round(canvas.height * scale));
    const ctx = sample.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(canvas, 0, 0, sample.width, sample.height);
    const { data } = ctx.getImageData(0, 0, sample.width, sample.height);
    let sum = 0;
    for (let i = 3; i < data.length; i += 4) sum += data[i];
    setArea(sum / (255 * sample.width * sample.height));
  }, [outline, expand, strokes, result]);

  function choose(paths: CleanupOutline, person: boolean) {
    setError("");
    setOutline(paths);
    setMode("paint");
    setExpand(person ? .01 : .004);
    if (person) setTarget("bystander");
  }

  function undo() {
    setError("");
    if ((!outline.length && strokes.length <= 1) || !strokes.length) {
      setMode("paint");
      setExpand(0);
    }
    if (strokes.length) setStrokes((items) => items.slice(0, -1));
    else { setOutline([]); setExpand(0); }
  }

  async function detect(at?: SourcePoint) {
    if (busy || !base || selected || drawing.current) return;
    setError("");
    if (!at && people.length) { setMode("people"); return; }
    const controller = new AbortController();
    request.current = controller;
    setBusy(at ? tr("generativeStudioPanel.detectingSelection") : tr("generativeStudioPanel.detectingPeople"));
    try {
      const { outlines } = await selectCleanupRegion(
        { input_path: inputPath, cleanup_id: cleanupId }, base.source_sha256, at, controller.signal,
      );
      if (controller.signal.aborted) return;
      if (!outlines.length) {
        setError(at ? tr("generativeStudioPanel.targetNotFoundClickElsewhereOr") : tr("generativeStudioPanel.noPeopleDetectedTryClickingOr"));
      } else if (at) {
        choose(outlines[0], false);
      } else {
        setPeople(outlines);
        setMode("people");
      }
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!controller.signal.aborted) setBusy("");
    }
  }

  function point(e: PointerEvent<HTMLCanvasElement>) {
    return cleanupPoint(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect());
  }
  function start(e: PointerEvent<HTMLCanvasElement>) {
    if (busy || result || !e.isPrimary || e.button !== 0 || drawing.current) return;
    if (mode === "people") return;
    e.preventDefault();
    if (mode === "point") { void detect(point(e)); return; }
    if (strokes.length >= 64) { setError(tr("generativeStudioPanel.64StrokesMaxUndoOrFinish")); return; }
    setError("");
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
    drawing.current = { mode: mode === "lasso" ? "paint" : mode, size: size / 100, flow: 1, feather: 0, points: [point(e)] };
    if (mode !== "lasso") drawStroke(e.currentTarget, drawing.current, brushMargin);
  }
  function move(e: PointerEvent<HTMLCanvasElement>) {
    const stroke = drawing.current;
    if (!stroke || !e.isPrimary || stroke.points.length >= 1024) return;
    const next = point(e);
    const prev = stroke.points.at(-1)!;
    stroke.points.push(next);
    if (mode === "lasso") {
      redraw();
      drawOutline(e.currentTarget, [stroke.points], 0);
      const ctx = e.currentTarget.getContext("2d");
      if (ctx) { ctx.lineWidth = 2; ctx.stroke(); }
    } else {
      drawStroke(e.currentTarget, { ...stroke, points: [prev, next] }, brushMargin);
    }
  }
  function finish(e: PointerEvent<HTMLCanvasElement>) {
    const stroke = drawing.current;
    if (!stroke || !e.isPrimary) return;
    move(e);
    drawing.current = null;
    try {
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if (mode === "lasso") {
      if (stroke.points.length < 3) { setError(tr("generativeStudioPanel.holdAndOutlineTheTarget")); redraw(); return; }
      setOutline([stroke.points]);
      setExpand(0);
      setMode("paint");
    } else {
      setStrokes((items) => [...items, stroke]);
    }
  }

  const latestOnApplyRef = useRef(onApply);
  latestOnApplyRef.current = onApply;
  const latestFaceEditsRef = useRef(faceEdits);
  latestFaceEditsRef.current = faceEdits;

  async function run() {
    if (busy || !base || drawing.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(result ? tr("generativeStudioPanel.savingLayer") : tr("generativeStudioPanel.checkingFacesAndRemoving"));
    setError("");
    const source = { input_path: inputPath, cleanup_id: cleanupId };
    try {
      if (result) {
        const saved = await applyCleanup(source, result.result_id, controller.signal);
        const edits = await remapCleanupFaces(source, saved.cleanup_id, latestFaceEditsRef.current, controller.signal);
        if (!controller.signal.aborted) latestOnApplyRef.current(saved.cleanup_id, edits);
      } else {
        const candidate = await runPersonalGenerativeEdit({
          ...source, source_sha256: base.source_sha256, strokes, target,
          outline, expand,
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
    <dialog ref={dialog} className="cleanup-dialog" aria-label={tr("editWorkbench.aiRemoval")}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === "Escape" && busy) {
          e.preventDefault();
        }
      }}
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}>
      <header>
        <strong>{tr("editWorkbench.aiRemoval")}</strong>
        {result ? <span>{result.model_id} · {(result.fraction * 100).toFixed(2)}%</span> : <>
          {selected && <output className={area > .1 ? "cleanup-over" : ""}>{tr("generativeStudioPanel.selected")} {(area * 100).toFixed(2)}%</output>}
          <span>{tr("generativeStudioPanel.originalCoordinates10PerPass15")}</span>
        </>}
        <button
          type="button"
          className="btn btn-glass"
          aria-label={tr("generativeStudioPanel.cancelAndClose")}
          disabled={!!busy}
          title={busy ? tr("generativeStudioPanel.pleaseWait", { busy }) : tr("generativeStudioPanel.cancelAndClose")}
          onClick={() => { if (!busy) onClose(); }}
        ><X size={16} /></button>
      </header>
      <div className="cleanup-stage">
        {base && <div className="cleanup-image">
          <img src={result && !compare ? result.evaluated : base.baseline} draggable={false}
            alt={result && !compare ? tr("generativeStudioPanel.afterRemoval") : tr("generativeStudioPanel.beforeRemoval")}
            onLoad={(e) => {
              if (overlay.current) {
                overlay.current.width = e.currentTarget.naturalWidth;
                overlay.current.height = e.currentTarget.naturalHeight;
                redraw();
              }
            }} />
          <canvas ref={overlay} hidden={!!result} aria-label={tr("generativeStudioPanel.paintAreaToRemove")}
            onPointerDown={start} onPointerMove={move} onPointerUp={finish}
            onPointerCancel={() => { drawing.current = null; redraw(); }}
            onLostPointerCapture={() => { if (drawing.current) { drawing.current = null; redraw(); } }} />
          {!result && mode === "people" && (
            <svg className="cleanup-people" viewBox="0 0 1 1" preserveAspectRatio="none" aria-label={tr("generativeStudioPanel.detectedPeople")}>
              {people.map((paths, i) => (
                <path key={i} role="button" tabIndex={0} aria-label={tr("generativeStudioPanel.selectPerson") + " " + (i + 1)}
                  d={outlinePath(paths)} fillRule="evenodd" vectorEffect="non-scaling-stroke"
                  onClick={() => choose(paths, true)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(paths, true); }
                  }} />
              ))}
            </svg>
          )}
        </div>}
        {busy && <span className="cleanup-busy" role="status">{busy}</span>}
      </div>
      {error && <div role="alert">{error}</div>}
      {!error && base && !base.model_id && <div role="alert">{tr("generativeStudioPanel.installLamaOrMiGanIn")}</div>}
      {!result && !busy && !error && base?.model_id && (
        <div className="cleanup-hint" role="status">
          {mode === "people" ? tr("generativeStudioPanel.detected") + " " + people.length + " " + tr("generativeStudioPanel.peopleClickDistantBystandersToRemove")
            : mode === "point" ? tr("generativeStudioPanel.clickInsideTheTargetRefineBy")
            : mode === "lasso" ? tr("generativeStudioPanel.drawAroundTheTargetReleaseTo")
            : target === "bystander" ? tr("generativeStudioPanel.includeTheBystanderSHeadAnd")
            : ""}
        </div>
      )}
      {!result && <div className="cleanup-tools" role="group" aria-label={tr("generativeStudioPanel.selectionTools")}>
        {!selected && <>
          <button type="button" className="btn btn-glass" disabled={!!busy} aria-pressed={mode === "people"}
            onClick={() => void detect()}><Users size={15} />{tr("generativeStudioPanel.detectPeople")}</button>
          <button type="button" className="btn btn-glass" disabled={!!busy} aria-pressed={mode === "point"}
            onClick={() => { setError(""); setMode("point"); }}><MousePointer2 size={14} />{tr("localBrushControls.aiSelect")}</button>
          <button type="button" className="btn btn-glass" disabled={!!busy} aria-pressed={mode === "lasso"}
            onClick={() => { setError(""); setMode("lasso"); }}><Lasso size={14} />{tr("generativeStudioPanel.lasso")}</button>
        </>}
        <button type="button" className="btn btn-glass" disabled={!!busy} aria-pressed={mode === "paint"}
          onClick={() => { setError(""); setMode("paint"); }}><Brush size={14} />{selected ? tr("generativeStudioPanel.addPaint") : tr("generativeStudioPanel.paint")}</button>
        <button type="button" className="btn btn-glass" disabled={!!busy || !selected} aria-pressed={mode === "erase"}
          onClick={() => { setError(""); setMode("erase"); }}><Eraser size={14} />{tr("manualRepairControls.erase")}</button>
        {(mode === "paint" || mode === "erase") && <label>{tr("generativeStudioPanel.brush")}
          <input aria-label={tr("generativeStudioPanel.brushSize")} type="range" min={.2} step={.2} max={20} value={size}
            disabled={!!busy} onChange={(e) => setSize(+e.target.value)} />
          <output>{size}%</output>
        </label>}
        {selected && <label>{tr("generativeStudioPanel.expandSelection")}
          <input aria-label={tr("generativeStudioPanel.expandSelection")} type="range" min={0} max={30} value={Math.round(expand * 1000)}
            aria-valuetext={(expand * 100).toFixed(1) + "%"} disabled={!!busy}
            onChange={(e) => { setError(""); setExpand(+e.target.value / 1000); }} />
          <output>{(expand * 100).toFixed(1)}%</output>
        </label>}
      </div>}
      <footer>
        {!result ? <>
          <select aria-label={tr("generativeStudioPanel.removalTarget")} disabled={!!busy} value={target}
            onChange={(e) => { setError(""); setTarget(e.target.value === "object" ? "object" : "bystander"); }}>
            <option value="object">{tr("generativeStudioPanel.clutter")}</option><option value="bystander">{tr("generativeStudioPanel.distantPeople")}</option>
          </select>
          <button type="button" className="btn btn-glass" disabled={!!busy || !selected}
            onClick={undo}><Undo2 size={14} />{tr("workbenchPanels.undo")}</button>
          {selected && <button type="button" className="btn btn-glass" disabled={!!busy}
            onClick={() => {
              setStrokes([]); setOutline([]); setExpand(0); setError(""); setMode("paint");
            }}>{tr("generativeStudioPanel.clearSelection")}</button>}
        </> : <>
          <button type="button" className="btn btn-glass" disabled={!!busy} onClick={() => { setResult(undefined); setCompare(false); setError(""); }}>{tr("generativeStudioPanel.refineSelection")}</button>
          <button type="button" className="btn btn-glass" aria-pressed={compare} onClick={() => setCompare(!compare)}>
            <Eye size={14} />{compare ? tr("generativeStudioPanel.showResult") : tr("generativeStudioPanel.showBefore")}
          </button>
        </>}
        <button type="button" className="btn btn-accent" onClick={() => void run()}
          disabled={!!busy || !base?.model_id || !selected || compare}>{result ? tr("generativeStudioPanel.applyToEdit") : tr("generativeStudioPanel.previewRemoval")}</button>
      </footer>
    </dialog>
  );
}
