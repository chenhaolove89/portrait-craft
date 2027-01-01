import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { brushDisplaySize, toFramedPointUnclamped, toSourcePoint } from "../services/framing";
import {
  appendInterpolatedStrokePoint,
  compactStrokePressures,
  resolvePointerDynamics,
} from "../services/tabletBrush";
import type {
  BrushSettings,
  BrushStroke,
  EditPreview,
  Framing,
  SourcePoint,
} from "../types/api";

interface LocalMaskCanvasProps {
  preview: EditPreview;
  framing: Framing;
  strokes?: readonly BrushStroke[];
  opacity?: number;
  maskColor?: string;
  brush: BrushSettings;
  pressureSensitivity?: number;
  active: boolean;
  showMask: boolean;
  hasExternalMask?: boolean;
  onStroke: (stroke: BrushStroke) => void;
  cloneSource?: SourcePoint | null;
  onPickSource?: (source: SourcePoint) => void;
  label?: string;
}

interface Cursor {
  nx: number;
  ny: number;
  isPen?: boolean;
  pressure?: number;
}

function paintStroke(
  context: CanvasRenderingContext2D,
  stroke: BrushStroke,
  sourceSize: [number, number],
  framing: Framing,
  opacity: number,
  maskColor = "#f0a15c",
  standaloneDraft = false,
) {
  const size: [number, number] = [context.canvas.width, context.canvas.height];
  const diameter = brushDisplaySize(stroke.size, sourceSize, framing, size);
  const points = stroke.points.map((point) => {
    const framed = toFramedPointUnclamped(point, sourceSize, framing);
    return [framed[0] * size[0], framed[1] * size[1]];
  });
  const baseAlpha = stroke.flow * opacity * 0.55;
  const eraseAsOverlay = standaloneDraft && stroke.mode === "erase";
  const drawColor = eraseAsOverlay ? "#6eb9ff" : maskColor;
  context.globalCompositeOperation = stroke.mode === "erase" && !eraseAsOverlay ? "destination-out" : "source-over";
  context.strokeStyle = drawColor;
  context.fillStyle = drawColor;
  context.lineWidth = diameter;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.filter = `blur(${Math.max(0.35, diameter * stroke.feather * 0.25)}px)`;

  const pressures = stroke.pressures;
  const hasPressure =
    Array.isArray(pressures) &&
    pressures.length === points.length &&
    pressures.some((p) => p < 0.995);

  if (!hasPressure) {
    context.globalAlpha = baseAlpha;
    context.beginPath();
    if (points.length === 1) {
      context.arc(points[0][0], points[0][1], diameter / 2, 0, Math.PI * 2);
      context.fill();
    } else {
      context.moveTo(points[0][0], points[0][1]);
      points.slice(1).forEach(([x, y]) => context.lineTo(x, y));
      context.stroke();
    }
    return;
  }

  if (points.length === 1) {
    context.globalAlpha = baseAlpha * pressures[0];
    context.beginPath();
    context.arc(points[0][0], points[0][1], diameter / 2, 0, Math.PI * 2);
    context.fill();
    return;
  }

  for (let i = 0; i < points.length - 1; i += 1) {
    const pAvg = 0.5 * (pressures[i] + pressures[i + 1]);
    context.globalAlpha = Math.max(0.02, baseAlpha * pAvg);
    context.beginPath();
    context.moveTo(points[i][0], points[i][1]);
    context.lineTo(points[i + 1][0], points[i + 1][1]);
    context.stroke();
  }
}

export function LocalMaskCanvas({
  preview, framing, strokes, opacity = 1, maskColor = "#f0a15c", brush,
  pressureSensitivity = 0.85, active, showMask, hasExternalMask = false, onStroke,
  cloneSource, onPickSource, label = tr("localMaskCanvas.localMaskPaintingCanvas"),
}: LocalMaskCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const draftRef = useRef<BrushStroke | null>(null);
  const draftPressuresRef = useRef<number[]>([]);
  const activePointerIdRef = useRef<number | null>(null);
  const [draft, setDraft] = useState<BrushStroke | null>(null);
  const [cursor, setCursor] = useState<Cursor | null>(null);
  const [canvasSize, setCanvasSize] = useState<[number, number]>([0, 0]);
  const samplePosition = cloneSource ? toFramedPointUnclamped(cloneSource, preview.source_size, framing) : null;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const syncSize = () => {
      const rect = canvas.getBoundingClientRect();
      const nw = Math.round(rect.width);
      const nh = Math.round(rect.height);
      if (nw > 0 && nh > 0) {
        setCanvasSize((prev) => (prev[0] === nw && prev[1] === nh ? prev : [nw, nh]));
      }
    };
    syncSize();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(syncSize);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const image = canvas?.parentElement?.querySelector("img");
    if (!canvas || !image) return;
    const draw = () => {
      if (!image.naturalWidth || !image.naturalHeight) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const context = canvas.getContext("2d");
      if (!context || (!showMask && !draft)) return;
      const hasClientPaint = Boolean(strokes?.some((s) => s.mode !== "erase"));
      const eraseDraftAsOverlay = !showMask || (hasExternalMask && !hasClientPaint);
      const visibleStrokes = showMask
        ? [...(strokes ?? []), ...(draft ? [draft] : [])]
        : (draft ? [draft] : []);
      visibleStrokes.forEach((stroke) => paintStroke(
        context, stroke, preview.source_size, framing, opacity, maskColor,
        stroke === draft ? eraseDraftAsOverlay : false,
      ));
      context.filter = "none";
      context.globalAlpha = 1;
      context.globalCompositeOperation = "source-over";
    };
    draw();
    image.addEventListener("load", draw);
    return () => image.removeEventListener("load", draw);
  }, [draft, framing, hasExternalMask, maskColor, opacity, preview.source_size, showMask, strokes]);

  const locate = (event: PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nw = Math.round(rect.width);
    const nh = Math.round(rect.height);
    if (nw > 0 && nh > 0) {
      setCanvasSize((prev) => (prev[0] === nw && prev[1] === nh ? prev : [nw, nh]));
    }
    const rawX = (event.clientX - rect.left) / rect.width;
    const rawY = (event.clientY - rect.top) / rect.height;
    const point: SourcePoint = [rawX, rawY];
    return {
      source: toSourcePoint(point, preview.source_size, framing),
      cursor: {
        nx: Math.max(0, Math.min(1, rawX)),
        ny: Math.max(0, Math.min(1, rawY)),
      },
    };
  };

  const pointerDown = (event: PointerEvent<HTMLCanvasElement>) => {
    if (!active || event.button !== 0 || !event.isPrimary || draftRef.current) return;
    event.preventDefault();
    const located = locate(event);
    if (!located) return;
    const { source, cursor: nextCursor } = located;
    if (onPickSource && (event.altKey || !cloneSource)) {
      onPickSource(source);
      return;
    }
    const dyn = resolvePointerDynamics(event, pressureSensitivity);
    const pressures = [dyn.effectivePressure];
    const compactP = compactStrokePressures(pressures, 1);
    const stroke: BrushStroke = {
      ...brush,
      points: [source],
      ...(compactP ? { pressures: compactP } : {}),
    };
    draftRef.current = stroke;
    draftPressuresRef.current = pressures;
    activePointerIdRef.current = event.pointerId;
    setDraft(stroke);
    setCursor({ ...nextCursor, isPen: dyn.isPen, pressure: dyn.effectivePressure });
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
  };

  const pointerMove = (event: PointerEvent<HTMLCanvasElement>) => {
    const current = draftRef.current;
    if (current && activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const located = locate(event);
    if (!located) return;
    const { source, cursor: nextCursor } = located;
    const prevP = draftPressuresRef.current.at(-1);
    const dyn = resolvePointerDynamics(event, pressureSensitivity, prevP);
    setCursor({ ...nextCursor, isPen: dyn.isPen, pressure: dyn.effectivePressure });
    if (!current || !active) return;
    event.preventDefault();
    const appended = appendInterpolatedStrokePoint(
      current.points,
      draftPressuresRef.current,
      source,
      dyn.effectivePressure,
      { radiusNorm: brush.size * 0.5, maxPoints: 1024 },
    );
    if (!appended.changed) return;
    draftPressuresRef.current = appended.pressures;
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    const next: BrushStroke = {
      ...current,
      points: appended.points,
      ...(compactP ? { pressures: compactP } : {}),
    };
    draftRef.current = next;
    setDraft(next);
  };

  const pointerUp = (event: PointerEvent<HTMLCanvasElement>) => {
    const currentDraft = draftRef.current;
    if (!currentDraft) return;
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const savedPressures = draftPressuresRef.current;
    draftRef.current = null;
    draftPressuresRef.current = [];
    activePointerIdRef.current = null;
    setDraft(null);
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    const located = locate(event);
    const endPoint = located ? located.source : currentDraft.points[currentDraft.points.length - 1];
    const dyn = resolvePointerDynamics(event, pressureSensitivity, savedPressures.at(-1));
    const appended = appendInterpolatedStrokePoint(
      currentDraft.points,
      savedPressures,
      endPoint,
      dyn.effectivePressure,
      { radiusNorm: brush.size * 0.5, maxPoints: 1024, force: true },
    );
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    const stroke: BrushStroke = {
      ...currentDraft,
      points: appended.points,
      ...(compactP ? { pressures: compactP } : {}),
    };
    if (active) onStroke(stroke);
  };

  useEffect(() => {
    const onWindowBlur = () => {
      if (!draftRef.current && activePointerIdRef.current === null) return;
      draftRef.current = null;
      draftPressuresRef.current = [];
      activePointerIdRef.current = null;
      setDraft(null);
      setCursor(null);
    };
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      draftRef.current = null;
      draftPressuresRef.current = [];
      activePointerIdRef.current = null;
    };
  }, []);

  const cancelDraftOnly = (event: PointerEvent<HTMLCanvasElement>) => {
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    draftRef.current = null;
    draftPressuresRef.current = [];
    activePointerIdRef.current = null;
    setDraft(null);
  };

  const cancelPointer = (event: PointerEvent<HTMLCanvasElement>) => {
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    cancelDraftOnly(event);
    setCursor(null);
  };

  const displayDiameter = resolveLocalMaskCursorDiameter(
    brush.size,
    preview.source_size,
    framing,
    canvasSize,
  );

  return (
    <>
      <canvas ref={canvasRef} className={`local-mask-canvas ${active ? "painting" : ""}`}
        aria-label={label} data-local-mask={active ? "active" : "inactive"}
        onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
        onPointerCancel={cancelPointer} onLostPointerCapture={cancelDraftOnly}
        onPointerLeave={() => { if (!draftRef.current) setCursor(null); }} />
      {active && cursor && <div className={`brush-cursor ${brush.mode}`} aria-hidden="true" style={{
        left: `${cursor.nx * 100}%`,
        top: `${cursor.ny * 100}%`,
        width: `${displayDiameter}px`,
        height: `${displayDiameter}px`,
      }} />}
      {active && onPickSource && samplePosition && samplePosition.every((value) => value >= 0 && value <= 1) && (
        <div className="clone-sample" aria-hidden="true" style={{
          left: `${samplePosition[0] * 100}%`, top: `${samplePosition[1] * 100}%`,
        }} />
      )}
    </>
  );
}

export function resolveLocalMaskCursorDiameter(
  brushSize: number,
  sourceSize: [number, number],
  framing: Framing,
  canvasSize: [number, number],
): number {
  return canvasSize[0] > 0 && canvasSize[1] > 0
    ? brushDisplaySize(brushSize, sourceSize, framing, canvasSize)
    : Math.max(10, brushSize * 420);
}
