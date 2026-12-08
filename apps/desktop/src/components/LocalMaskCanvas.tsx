import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { appendStrokePoint } from "../services/local";
import { brushDisplaySize, toFramedPoint, toSourcePoint } from "../services/framing";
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
  active: boolean;
  showMask: boolean;
  onStroke: (stroke: BrushStroke) => void;
  cloneSource?: SourcePoint | null;
  onPickSource?: (source: SourcePoint) => void;
  label?: string;
}

interface Cursor {
  x: number;
  y: number;
  size: number;
}

function paintStroke(
  context: CanvasRenderingContext2D,
  stroke: BrushStroke,
  sourceSize: [number, number],
  framing: Framing,
  opacity: number,
  maskColor = "#f0a15c",
) {
  const size: [number, number] = [context.canvas.width, context.canvas.height];
  const diameter = brushDisplaySize(stroke.size, sourceSize, framing, size);
  const points = stroke.points.map((point) => {
    const framed = toFramedPoint(point, sourceSize, framing);
    return [framed[0] * size[0], framed[1] * size[1]];
  });
  context.globalCompositeOperation = stroke.mode === "erase" ? "destination-out" : "source-over";
  context.globalAlpha = stroke.flow * opacity * 0.55;
  context.strokeStyle = maskColor;
  context.fillStyle = maskColor;
  context.lineWidth = diameter;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.filter = `blur(${Math.max(0.35, diameter * stroke.feather * 0.25)}px)`;
  context.beginPath();
  if (points.length === 1) {
    context.arc(points[0][0], points[0][1], diameter / 2, 0, Math.PI * 2);
    context.fill();
  } else {
    context.moveTo(points[0][0], points[0][1]);
    points.slice(1).forEach(([x, y]) => context.lineTo(x, y));
    context.stroke();
  }
}

export function LocalMaskCanvas({
  preview, framing, strokes, opacity = 1, maskColor = "#f0a15c", brush, active, showMask, onStroke,
  cloneSource, onPickSource, label = "Local mask painting canvas",
}: LocalMaskCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const draftRef = useRef<BrushStroke | null>(null);
  const [draft, setDraft] = useState<BrushStroke | null>(null);
  const [cursor, setCursor] = useState<Cursor | null>(null);
  const samplePosition = cloneSource ? toFramedPoint(cloneSource, preview.source_size, framing) : null;

  useEffect(() => {
    const canvas = canvasRef.current;
    const image = canvas?.parentElement?.querySelector("img");
    if (!canvas || !image) return;
    const draw = () => {
      if (!image.naturalWidth || !image.naturalHeight) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const context = canvas.getContext("2d");
      if (!context || !showMask) return;
      const visibleStrokes = [...(strokes ?? [])];
      if (draft) visibleStrokes.push(draft);
      visibleStrokes.forEach((stroke) => paintStroke(
        context, stroke, preview.source_size, framing, opacity, maskColor,
      ));
      context.filter = "none";
      context.globalAlpha = 1;
      context.globalCompositeOperation = "source-over";
    };
    draw();
    image.addEventListener("load", draw);
    return () => image.removeEventListener("load", draw);
  }, [draft, framing, maskColor, opacity, preview.source_size, showMask, strokes]);

  const locate = (event: PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const point: SourcePoint = [
      (event.clientX - rect.left) / rect.width,
      (event.clientY - rect.top) / rect.height,
    ];
    return {
      source: toSourcePoint(point, preview.source_size, framing),
      cursor: {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top,
        size: brushDisplaySize(brush.size, preview.source_size, framing, [rect.width, rect.height]),
      },
    };
  };

  const pointerDown = (event: PointerEvent<HTMLCanvasElement>) => {
    if (!active || event.button !== 0 || !event.isPrimary) return;
    event.preventDefault();
    const { source, cursor: nextCursor } = locate(event);
    if (onPickSource && (event.altKey || !cloneSource)) {
      onPickSource(source);
      return;
    }
    const pressure = event.pointerType === "pen" && event.pressure > 0 ? event.pressure : 1;
    const stroke: BrushStroke = { ...brush, flow: Math.max(0.01, brush.flow * pressure), points: [source] };
    draftRef.current = stroke;
    setDraft(stroke);
    setCursor(nextCursor);
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const pointerMove = (event: PointerEvent<HTMLCanvasElement>) => {
    const { source, cursor: nextCursor } = locate(event);
    setCursor(nextCursor);
    const current = draftRef.current;
    if (!current) return;
    event.preventDefault();
    const points = appendStrokePoint(current.points, source);
    if (points === current.points) return;
    const next = { ...current, points };
    draftRef.current = next;
    setDraft(next);
  };

  const pointerUp = (event: PointerEvent<HTMLCanvasElement>) => {
    const draft = draftRef.current;
    if (!draft) return;
    // Pointerup may carry the final sub-threshold movement; never lose the stroke's end.
    const stroke = { ...draft, points: appendStrokePoint(draft.points, locate(event).source, true) };
    if (active) onStroke(stroke);
    draftRef.current = null;
    setDraft(null);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const cancel = () => {
    draftRef.current = null;
    setDraft(null);
    setCursor(null);
  };

  return (
    <>
      <canvas ref={canvasRef} className={`local-mask-canvas ${active ? "painting" : ""}`}
        aria-label={label} data-local-mask={active ? "active" : "inactive"}
        onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
        onPointerCancel={cancel} onLostPointerCapture={cancel}
        onPointerLeave={() => { if (!draftRef.current) setCursor(null); }} />
      {active && cursor && <div className={`brush-cursor ${brush.mode}`} aria-hidden="true" style={{
        left: cursor.x, top: cursor.y, width: cursor.size, height: cursor.size,
      }} />}
      {active && onPickSource && samplePosition && samplePosition.every((value) => value >= 0 && value <= 1) && (
        <div className="clone-sample" aria-hidden="true" style={{
          left: `${samplePosition[0] * 100}%`, top: `${samplePosition[1] * 100}%`,
        }} />
      )}
    </>
  );
}
