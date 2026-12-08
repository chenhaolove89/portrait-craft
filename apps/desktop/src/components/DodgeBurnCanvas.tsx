import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { brushDisplaySize, toFramedPoint, toSourcePoint } from "../services/framing";
import { appendStrokePoint } from "../services/local";
import type {
  DodgeBurnMode,
  DodgeBurnRange,
  DodgeBurnStroke,
  EditPreview,
  Framing,
  SourcePoint,
} from "../types/api";

export interface DodgeBurnEditorState {
  active: boolean;
  mode: DodgeBurnMode;
  range: DodgeBurnRange;
  radius: number;
  feather: number;
  flow: number;
  showOverlay: boolean;
}

interface DodgeBurnCanvasProps {
  preview: EditPreview;
  framing: Framing;
  strokes: readonly DodgeBurnStroke[];
  state: DodgeBurnEditorState;
  suspended: boolean;
  onStroke: (stroke: DodgeBurnStroke) => void;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function pointerToNormalized(event: ReactPointerEvent<HTMLCanvasElement>): SourcePoint {
  const rect = event.currentTarget.getBoundingClientRect();
  return [
    clamp01((event.clientX - rect.left) / Math.max(1, rect.width)),
    clamp01((event.clientY - rect.top) / Math.max(1, rect.height)),
  ];
}

function drawDodgeBurnStroke(
  ctx: CanvasRenderingContext2D,
  stroke: DodgeBurnStroke,
  framing: Framing,
  preview: EditPreview,
) {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const displayRadius = Math.max(
    2,
    brushDisplaySize(stroke.radius * 2, preview.source_size, framing, [width, height]) / 2,
  );
  const rgb = stroke.mode === "dodge" ? "248, 232, 198" : "104, 138, 214";
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = Math.max(0.14, Math.min(0.46, stroke.flow * 0.55));
  for (let i = 0; i < stroke.points.length; i += 1) {
    const a = toFramedPoint(stroke.points[i], preview.source_size, framing);
    const b = toFramedPoint(stroke.points[Math.min(i + 1, stroke.points.length - 1)], preview.source_size, framing);
    const ax = a[0] * width;
    const ay = a[1] * height;
    const bx = b[0] * width;
    const by = b[1] * height;
    const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / Math.max(2, displayRadius * 0.28)));
    for (let step = 0; step <= steps; step += 1) {
      const t = step / steps;
      const x = ax + (bx - ax) * t;
      const y = ay + (by - ay) * t;
      const inner = displayRadius * Math.max(0.05, 1 - stroke.feather * 0.78);
      const grad = ctx.createRadialGradient(x, y, inner, x, y, displayRadius);
      grad.addColorStop(0, `rgba(${rgb}, 0.95)`);
      grad.addColorStop(1, `rgba(${rgb}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, displayRadius, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export function DodgeBurnCanvas({
  preview,
  framing,
  strokes,
  state,
  suspended,
  onStroke,
}: DodgeBurnCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const draftRef = useRef<DodgeBurnStroke | null>(null);
  const [draft, setDraft] = useState<DodgeBurnStroke | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);

  const effectiveActive = state.active && !suspended;
  const atLimit = strokes.length >= 128;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width || canvas.width || 600));
    const h = Math.max(1, Math.round(rect.height || canvas.height || 600));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (!state.showOverlay && !draft) return;
    const list = state.showOverlay ? [...strokes, ...(draft ? [draft] : [])] : (draft ? [draft] : []);
    for (const item of list) {
      drawDodgeBurnStroke(ctx, item, framing, preview);
    }
  }, [draft, framing, preview, state.showOverlay, strokes]);

  function handlePointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!effectiveActive || event.button !== 0 || !event.isPrimary || atLimit) return;
    event.preventDefault();
    event.stopPropagation();
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const pressure = event.pointerType === "pen" && event.pressure > 0 ? event.pressure : 1;
    const stroke: DodgeBurnStroke = {
      mode: state.mode,
      range: state.range,
      radius: state.radius,
      feather: state.feather,
      flow: Math.max(0.02, Math.min(1, state.flow * pressure)),
      points: [srcPt],
    };
    draftRef.current = stroke;
    setDraft(stroke);
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLCanvasElement>) {
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const current = draftRef.current;
    if (!current || !effectiveActive) return;
    event.preventDefault();
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const nextPoints = appendStrokePoint(current.points, srcPt);
    if (nextPoints === current.points) return;
    const next: DodgeBurnStroke = { ...current, points: nextPoints.slice(0, 256) };
    draftRef.current = next;
    setDraft(next);
  }

  function finishStroke(event: ReactPointerEvent<HTMLCanvasElement>) {
    const current = draftRef.current;
    if (!current) return;
    draftRef.current = null;
    setDraft(null);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    const finalPoints = appendStrokePoint(
      current.points,
      toSourcePoint(pointerToNormalized(event), preview.source_size, framing),
      true,
    ).slice(0, 256);
    if (effectiveActive && finalPoints.length) {
      onStroke({ ...current, points: finalPoints });
    }
  }

  const canvasRect = canvasRef.current?.getBoundingClientRect();
  const displayDiameter = canvasRect && canvasRect.width > 0
    ? brushDisplaySize(state.radius * 2, preview.source_size, framing, [canvasRect.width, canvasRect.height])
    : Math.max(18, state.radius * 420);

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`dodge-burn-canvas ${effectiveActive ? "active" : ""} mode-${state.mode}`}
        aria-label="画布中性灰加深减淡交互层"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishStroke}
        onPointerCancel={finishStroke}
        onPointerLeave={() => {
          if (!draftRef.current) setCursor(null);
        }}
      />
      {effectiveActive && cursor && (
        <div
          className={`dodge-burn-cursor mode-${state.mode}`}
          aria-hidden="true"
          style={{
            left: `${cursor[0] * 100}%`,
            top: `${cursor[1] * 100}%`,
            width: `${Math.max(10, displayDiameter)}px`,
            height: `${Math.max(10, displayDiameter)}px`,
          }}
        >
          <span className="dodge-burn-cursor-sign">{state.mode === "dodge" ? "+" : "−"}</span>
        </div>
      )}
    </>
  );
}
