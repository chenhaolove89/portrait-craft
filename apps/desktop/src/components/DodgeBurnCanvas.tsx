import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { brushDisplaySize, toFramedPointUnclamped, toSourcePoint } from "../services/framing";
import {
  appendInterpolatedStrokePoint,
  compactStrokePressures,
  resolvePointerDynamics,
} from "../services/tabletBrush";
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
  pressureSensitivity?: number;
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
  const baseAlpha = Math.max(0.14, Math.min(0.46, stroke.flow * 0.55));
  const pressures = stroke.pressures;
  const hasPressure = Array.isArray(pressures) && pressures.length === stroke.points.length;
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  for (let i = 0; i < stroke.points.length; i += 1) {
    const nextIdx = Math.min(i + 1, stroke.points.length - 1);
    const a = toFramedPointUnclamped(stroke.points[i], preview.source_size, framing);
    const b = toFramedPointUnclamped(stroke.points[nextIdx], preview.source_size, framing);
    const p0 = hasPressure ? pressures[i] : 1;
    const p1 = hasPressure ? pressures[nextIdx] : 1;
    const ax = a[0] * width;
    const ay = a[1] * height;
    const bx = b[0] * width;
    const by = b[1] * height;
    const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / Math.max(2, displayRadius * 0.28)));
    for (let step = 0; step <= steps; step += 1) {
      const t = step / steps;
      const x = ax + (bx - ax) * t;
      const y = ay + (by - ay) * t;
      const p = p0 + (p1 - p0) * t;
      ctx.globalAlpha = Math.max(0.03, baseAlpha * p);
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

const MAX_DB_BACKING_EDGE = 2048;

function capBackingSize(cssW: number, cssH: number, maxEdge: number): [number, number] {
  const w = Math.max(1, Math.round(cssW));
  const h = Math.max(1, Math.round(cssH));
  const longest = Math.max(w, h);
  if (longest <= maxEdge) return [w, h];
  const scale = maxEdge / longest;
  return [Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))];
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
  const draftPressuresRef = useRef<number[]>([]);
  const activePointerIdRef = useRef<number | null>(null);
  const [draft, setDraft] = useState<DodgeBurnStroke | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [canvasSize, setCanvasSize] = useState<[number, number]>([0, 0]);
  const sensitivity = state.pressureSensitivity ?? 0.85;

  const effectiveActive = state.active && !suspended;
  const atLimit = strokes.length >= 128;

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
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const rawW = canvasSize[0] || rect.width || canvas.width || 600;
    const rawH = canvasSize[1] || rect.height || canvas.height || 600;
    const [w, h] = capBackingSize(rawW, rawH, MAX_DB_BACKING_EDGE);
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
  }, [canvasSize, draft, framing, preview, state.showOverlay, strokes]);

  function handlePointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!effectiveActive || event.button !== 0 || !event.isPrimary || atLimit || draftRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const dyn = resolvePointerDynamics(event, sensitivity);
    const pressures = [dyn.effectivePressure];
    const compactP = compactStrokePressures(pressures, 1);
    const stroke: DodgeBurnStroke = {
      mode: state.mode,
      range: state.range,
      radius: state.radius,
      feather: state.feather,
      flow: Math.max(0.02, Math.min(1, state.flow)),
      points: [srcPt],
      ...(compactP ? { pressures: compactP } : {}),
    };
    draftRef.current = stroke;
    draftPressuresRef.current = pressures;
    activePointerIdRef.current = event.pointerId;
    setDraft(stroke);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLCanvasElement>) {
    const current = draftRef.current;
    if (current && activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    if (!current || !effectiveActive) return;
    event.preventDefault();
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const dyn = resolvePointerDynamics(event, sensitivity, draftPressuresRef.current.at(-1));
    const appended = appendInterpolatedStrokePoint(
      current.points,
      draftPressuresRef.current,
      srcPt,
      dyn.effectivePressure,
      { radiusNorm: state.radius, maxPoints: 256 },
    );
    if (!appended.changed) return;
    draftPressuresRef.current = appended.pressures;
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    const next: DodgeBurnStroke = {
      ...current,
      points: appended.points,
      ...(compactP ? { pressures: compactP } : {}),
    };
    draftRef.current = next;
    setDraft(next);
  }

  function finishStroke(event: ReactPointerEvent<HTMLCanvasElement>) {
    const current = draftRef.current;
    if (!current) return;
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
    const dyn = resolvePointerDynamics(event, sensitivity, savedPressures.at(-1));
    const appended = appendInterpolatedStrokePoint(
      current.points,
      savedPressures,
      toSourcePoint(pointerToNormalized(event), preview.source_size, framing),
      dyn.effectivePressure,
      { radiusNorm: state.radius, maxPoints: 256, force: true },
    );
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    if (effectiveActive && appended.points.length) {
      onStroke({
        ...current,
        points: appended.points,
        ...(compactP ? { pressures: compactP } : {}),
      });
    }
  }

  useEffect(() => {
    const onWindowBlur = () => {
      if (!draftRef.current && activePointerIdRef.current === null) return;
      draftRef.current = null;
      draftPressuresRef.current = [];
      activePointerIdRef.current = null;
      setDraft(null);
    };
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      draftRef.current = null;
      draftPressuresRef.current = [];
      activePointerIdRef.current = null;
    };
  }, []);

  function cancelStroke(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!draftRef.current) return;
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    draftRef.current = null;
    draftPressuresRef.current = [];
    activePointerIdRef.current = null;
    setDraft(null);
  }

  const displayDiameter = canvasSize[0] > 0 && canvasSize[1] > 0
    ? brushDisplaySize(state.radius * 2, preview.source_size, framing, canvasSize)
    : Math.max(18, state.radius * 420);

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`dodge-burn-canvas ${effectiveActive ? "active" : ""} mode-${state.mode}`}
        aria-label={tr("dodgeBurnCanvas.dodgeAndBurnCanvas")}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishStroke}
        onPointerCancel={cancelStroke}
        onLostPointerCapture={cancelStroke}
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
