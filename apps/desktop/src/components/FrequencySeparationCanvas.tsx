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
  EditPreview,
  Framing,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FreqSepSoloView,
  FreqSepToolMode,
  SourcePoint,
} from "../types/api";

export interface FrequencySeparationEditorState {
  active: boolean;
  tool: FreqSepToolMode;
  soloView: FreqSepSoloView;
  radius: number;
  feather: number;
  flow: number;
  cloneSource: SourcePoint | null;
  lowSamplePoint: SourcePoint | null;
  showOverlay: boolean;
  pressureSensitivity?: number;
}

export const DEFAULT_FREQ_SEP_STATE: FrequencySeparationEditorState = {
  active: false,
  tool: "mixer_smooth",
  soloView: "composite",
  radius: 0.042,
  feather: 0.72,
  flow: 0.48,
  cloneSource: null,
  lowSamplePoint: null,
  showOverlay: true,
  pressureSensitivity: 0.85,
};

export function isHighFreqTool(tool: FreqSepToolMode): boolean {
  return tool === "high_clone" || tool === "high_heal";
}

interface FrequencySeparationCanvasProps {
  preview: EditPreview;
  framing: Framing;
  lowStrokes: readonly FreqSepLowStroke[];
  highStrokes: readonly FreqSepHighStroke[];
  state: FrequencySeparationEditorState;
  suspended: boolean;
  onLowStroke: (stroke: FreqSepLowStroke) => void;
  onHighStroke: (stroke: FreqSepHighStroke) => void;
  onPickCloneSource: (source: SourcePoint) => void;
  onPickLowSample: (sample: SourcePoint) => void;
}

type DraftStroke =
  | { kind: "low"; stroke: FreqSepLowStroke }
  | { kind: "high"; stroke: FreqSepHighStroke };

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

function drawFreqSepStroke(
  ctx: CanvasRenderingContext2D,
  points: readonly SourcePoint[],
  radiusNorm: number,
  feather: number,
  flow: number,
  layer: "low" | "high",
  framing: Framing,
  preview: EditPreview,
  pressures?: readonly number[],
) {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const displayRadius = Math.max(
    2,
    brushDisplaySize(radiusNorm * 2, preview.source_size, framing, [width, height]) / 2,
  );
  // Warm champagne gold for Low-Frequency (color/light), cool platinum-ice for High-Frequency (texture)
  const rgb = layer === "low" ? "214, 184, 141" : "188, 214, 242";
  const baseAlpha = Math.max(0.14, Math.min(0.42, flow * 0.44));
  const hasPressure = Array.isArray(pressures) && pressures.length === points.length;
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  for (let i = 0; i < points.length; i += 1) {
    const nextIdx = Math.min(i + 1, points.length - 1);
    const a = toFramedPointUnclamped(points[i], preview.source_size, framing);
    const b = toFramedPointUnclamped(points[nextIdx], preview.source_size, framing);
    const p0 = hasPressure ? pressures[i] : 1;
    const p1 = hasPressure ? pressures[nextIdx] : 1;
    const ax = a[0] * width;
    const ay = a[1] * height;
    const bx = b[0] * width;
    const by = b[1] * height;
    const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / Math.max(2, displayRadius * 0.3)));
    for (let step = 0; step <= steps; step += 1) {
      const t = step / steps;
      const x = ax + (bx - ax) * t;
      const y = ay + (by - ay) * t;
      const p = p0 + (p1 - p0) * t;
      ctx.globalAlpha = Math.max(0.03, baseAlpha * p);
      const inner = displayRadius * Math.max(0.06, 1 - feather * 0.78);
      const grad = ctx.createRadialGradient(x, y, inner, x, y, displayRadius);
      grad.addColorStop(0, `rgba(${rgb}, 0.92)`);
      grad.addColorStop(1, `rgba(${rgb}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, displayRadius, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

const MAX_FS_BACKING_EDGE = 2048;

function capBackingSize(cssW: number, cssH: number, maxEdge: number): [number, number] {
  const w = Math.max(1, Math.round(cssW));
  const h = Math.max(1, Math.round(cssH));
  const longest = Math.max(w, h);
  if (longest <= maxEdge) return [w, h];
  const scale = maxEdge / longest;
  return [Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))];
}

export function FrequencySeparationCanvas({
  preview,
  framing,
  lowStrokes,
  highStrokes,
  state,
  suspended,
  onLowStroke,
  onHighStroke,
  onPickCloneSource,
  onPickLowSample,
}: FrequencySeparationCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const draftRef = useRef<DraftStroke | null>(null);
  const draftPressuresRef = useRef<number[]>([]);
  const activePointerIdRef = useRef<number | null>(null);
  const [draft, setDraft] = useState<DraftStroke | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [canvasSize, setCanvasSize] = useState<[number, number]>([0, 0]);

  const effectiveActive = state.active && !suspended;
  const highLayer = isHighFreqTool(state.tool);
  const atLimit = highLayer ? highStrokes.length >= 128 : lowStrokes.length >= 128;
  const sensitivity = state.pressureSensitivity ?? 0.85;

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
    const [w, h] = capBackingSize(rawW, rawH, MAX_FS_BACKING_EDGE);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (!state.showOverlay && !draft) return;

    if (state.showOverlay) {
      for (const item of lowStrokes) {
        drawFreqSepStroke(
          ctx, item.points, item.radius, item.feather, item.flow, "low", framing, preview, item.pressures,
        );
      }
      for (const item of highStrokes) {
        drawFreqSepStroke(
          ctx, item.points, item.radius, item.feather, item.flow, "high", framing, preview, item.pressures,
        );
      }
    }
    if (draft) {
      drawFreqSepStroke(
        ctx,
        draft.stroke.points,
        draft.stroke.radius,
        draft.stroke.feather,
        draft.stroke.flow,
        draft.kind,
        framing,
        preview,
        draft.stroke.pressures,
      );
    }
  }, [canvasSize, draft, framing, highStrokes, lowStrokes, preview, state.showOverlay]);

  function handlePointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!effectiveActive || event.button !== 0 || !event.isPrimary || draftRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);

    // Alt+Click picks source point for High Clone or Low Sample Paint
    if (state.tool === "high_clone" && (event.altKey || !state.cloneSource)) {
      onPickCloneSource(srcPt);
      return;
    }
    if (state.tool === "low_sample_paint" && event.altKey) {
      onPickLowSample(srcPt);
      return;
    }
    if (atLimit) return;

    const dyn = resolvePointerDynamics(event, sensitivity);
    const effFlow = Math.max(0.02, Math.min(1, state.flow));
    const pressures = [dyn.effectivePressure];
    const compactP = compactStrokePressures(pressures, 1);

    if (state.tool === "high_clone" || state.tool === "high_heal") {
      const stroke: FreqSepHighStroke = {
        mode: state.tool,
        radius: Math.min(0.25, state.radius),
        feather: state.feather,
        flow: effFlow,
        source: state.tool === "high_clone" ? state.cloneSource : null,
        points: [srcPt],
        ...(compactP ? { pressures: compactP } : {}),
      };
      const next: DraftStroke = { kind: "high", stroke };
      draftRef.current = next;
      draftPressuresRef.current = pressures;
      activePointerIdRef.current = event.pointerId;
      setDraft(next);
    } else {
      const stroke: FreqSepLowStroke = {
        mode: state.tool,
        radius: state.radius,
        feather: state.feather,
        flow: effFlow,
        sample_point: state.tool === "low_sample_paint" ? (state.lowSamplePoint ?? srcPt) : null,
        points: [srcPt],
        ...(compactP ? { pressures: compactP } : {}),
      };
      const next: DraftStroke = { kind: "low", stroke };
      draftRef.current = next;
      draftPressuresRef.current = pressures;
      activePointerIdRef.current = event.pointerId;
      setDraft(next);
    }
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
      current.stroke.points,
      draftPressuresRef.current,
      srcPt,
      dyn.effectivePressure,
      { radiusNorm: current.stroke.radius, maxPoints: 256 },
    );
    if (!appended.changed) return;
    draftPressuresRef.current = appended.pressures;
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    const next: DraftStroke =
      current.kind === "high"
        ? {
          kind: "high",
          stroke: { ...current.stroke, points: appended.points, ...(compactP ? { pressures: compactP } : {}) },
        }
        : {
          kind: "low",
          stroke: { ...current.stroke, points: appended.points, ...(compactP ? { pressures: compactP } : {}) },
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
      current.stroke.points,
      savedPressures,
      toSourcePoint(pointerToNormalized(event), preview.source_size, framing),
      dyn.effectivePressure,
      { radiusNorm: current.stroke.radius, maxPoints: 256, force: true },
    );
    if (!effectiveActive || !appended.points.length) return;
    const compactP = compactStrokePressures(appended.pressures, appended.points.length);
    if (current.kind === "high") {
      onHighStroke({
        ...current.stroke,
        points: appended.points,
        ...(compactP ? { pressures: compactP } : {}),
      });
    } else {
      onLowStroke({
        ...current.stroke,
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
    : Math.max(16, state.radius * 420);

  const cloneSourceFramed = state.tool === "high_clone" && state.cloneSource
    ? toFramedPointUnclamped(state.cloneSource, preview.source_size, framing)
    : null;
  const lowSampleFramed = state.tool === "low_sample_paint" && state.lowSamplePoint
    ? toFramedPointUnclamped(state.lowSamplePoint, preview.source_size, framing)
    : null;

  const cursorBadge = state.tool === "high_clone"
    ? "HF"
    : state.tool === "high_heal"
      ? "H"
      : state.tool === "low_sample_paint"
        ? "LP"
        : "LF";

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`freq-sep-canvas ${effectiveActive ? "active" : ""} layer-${highLayer ? "high" : "low"}`}
        aria-label={tr("frequencySeparationCanvas.frequencySeparationCanvas")}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishStroke}
        onPointerCancel={cancelStroke}
        onLostPointerCapture={cancelStroke}
        onPointerLeave={() => {
          if (!draftRef.current) setCursor(null);
        }}
      />

      {effectiveActive && cloneSourceFramed && cloneSourceFramed.every((v) => v >= 0 && v <= 1) && (
        <div
          className="freq-sep-source-reticle is-high"
          aria-label={tr("frequencySeparationCanvas.textureCloneSourceCrosshair")}
          style={{
            left: `${cloneSourceFramed[0] * 100}%`,
            top: `${cloneSourceFramed[1] * 100}%`,
          }}
        >
          <span className="reticle-h" aria-hidden="true" />
          <span className="reticle-v" aria-hidden="true" />
          <span className="reticle-tag" aria-hidden="true">{tr("frequencySeparationCanvas.source")}</span>
        </div>
      )}

      {effectiveActive && lowSampleFramed && lowSampleFramed.every((v) => v >= 0 && v <= 1) && (
        <div
          className="freq-sep-source-reticle is-low"
          aria-label={tr("frequencySeparationCanvas.lowFrequencySampleCrosshair")}
          style={{
            left: `${lowSampleFramed[0] * 100}%`,
            top: `${lowSampleFramed[1] * 100}%`,
          }}
        >
          <span className="reticle-h" aria-hidden="true" />
          <span className="reticle-v" aria-hidden="true" />
          <span className="reticle-tag" aria-hidden="true">{tr("frequencySeparationCanvas.color")}</span>
        </div>
      )}

      {effectiveActive && cursor && (
        <div
          className={`freq-sep-cursor layer-${highLayer ? "high" : "low"}`}
          aria-hidden="true"
          style={{
            left: `${cursor[0] * 100}%`,
            top: `${cursor[1] * 100}%`,
            width: `${Math.max(10, displayDiameter)}px`,
            height: `${Math.max(10, displayDiameter)}px`,
          }}
        >
          <span className="freq-sep-cursor-tag">{cursorBadge}</span>
        </div>
      )}
    </>
  );
}
