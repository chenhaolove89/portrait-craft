import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { brushDisplaySize, toFramedPoint, toSourcePoint } from "../services/framing";
import {
  appendInterpolatedStrokePoint,
  compactStrokePressures,
  resolvePointerDynamics,
} from "../services/tabletBrush";
import type {
  BrushStroke,
  EditPreview,
  Framing,
  ManualLiquifyStroke,
  SourcePoint,
} from "../types/api";

export type LiquifyToolMode = "push" | "reconstruct" | "freeze_paint" | "freeze_erase";

export interface LiquifyEditorState {
  active: boolean;
  mode: LiquifyToolMode;
  radius: number;
  strength: number;
  showFreezeMask: boolean;
}

interface LiquifyCanvasProps {
  preview: EditPreview;
  framing: Framing;
  liquifyStrokes: ManualLiquifyStroke[];
  freezeStrokes: BrushStroke[];
  state: LiquifyEditorState;
  suspended: boolean;
  onLiquifyStroke: (stroke: ManualLiquifyStroke) => void;
  onFreezeStroke: (stroke: BrushStroke) => void;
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

function drawFreezeStroke(
  ctx: CanvasRenderingContext2D,
  stroke: BrushStroke,
  framing: Framing,
  preview: EditPreview,
  forAlpha = false,
) {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const displayRadius = Math.max(2, brushDisplaySize(stroke.size, preview.source_size, framing, [width, height]) / 2);
  ctx.save();
  ctx.globalCompositeOperation = stroke.mode === "erase" ? "destination-out" : "source-over";
  ctx.globalAlpha = forAlpha
    ? Math.max(0.05, Math.min(1, stroke.flow))
    : Math.max(0.18, Math.min(0.6, stroke.flow * 0.55));
  for (let i = 0; i < stroke.points.length; i += 1) {
    const a = toFramedPoint(stroke.points[i], preview.source_size, framing);
    const b = toFramedPoint(stroke.points[Math.min(i + 1, stroke.points.length - 1)], preview.source_size, framing);
    const ax = a[0] * width;
    const ay = a[1] * height;
    const bx = b[0] * width;
    const by = b[1] * height;
    const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / Math.max(2, displayRadius * 0.3)));
    for (let step = 0; step <= steps; step += 1) {
      const t = step / steps;
      const x = ax + (bx - ax) * t;
      const y = ay + (by - ay) * t;
      const inner = displayRadius * Math.max(0.05, 1 - stroke.feather * 0.72);
      const grad = ctx.createRadialGradient(x, y, inner, x, y, displayRadius);
      const fill = stroke.mode === "erase"
        ? "rgba(0,0,0,1)"
        : (forAlpha ? "rgba(255,255,255,1)" : "rgba(214, 112, 116, 1)");
      grad.addColorStop(0, fill);
      grad.addColorStop(
        1,
        stroke.mode === "erase"
          ? "rgba(0,0,0,0)"
          : (forAlpha ? "rgba(255,255,255,0)" : "rgba(214, 112, 116, 0)"),
      );
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, displayRadius, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export function LiquifyCanvas({
  preview,
  framing,
  liquifyStrokes,
  freezeStrokes,
  state,
  suspended,
  onLiquifyStroke,
  onFreezeStroke,
}: LiquifyCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const baseBufferRef = useRef<ImageData | null>(null);
  const workBufferRef = useRef<ImageData | null>(null);
  const freezeAlphaRef = useRef<Float32Array | null>(null);
  const freezeOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const activePointsRef = useRef<SourcePoint[] | null>(null);
  const activePressuresRef = useRef<number[]>([]);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [canvasSize, setCanvasSize] = useState<[number, number]>([0, 0]);

  const effectiveActive = state.active && !suspended;
  const isFreezeTool = state.mode === "freeze_paint" || state.mode === "freeze_erase";
  const isDisabled = isFreezeTool ? freezeStrokes.length >= 64 : liquifyStrokes.length >= 128;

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

  // Keep canvas resolution aligned with container and snapshot after-preview pixels for live warp feedback.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(canvasSize[0] || rect.width || canvas.width || 600));
    const h = Math.max(1, Math.round(canvasSize[1] || rect.height || canvas.height || 600));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rebuildFreezeMask = () => {
      if (!freezeStrokes.length) {
        freezeAlphaRef.current = null;
        freezeOverlayRef.current = null;
        return;
      }
      const alphaCanvas = document.createElement("canvas");
      alphaCanvas.width = w;
      alphaCanvas.height = h;
      const actx = alphaCanvas.getContext("2d");
      if (actx) {
        for (const stroke of freezeStrokes) {
          drawFreezeStroke(actx, stroke, framing, preview, true);
        }
        try {
          const alphaData = actx.getImageData(0, 0, w, h).data;
          const field = new Float32Array(w * h);
          for (let i = 0; i < field.length; i += 1) {
            field[i] = alphaData[i * 4 + 3] / 255;
          }
          freezeAlphaRef.current = field;
        } catch {
          freezeAlphaRef.current = null;
        }
      } else {
        freezeAlphaRef.current = null;
      }

      if (!state.showFreezeMask) {
        freezeOverlayRef.current = null;
        return;
      }
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const octx = off.getContext("2d");
      if (!octx) {
        freezeOverlayRef.current = null;
        return;
      }
      for (const stroke of freezeStrokes) {
        drawFreezeStroke(octx, stroke, framing, preview, false);
      }
      freezeOverlayRef.current = off;
      ctx.drawImage(off, 0, 0);
    };

    ctx.clearRect(0, 0, w, h);
    rebuildFreezeMask();

    if (!preview.after) {
      baseBufferRef.current = null;
      workBufferRef.current = null;
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !canvasRef.current) return;
      try {
        const snap = document.createElement("canvas");
        snap.width = w;
        snap.height = h;
        const sctx = snap.getContext("2d");
        if (!sctx) return;
        sctx.drawImage(img, 0, 0, w, h);
        const data = sctx.getImageData(0, 0, w, h);
        baseBufferRef.current = data;
        workBufferRef.current = new ImageData(new Uint8ClampedArray(data.data), w, h);
      } catch {
        baseBufferRef.current = null;
        workBufferRef.current = null;
      }
    };
    img.src = preview.after;
    return () => {
      cancelled = true;
    };
  }, [canvasSize, framing, freezeStrokes, liquifyStrokes, preview, state.showFreezeMask]);

  const applyIncrementalWarpSegment = (
    p0Norm: SourcePoint,
    p1Norm: SourcePoint,
    radiusPx: number,
  ) => {
    const canvas = canvasRef.current;
    const work = workBufferRef.current;
    if (!canvas || !work) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = work.width;
    const h = work.height;
    const x0 = p0Norm[0] * w;
    const y0 = p0Norm[1] * h;
    const x1 = p1Norm[0] * w;
    const y1 = p1Norm[1] * h;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const stepLen = Math.hypot(dx, dy);
    if (stepLen < 0.2) return;

    const r = Math.max(6, radiusPx);
    const r2 = r * r;
    const scale = state.mode === "push" ? Math.min(0.85, state.strength * 0.9) : 0;
    const freezeAlpha = freezeAlphaRef.current && freezeAlphaRef.current.length === w * h
      ? freezeAlphaRef.current
      : null;

    const redrawOverlay = () => {
      ctx.putImageData(work, 0, 0);
      if (state.showFreezeMask && freezeOverlayRef.current) {
        ctx.drawImage(freezeOverlayRef.current, 0, 0);
      }
    };

    if (state.mode === "reconstruct") {
      // Blend work buffer back toward base buffer locally along segment.
      const base = baseBufferRef.current;
      if (!base) return;
      const minX = Math.max(0, Math.floor(Math.min(x0, x1) - r));
      const maxX = Math.min(w - 1, Math.ceil(Math.max(x0, x1) + r));
      const minY = Math.max(0, Math.floor(Math.min(y0, y1) - r));
      const maxY = Math.min(h - 1, Math.ceil(Math.max(y0, y1) + r));
      const alphaMax = Math.min(0.55, state.strength * 0.35);
      for (let py = minY; py <= maxY; py += 1) {
        for (let px = minX; px <= maxX; px += 1) {
          const dist2 = (px - x1) * (px - x1) + (py - y1) * (py - y1);
          if (dist2 >= r2) continue;
          const allow = freezeAlpha ? Math.max(0, 1 - freezeAlpha[py * w + px]) : 1;
          if (allow <= 0.01) continue;
          const k = 1 - dist2 / r2;
          const falloff = k * k * alphaMax * allow;
          const idx = (py * w + px) * 4;
          for (let c = 0; c < 3; c += 1) {
            work.data[idx + c] = Math.round(work.data[idx + c] * (1 - falloff) + base.data[idx + c] * falloff);
          }
          work.data[idx + 3] = 255;
        }
      }
      redrawOverlay();
      return;
    }

    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - r - 2));
    const maxX = Math.min(w - 1, Math.ceil(Math.max(x0, x1) + r + 2));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - r - 2));
    const maxY = Math.min(h - 1, Math.ceil(Math.max(y0, y1) + r + 2));
    const snapshot = new Uint8ClampedArray(work.data);
    for (let py = minY; py <= maxY; py += 1) {
      for (let px = minX; px <= maxX; px += 1) {
        const dist2 = (px - x1) * (px - x1) + (py - y1) * (py - y1);
        if (dist2 >= r2) continue;
        const allow = freezeAlpha ? Math.max(0, 1 - freezeAlpha[py * w + px]) : 1;
        if (allow <= 0.01) continue;
        const k = 1 - dist2 / r2;
        const wgt = k * k * scale * allow;
        const sx = Math.max(0, Math.min(w - 1, px - dx * wgt));
        const sy = Math.max(0, Math.min(h - 1, py - dy * wgt));
        const ix0 = Math.floor(sx);
        const iy0 = Math.floor(sy);
        const ix1 = Math.min(w - 1, ix0 + 1);
        const iy1 = Math.min(h - 1, iy0 + 1);
        const fx = sx - ix0;
        const fy = sy - iy0;
        const idx00 = (iy0 * w + ix0) * 4;
        const idx10 = (iy0 * w + ix1) * 4;
        const idx01 = (iy1 * w + ix0) * 4;
        const idx11 = (iy1 * w + ix1) * 4;
        const dst = (py * w + px) * 4;
        for (let c = 0; c < 3; c += 1) {
          const top = snapshot[idx00 + c] * (1 - fx) + snapshot[idx10 + c] * fx;
          const bot = snapshot[idx01 + c] * (1 - fx) + snapshot[idx11 + c] * fx;
          work.data[dst + c] = Math.round(top * (1 - fy) + bot * fy);
        }
        work.data[dst + 3] = 255;
      }
    }
    redrawOverlay();
  };

  function handlePointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!effectiveActive || event.button !== 0 || !event.isPrimary || isDisabled) return;
    event.preventDefault();
    event.stopPropagation();
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const dyn = resolvePointerDynamics(event, 0.85);
    activePointsRef.current = [srcPt];
    activePressuresRef.current = [dyn.effectivePressure];
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }

    if (isFreezeTool) {
      const ctx = event.currentTarget.getContext("2d");
      if (ctx) {
        drawFreezeStroke(
          ctx,
          {
            mode: state.mode === "freeze_erase" ? "erase" : "paint",
            size: state.radius,
            feather: 0.4,
            flow: Math.max(0.05, 0.85 * dyn.effectivePressure),
            points: [srcPt],
          },
          framing,
          preview,
        );
      }
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLCanvasElement>) {
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const points = activePointsRef.current;
    if (!points || !effectiveActive) return;

    const prevSrc = points[points.length - 1];
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const dyn = resolvePointerDynamics(event, 0.85, activePressuresRef.current.at(-1));
    const appended = appendInterpolatedStrokePoint(
      points,
      activePressuresRef.current,
      srcPt,
      dyn.effectivePressure,
      { radiusNorm: state.radius, maxPoints: isFreezeTool ? 1024 : 256 },
    );
    if (!appended.changed) return;
    activePointsRef.current = appended.points;
    activePressuresRef.current = appended.pressures;

    if (isFreezeTool) {
      const ctx = event.currentTarget.getContext("2d");
      if (ctx) {
        drawFreezeStroke(
          ctx,
          {
            mode: state.mode === "freeze_erase" ? "erase" : "paint",
            size: state.radius,
            feather: 0.4,
            flow: Math.max(0.05, 0.85 * dyn.effectivePressure),
            points: [prevSrc, srcPt],
          },
          framing,
          preview,
        );
      }
    } else {
      const prevNorm = toFramedPoint(prevSrc, preview.source_size, framing);
      const canvas = event.currentTarget;
      const radiusPx = Math.max(
        6,
        brushDisplaySize(state.radius, preview.source_size, framing, [canvas.width, canvas.height]),
      );
      applyIncrementalWarpSegment(prevNorm, normPt, radiusPx);
    }
  }

  function finishStroke(event: ReactPointerEvent<HTMLCanvasElement>) {
    const points = activePointsRef.current;
    if (!points) return;
    const savedPressures = activePressuresRef.current;
    activePointsRef.current = null;
    activePressuresRef.current = [];
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    const dyn = resolvePointerDynamics(event, 0.85, savedPressures.at(-1));
    const appended = appendInterpolatedStrokePoint(
      points,
      savedPressures,
      toSourcePoint(pointerToNormalized(event), preview.source_size, framing),
      dyn.effectivePressure,
      { radiusNorm: state.radius, maxPoints: isFreezeTool ? 1024 : 256, force: true },
    );
    if (!appended.points.length) return;

    if (isFreezeTool) {
      const compactP = compactStrokePressures(appended.pressures, appended.points.length);
      onFreezeStroke({
        mode: state.mode === "freeze_erase" ? "erase" : "paint",
        size: state.radius,
        feather: 0.4,
        flow: 0.85,
        points: appended.points,
        ...(compactP ? { pressures: compactP } : {}),
      });
    } else {
      onLiquifyStroke({
        mode: state.mode === "reconstruct" ? "reconstruct" : "push",
        radius: state.radius,
        strength: state.strength,
        points: appended.points,
      });
    }
  }

  function cancelStroke() {
    if (!activePointsRef.current) return;
    activePointsRef.current = null;
    activePressuresRef.current = [];
    const canvas = canvasRef.current;
    const base = baseBufferRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (base) {
          workBufferRef.current = new ImageData(new Uint8ClampedArray(base.data), base.width, base.height);
        }
        if (state.showFreezeMask && freezeOverlayRef.current) {
          ctx.drawImage(freezeOverlayRef.current, 0, 0);
        }
      }
    }
  }

  const displayDiameter = canvasSize[0] > 0 && canvasSize[1] > 0
    ? brushDisplaySize(
        state.radius * (isFreezeTool ? 1 : 2),
        preview.source_size,
        framing,
        canvasSize,
      )
    : Math.max(20, state.radius * 420);

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`liquify-canvas ${effectiveActive ? "active" : ""} ${state.mode}`}
        aria-label="画布手工液化交互层"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishStroke}
        onPointerCancel={cancelStroke}
        onLostPointerCapture={cancelStroke}
        onPointerLeave={() => {
          if (!activePointsRef.current) setCursor(null);
        }}
      />
      {effectiveActive && cursor && (
        <div
          className={`liquify-brush-cursor mode-${state.mode}`}
          aria-hidden="true"
          style={{
            left: `${cursor[0] * 100}%`,
            top: `${cursor[1] * 100}%`,
            width: `${Math.max(10, displayDiameter)}px`,
            height: `${Math.max(10, displayDiameter)}px`,
          }}
        >
          <span className="liquify-cursor-core" />
        </div>
      )}
    </>
  );
}
