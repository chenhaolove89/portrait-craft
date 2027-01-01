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
    const a = toFramedPointUnclamped(stroke.points[i], preview.source_size, framing);
    const b = toFramedPointUnclamped(stroke.points[Math.min(i + 1, stroke.points.length - 1)], preview.source_size, framing);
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

const MAX_LIQUIFY_BACKING_EDGE = 1600;

function capBackingDimensions(cssW: number, cssH: number, maxEdge: number): [number, number] {
  const w = Math.max(1, Math.round(cssW));
  const h = Math.max(1, Math.round(cssH));
  const longest = Math.max(w, h);
  if (longest <= maxEdge) return [w, h];
  const scale = maxEdge / longest;
  return [Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))];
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
  const activePointerIdRef = useRef<number | null>(null);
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

  const hasUncommittedWarpRef = useRef(false);
  const liveFreezeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const prevLiquifyLenRef = useRef(liquifyStrokes.length);

  // Keep canvas resolution capped for safe memory footprint while aligned with container aspect.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const rawW = canvasSize[0] || rect.width || canvas.width || 600;
    const rawH = canvasSize[1] || rect.height || canvas.height || 600;
    const [w, h] = capBackingDimensions(rawW, rawH, MAX_LIQUIFY_BACKING_EDGE);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    hasUncommittedWarpRef.current = false;
    baseBufferRef.current = null;
    workBufferRef.current = null;
    ctx.clearRect(0, 0, w, h);
    if (freezeOverlayRef.current) {
      ctx.drawImage(freezeOverlayRef.current, 0, 0, w, h);
    }

    if (!preview.after) {
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onerror = () => {
      if (cancelled) return;
      baseBufferRef.current = null;
      workBufferRef.current = null;
    };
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
  }, [canvasSize, framing, preview]);

  // Rebuild freeze mask overlay independently without wiping live in-flight warp pixels.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const w = canvas.width || 1;
    const h = canvas.height || 1;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!freezeStrokes.length) {
      freezeAlphaRef.current = null;
      freezeOverlayRef.current = null;
    } else {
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
      } else {
        const off = document.createElement("canvas");
        off.width = w;
        off.height = h;
        const octx = off.getContext("2d");
        if (octx) {
          for (const stroke of freezeStrokes) {
            drawFreezeStroke(octx, stroke, framing, preview, false);
          }
          freezeOverlayRef.current = off;
        } else {
          freezeOverlayRef.current = null;
        }
      }
    }

    ctx.clearRect(0, 0, w, h);
    if (hasUncommittedWarpRef.current && workBufferRef.current) {
      ctx.putImageData(workBufferRef.current, 0, 0);
    }
    if (freezeOverlayRef.current) {
      ctx.drawImage(freezeOverlayRef.current, 0, 0);
    }
  }, [canvasSize, framing, freezeStrokes, preview, state.showFreezeMask]);

  // Clear live warp overlay immediately on Undo/Clear (when stroke count decreases), while preserving it across new strokes.
  useEffect(() => {
    const prevLen = prevLiquifyLenRef.current;
    prevLiquifyLenRef.current = liquifyStrokes.length;
    if (liquifyStrokes.length >= prevLen) return;
    hasUncommittedWarpRef.current = false;
    const canvas = canvasRef.current;
    const base = baseBufferRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (base) {
      workBufferRef.current = new ImageData(new Uint8ClampedArray(base.data), base.width, base.height);
    }
    if (freezeOverlayRef.current) {
      ctx.drawImage(freezeOverlayRef.current, 0, 0);
    }
  }, [liquifyStrokes.length]);

  const applyIncrementalWarpSegment = (
    p0Norm: SourcePoint,
    p1Norm: SourcePoint,
    radiusPx: number,
  ) => {
    const canvas = canvasRef.current;
    const work = workBufferRef.current;
    if (!canvas || !work || work.width !== canvas.width || work.height !== canvas.height) return;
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
      hasUncommittedWarpRef.current = true;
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
    const padX = Math.ceil(Math.abs(dx) * scale) + 2;
    const padY = Math.ceil(Math.abs(dy) * scale) + 2;
    const tileX0 = Math.max(0, minX - padX);
    const tileY0 = Math.max(0, minY - padY);
    const tileX1 = Math.min(w - 1, maxX + padX);
    const tileY1 = Math.min(h - 1, maxY + padY);
    const tileW = tileX1 - tileX0 + 1;
    const tileH = tileY1 - tileY0 + 1;
    const tile = new Uint8ClampedArray(tileW * tileH * 4);
    for (let ty = 0; ty < tileH; ty += 1) {
      const srcRowStart = ((tileY0 + ty) * w + tileX0) * 4;
      tile.set(work.data.subarray(srcRowStart, srcRowStart + tileW * 4), ty * tileW * 4);
    }
    for (let py = minY; py <= maxY; py += 1) {
      for (let px = minX; px <= maxX; px += 1) {
        const dist2 = (px - x1) * (px - x1) + (py - y1) * (py - y1);
        if (dist2 >= r2) continue;
        const allow = freezeAlpha ? Math.max(0, 1 - freezeAlpha[py * w + px]) : 1;
        if (allow <= 0.01) continue;
        const k = 1 - dist2 / r2;
        const wgt = k * k * scale * allow;
        const sx = Math.max(tileX0, Math.min(tileX1, px - dx * wgt));
        const sy = Math.max(tileY0, Math.min(tileY1, py - dy * wgt));
        const ix0 = Math.floor(sx) - tileX0;
        const iy0 = Math.floor(sy) - tileY0;
        const ix1 = Math.min(tileW - 1, ix0 + 1);
        const iy1 = Math.min(tileH - 1, iy0 + 1);
        const fx = sx - (tileX0 + ix0);
        const fy = sy - (tileY0 + iy0);
        const idx00 = (iy0 * tileW + ix0) * 4;
        const idx10 = (iy0 * tileW + ix1) * 4;
        const idx01 = (iy1 * tileW + ix0) * 4;
        const idx11 = (iy1 * tileW + ix1) * 4;
        const dst = (py * w + px) * 4;
        for (let c = 0; c < 3; c += 1) {
          const top = tile[idx00 + c] * (1 - fx) + tile[idx10 + c] * fx;
          const bot = tile[idx01 + c] * (1 - fx) + tile[idx11 + c] * fx;
          work.data[dst + c] = Math.round(top * (1 - fy) + bot * fy);
        }
        work.data[dst + 3] = 255;
      }
    }
    redrawOverlay();
  };

  function handlePointerDown(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!effectiveActive || event.button !== 0 || !event.isPrimary || isDisabled || activePointsRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
    const srcPt = toSourcePoint(normPt, preview.source_size, framing);
    const dyn = resolvePointerDynamics(event, 0.85);
    activePointsRef.current = [srcPt];
    activePressuresRef.current = [dyn.effectivePressure];
    activePointerIdRef.current = event.pointerId;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }

    const paintLiveFreeze = (canvas: HTMLCanvasElement, pts: SourcePoint[], flow: number) => {
      if (!state.showFreezeMask) return;
      const live = document.createElement("canvas");
      live.width = canvas.width;
      live.height = canvas.height;
      const lctx = live.getContext("2d");
      if (lctx) {
        if (freezeOverlayRef.current) {
          lctx.drawImage(freezeOverlayRef.current, 0, 0, live.width, live.height);
        }
        drawFreezeStroke(
          lctx,
          {
            mode: state.mode === "freeze_erase" ? "erase" : "paint",
            size: state.radius,
            feather: 0.4,
            flow,
            points: pts,
          },
          framing,
          preview,
        );
      }
      liveFreezeCanvasRef.current = live;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (hasUncommittedWarpRef.current && workBufferRef.current) {
          ctx.putImageData(workBufferRef.current, 0, 0);
        }
        ctx.drawImage(live, 0, 0);
      }
    };

    if (isFreezeTool) {
      paintLiveFreeze(event.currentTarget, [srcPt], Math.max(0.05, 0.85 * dyn.effectivePressure));
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLCanvasElement>) {
    const points = activePointsRef.current;
    if (points && activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const normPt = pointerToNormalized(event);
    setCursor(normPt);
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
      if (!state.showFreezeMask) return;
      const canvas = event.currentTarget;
      let live = liveFreezeCanvasRef.current;
      if (!live || live.width !== canvas.width || live.height !== canvas.height) {
        live = document.createElement("canvas");
        live.width = canvas.width;
        live.height = canvas.height;
        const initCtx = live.getContext("2d");
        if (initCtx && freezeOverlayRef.current) {
          initCtx.drawImage(freezeOverlayRef.current, 0, 0, live.width, live.height);
        }
        liveFreezeCanvasRef.current = live;
      }
      const lctx = live.getContext("2d");
      if (lctx) {
        drawFreezeStroke(
          lctx,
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
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (hasUncommittedWarpRef.current && workBufferRef.current) {
          ctx.putImageData(workBufferRef.current, 0, 0);
        }
        ctx.drawImage(live, 0, 0);
      }
    } else {
      const prevNorm = toFramedPointUnclamped(prevSrc, preview.source_size, framing);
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
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const savedPressures = activePressuresRef.current;
    activePointsRef.current = null;
    activePressuresRef.current = [];
    activePointerIdRef.current = null;
    liveFreezeCanvasRef.current = null;
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if (!effectiveActive) {
      hasUncommittedWarpRef.current = false;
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
      return;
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

  const resetActiveStroke = () => {
    if (!activePointsRef.current) return;
    activePointsRef.current = null;
    activePressuresRef.current = [];
    activePointerIdRef.current = null;
    liveFreezeCanvasRef.current = null;
    hasUncommittedWarpRef.current = false;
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
  };

  const resetActiveStrokeRef = useRef(resetActiveStroke);
  resetActiveStrokeRef.current = resetActiveStroke;

  useEffect(() => {
    const onWindowBlur = () => {
      resetActiveStrokeRef.current();
    };
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      activePointsRef.current = null;
      activePressuresRef.current = [];
      activePointerIdRef.current = null;
      liveFreezeCanvasRef.current = null;
      hasUncommittedWarpRef.current = false;
    };
  }, []);

  function cancelStroke(event: ReactPointerEvent<HTMLCanvasElement>) {
    if (!activePointsRef.current) return;
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    resetActiveStroke();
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
        aria-label={tr("liquifyCanvas.liquifyCanvas")}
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
