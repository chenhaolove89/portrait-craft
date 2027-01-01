import { tr } from "../i18n";
import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, PointerEvent as ReactPointerEvent } from "react";
import {
  Check,
  FlipHorizontal2,
  FlipVertical2,
  RotateCcw,
  RotateCw,
  X,
} from "lucide-react";
import { aspectRatioValue, frameTransform, normalizeFraming, resolveNormalizedCropBox } from "../services/framing";
import type { AspectRatio, Framing } from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export interface CropStraightenOverlayProps {
  sourceSize: [number, number];
  draftFraming: Framing;
  suspended?: boolean;
  onDraftChange: (framing: Framing) => void;
}

export interface CropFloatingBarProps {
  sourceSize: [number, number];
  draftFraming: Framing;
  onDraftChange: (framing: Framing) => void;
  onConfirm: () => void;
  onCancel: () => void;
  onReset: () => void;
}

type HandleKind =
  | "move"
  | "nw" | "n" | "ne"
  | "e" | "se" | "s" | "sw" | "w";

const ASPECT_OPTIONS: Array<{ value: AspectRatio; label: string }> = [
  { value: "free", get label() { return tr("cropStraightenOverlay.free"); } },
  { value: "original", get label() { return tr("cropStraightenOverlay.originalRatio"); } },
  { value: "1:1", label: "1:1" },
  { value: "4:5", label: "4:5" },
  { value: "3:4", label: "3:4" },
  { value: "2:3", label: "2:3" },
  { value: "3:2", label: "3:2" },
  { value: "4:3", label: "4:3" },
  { value: "16:9", label: "16:9" },
];

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const MIN_SIZE = 0.04;

export function CropStraightenOverlay({
  sourceSize,
  draftFraming,
  suspended = false,
  onDraftChange,
}: CropStraightenOverlayProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const normalized = useMemo(() => normalizeFraming(draftFraming), [draftFraming]);
  const [draggingHandle, setDraggingHandle] = useState<HandleKind | null>(null);

  const untrimmedSafeSize = useMemo<[number, number]>(() => {
    const t = frameTransform(sourceSize, { ...normalized, aspect_ratio: "free", crop_box: null });
    return [t.cropWidth, t.cropHeight];
  }, [normalized, sourceSize]);

  const cropBox = useMemo<[number, number, number, number]>(
    () => resolveNormalizedCropBox(sourceSize, normalized),
    [normalized, sourceSize],
  );

  const safeNormAspect = useMemo(() => {
    const pxRatio = aspectRatioValue(
      normalized.aspect_ratio,
      untrimmedSafeSize[0],
      untrimmedSafeSize[1],
    );
    if (pxRatio === null) return null;
    const safeRatio = untrimmedSafeSize[0] / Math.max(1, untrimmedSafeSize[1]);
    return pxRatio / safeRatio;
  }, [normalized.aspect_ratio, untrimmedSafeSize]);

  const dragStateRef = useRef<{
    kind: HandleKind;
    pointerId: number;
    startClientX: number;
    startClientY: number;
    origBox: [number, number, number, number];
  } | null>(null);

  useEffect(() => {
    const cancelDrag = () => {
      if (!dragStateRef.current) return;
      dragStateRef.current = null;
      setDraggingHandle(null);
    };
    window.addEventListener("blur", cancelDrag);
    return () => {
      window.removeEventListener("blur", cancelDrag);
      dragStateRef.current = null;
    };
  }, []);

  function startDrag(kind: HandleKind, event: ReactPointerEvent<HTMLElement>) {
    if (suspended || event.button !== 0 || !event.isPrimary || dragStateRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    dragStateRef.current = {
      kind,
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      origBox: [...cropBox] as [number, number, number, number],
    };
    setDraggingHandle(kind);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic events in tests may not support pointer capture.
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLElement>) {
    const drag = dragStateRef.current;
    const rect = containerRef.current?.getBoundingClientRect();
    if (!drag || event.pointerId !== drag.pointerId || !rect || rect.width <= 0 || rect.height <= 0) return;
    event.stopPropagation();

    const dx = (event.clientX - drag.startClientX) / rect.width;
    const dy = (event.clientY - drag.startClientY) / rect.height;
    let [x1, y1, x2, y2] = drag.origBox;

    if (drag.kind === "move") {
      const w = x2 - x1;
      const h = y2 - y1;
      const nx1 = Math.max(0, Math.min(1 - w, x1 + dx));
      const ny1 = Math.max(0, Math.min(1 - h, y1 + dy));
      onDraftChange({ ...normalized, crop_box: [nx1, ny1, nx1 + w, ny1 + h] });
      return;
    }

    if (drag.kind.includes("w")) x1 = Math.min(x2 - MIN_SIZE, clamp01(x1 + dx));
    if (drag.kind.includes("e")) x2 = Math.max(x1 + MIN_SIZE, clamp01(x2 + dx));
    if (drag.kind.includes("n")) y1 = Math.min(y2 - MIN_SIZE, clamp01(y1 + dy));
    if (drag.kind.includes("s")) y2 = Math.max(y1 + MIN_SIZE, clamp01(y2 + dy));

    if (safeNormAspect !== null) {
      const anchorLeft = drag.kind.includes("w");
      const anchorTop = drag.kind.includes("n");
      const driveByWidth =
        drag.kind === "w" ||
        drag.kind === "e" ||
        ((drag.kind.length === 2) && Math.abs(dx) >= Math.abs(dy));

      let w = x2 - x1;
      let h = y2 - y1;
      if (driveByWidth) {
        h = w / safeNormAspect;
        const maxH = anchorTop ? y2 : 1 - y1;
        if (h > maxH) {
          h = maxH;
          w = h * safeNormAspect;
        }
        if (anchorTop) y1 = y2 - h;
        else y2 = y1 + h;
        if (anchorLeft) x1 = x2 - w;
        else x2 = x1 + w;
      } else {
        w = h * safeNormAspect;
        const maxW = anchorLeft ? x2 : 1 - x1;
        if (w > maxW) {
          w = maxW;
          h = w / safeNormAspect;
        }
        if (anchorLeft) x1 = x2 - w;
        else x2 = x1 + w;
        if (anchorTop) y1 = y2 - h;
        else y2 = y1 + h;
      }
      if (x2 - x1 < MIN_SIZE || y2 - y1 < MIN_SIZE) return;
    }

    const round4 = (n: number) => Math.round(n * 10000) / 10000;
    onDraftChange({
      ...normalized,
      crop_box: [round4(x1), round4(y1), round4(x2), round4(y2)],
    });
  }

  function endDrag(event: ReactPointerEvent<HTMLElement>) {
    const drag = dragStateRef.current;
    if (!drag || event.pointerId !== drag.pointerId) return;
    event.stopPropagation();
    dragStateRef.current = null;
    setDraggingHandle(null);
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
  }

  const boxStyle: CSSProperties = {
    left: `${cropBox[0] * 100}%`,
    top: `${cropBox[1] * 100}%`,
    width: `${(cropBox[2] - cropBox[0]) * 100}%`,
    height: `${(cropBox[3] - cropBox[1]) * 100}%`,
  };

  return (
    <div
      ref={containerRef}
      className={`crop-overlay-stage ${draggingHandle ? "is-dragging" : ""} ${suspended ? "is-suspended" : ""}`}
      style={suspended ? { pointerEvents: "none" } : undefined}
      aria-label={tr("cropStraightenOverlay.ruleOfThirdsCrop")}
    >
      <div
        className="crop-frame-box"
        style={boxStyle}
        onPointerDown={(event) => startDrag("move", event)}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onLostPointerCapture={endDrag}
      >
        <div className="crop-thirds-grid" aria-hidden="true">
          <span className="crop-grid-v crop-grid-v1" />
          <span className="crop-grid-v crop-grid-v2" />
          <span className="crop-grid-h crop-grid-h1" />
          <span className="crop-grid-h crop-grid-h2" />
        </div>
        {(["nw", "n", "ne", "e", "se", "s", "sw", "w"] as const).map((handle) => (
          <button
            key={handle}
            type="button"
            className={`crop-handle crop-handle-${handle}`}
            aria-label={tr("cropStraightenOverlay.dragHandleToCrop", { handle })}
            onPointerDown={(event) => startDrag(handle, event)}
            onPointerMove={handlePointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onLostPointerCapture={endDrag}
          />
        ))}
      </div>
    </div>
  );
}

export function CropFloatingBar({
  sourceSize,
  draftFraming,
  onDraftChange,
  onConfirm,
  onCancel,
  onReset,
}: CropFloatingBarProps) {
  const normalized = useMemo(() => normalizeFraming(draftFraming), [draftFraming]);
  const [rulerDragging, setRulerDragging] = useState(false);

  const rulerDragRef = useRef<{
    pointerId: number;
    startClientX: number;
    startAngle: number;
  } | null>(null);

  useEffect(() => {
    const cancelRulerDrag = () => {
      if (!rulerDragRef.current) return;
      rulerDragRef.current = null;
      setRulerDragging(false);
    };
    window.addEventListener("blur", cancelRulerDrag);
    return () => {
      window.removeEventListener("blur", cancelRulerDrag);
      rulerDragRef.current = null;
    };
  }, []);

  const cropBox = useMemo<[number, number, number, number]>(
    () => resolveNormalizedCropBox(sourceSize, normalized),
    [normalized, sourceSize],
  );

  function applyAspectChange(nextRatio: AspectRatio) {
    if (nextRatio === "free") {
      onDraftChange({ ...normalized, aspect_ratio: "free", crop_box: cropBox });
      return;
    }
    const base = { ...normalized, aspect_ratio: nextRatio, crop_box: null as [number, number, number, number] | null };
    const newBox = resolveNormalizedCropBox(sourceSize, base);
    onDraftChange({ ...base, crop_box: newBox });
  }

  function applyQuarterRotation(deltaDeg: 90 | 270) {
    const nextRotation = ((normalized.rotation + deltaDeg) % 360) as Framing["rotation"];
    if (normalized.aspect_ratio === "free") {
      onDraftChange({ ...normalized, rotation: nextRotation });
      return;
    }
    const base: Framing = { ...normalized, rotation: nextRotation, crop_box: null };
    const newBox = resolveNormalizedCropBox(sourceSize, base);
    onDraftChange({ ...base, crop_box: newBox });
  }

  function handleRulerPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !event.isPrimary || rulerDragRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    rulerDragRef.current = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startAngle: normalized.straighten_angle ?? 0,
    };
    setRulerDragging(true);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic events in tests may not support pointer capture.
    }
  }

  function handleRulerPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const drag = rulerDragRef.current;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const deltaDeg = -(event.clientX - drag.startClientX) * 0.16;
    const nextAngle = Math.round(Math.max(-45, Math.min(45, drag.startAngle + deltaDeg)) * 10) / 10;
    onDraftChange({ ...normalized, straighten_angle: nextAngle });
  }

  function handleRulerPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const drag = rulerDragRef.current;
    if (!drag || event.pointerId !== drag.pointerId) return;
    rulerDragRef.current = null;
    setRulerDragging(false);
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
  }

  const straighten = normalized.straighten_angle ?? 0;

  return (
    <div
      className="crop-floating-bar pc-glass-l2"
      role="region"
      aria-label={tr("cropStraightenOverlay.cropAndPerspectiveTools")}
      onPointerDown={(event) => event.stopPropagation()}
    >
      <div className="crop-ruler-row">
        <div
          className={`crop-angle-ruler ${rulerDragging ? "is-dragging" : ""}`}
          role="slider"
          tabIndex={0}
          aria-label={tr("cropStraightenOverlay.straighten")}
          aria-valuemin={-45}
          aria-valuemax={45}
          aria-valuenow={straighten}
          title={tr("cropStraightenOverlay.dragTheRulerToStraightenDouble")}
          onPointerDown={handleRulerPointerDown}
          onPointerMove={handleRulerPointerMove}
          onPointerUp={handleRulerPointerUp}
          onPointerCancel={handleRulerPointerUp}
          onLostPointerCapture={handleRulerPointerUp}
          onDoubleClick={() => onDraftChange({ ...normalized, straighten_angle: 0 })}
          onKeyDown={(event) => {
            if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
              event.preventDefault();
              event.stopPropagation();
              const step = event.shiftKey ? 1 : 0.2;
              const next = Math.max(-45, Math.min(45, straighten + (event.key === "ArrowRight" ? step : -step)));
              onDraftChange({ ...normalized, straighten_angle: Math.round(next * 10) / 10 });
            }
          }}
        >
          <div
            className="crop-ruler-ticks"
            style={{ transform: `translateX(${-straighten * 3}px)` }}
            aria-hidden="true"
          >
            {Array.from({ length: 37 }, (_, i) => {
              const deg = (i - 18) * 2.5;
              const major = i % 2 === 0;
              return (
                <span key={deg} className={`crop-tick ${major ? "major" : ""} ${deg === 0 ? "zero" : ""}`} />
              );
            })}
          </div>
          <span className="crop-ruler-needle" aria-hidden="true" />
        </div>
        <span className="crop-angle-readout tnum">{straighten.toFixed(1)}°</span>
      </div>

      <div className="crop-controls-row">
        <select
          aria-label={tr("cropStraightenOverlay.aspectRatio")}
          className="crop-ratio-select"
          value={normalized.aspect_ratio}
          onChange={(event) => applyAspectChange(event.target.value as AspectRatio)}
        >
          {ASPECT_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>

        <div className="crop-transform-btns">
          <button
            type="button"
            className="pill-btn pill-icon-btn"
            title={tr("cropStraightenOverlay.rotateLeft90")}
            aria-label={tr("cropStraightenOverlay.rotate90DegreesLeft")}
            onClick={() => applyQuarterRotation(270)}
          >
            <RotateCcw size={13} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="pill-btn pill-icon-btn"
            title={tr("cropStraightenOverlay.rotateRight90")}
            aria-label={tr("cropStraightenOverlay.rotate90DegreesRight")}
            onClick={() => applyQuarterRotation(90)}
          >
            <RotateCw size={13} aria-hidden="true" />
          </button>
          <button
            type="button"
            className={`pill-btn pill-icon-btn ${normalized.flip_horizontal ? "active" : ""}`}
            aria-pressed={normalized.flip_horizontal}
            title={tr("cropStraightenOverlay.flipHorizontally")}
            aria-label={tr("cropStraightenOverlay.flipHorizontally")}
            onClick={() => onDraftChange({ ...normalized, flip_horizontal: !normalized.flip_horizontal })}
          >
            <FlipHorizontal2 size={13} aria-hidden="true" />
          </button>
          <button
            type="button"
            className={`pill-btn pill-icon-btn ${normalized.flip_vertical ? "active" : ""}`}
            aria-pressed={normalized.flip_vertical}
            title={tr("cropStraightenOverlay.flipVertically")}
            aria-label={tr("cropStraightenOverlay.flipVertically")}
            onClick={() => onDraftChange({ ...normalized, flip_vertical: !normalized.flip_vertical })}
          >
            <FlipVertical2 size={13} aria-hidden="true" />
          </button>
        </div>

        <div className="crop-persp-mini">
          <OpticalSlider
            label={tr("cropStraightenOverlay.horizontalPerspective")}
            min={-100}
            max={100}
            step={1}
            scale={1}
            defaultValue={0}
            value={normalized.perspective_horizontal ?? 0}
            onChange={(val) => onDraftChange({ ...normalized, perspective_horizontal: Math.round(val) })}
          />
          <OpticalSlider
            label={tr("cropStraightenOverlay.verticalPerspective")}
            min={-100}
            max={100}
            step={1}
            scale={1}
            defaultValue={0}
            value={normalized.perspective_vertical ?? 0}
            onChange={(val) => onDraftChange({ ...normalized, perspective_vertical: Math.round(val) })}
          />
        </div>

        <div className="crop-action-btns">
          <button type="button" className="btn btn-glass btn-xs" onClick={onReset}>{tr("cropStraightenOverlay.reset")}</button>
          <button type="button" className="btn btn-glass btn-xs" aria-label={tr("cropStraightenOverlay.cancelCrop")} onClick={onCancel}>
            <X size={13} aria-hidden="true" />
          </button>
          <button type="button" className="btn btn-accent btn-xs" aria-label={tr("cropStraightenOverlay.applyCrop")} onClick={onConfirm}>
            <Check size={13} aria-hidden="true" /> {tr("cropStraightenOverlay.confirm")}
          </button>
        </div>
      </div>
    </div>
  );
}
