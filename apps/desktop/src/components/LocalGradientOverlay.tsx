import { useId, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import {
  toFramedPoint,
  toFramedPointUnclamped,
  toSourcePoint,
  toSourcePointUnclamped,
} from "../services/framing";
import { DEFAULT_LINEAR_GRADIENT, DEFAULT_RADIAL_GRADIENT } from "../services/local";
import type {
  EditPreview,
  Framing,
  LinearGradientMask,
  LocalAdjustment,
  RadialGradientMask,
  SourcePoint,
} from "../types/api";

interface LocalGradientOverlayProps {
  preview: EditPreview;
  framing: Framing;
  layer: LocalAdjustment;
  showMask: boolean;
  suspended: boolean;
  onUpdateLayer: (updated: LocalAdjustment, commit: boolean, label: string) => void;
}

type DragTarget =
  | { kind: "linear_start"; origLayer: LocalAdjustment; draft: LinearGradientMask }
  | { kind: "linear_end"; origLayer: LocalAdjustment; draft: LinearGradientMask }
  | {
      kind: "linear_move";
      origLayer: LocalAdjustment;
      startClient: [number, number];
      orig: LinearGradientMask;
      draft: LinearGradientMask;
    }
  | { kind: "radial_center"; origLayer: LocalAdjustment; draft: RadialGradientMask }
  | { kind: "radial_rx"; origLayer: LocalAdjustment; draft: RadialGradientMask }
  | { kind: "radial_ry"; origLayer: LocalAdjustment; draft: RadialGradientMask }
  | { kind: "radial_rotate"; origLayer: LocalAdjustment; draft: RadialGradientMask };

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const round4 = (v: number) => Math.round(v * 10000) / 10000;

export function LocalGradientOverlay({
  preview,
  framing,
  layer,
  showMask,
  suspended,
  onUpdateLayer,
}: LocalGradientOverlayProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const gradId = useId();
  const dragRef = useRef<DragTarget | null>(null);
  const [drag, setDrag] = useState<DragTarget | null>(null);

  const maskType = layer.mask_type ?? "brush";
  const invert = layer.invert === true;
  const activeLinear = drag && "start" in drag.draft
    ? drag.draft
    : (layer.linear_gradient ?? DEFAULT_LINEAR_GRADIENT);
  const activeRadial = drag && "center" in drag.draft
    ? drag.draft
    : (layer.radial_gradient ?? DEFAULT_RADIAL_GRADIENT);

  const linearFramed = useMemo(() => {
    const start = toFramedPoint(activeLinear.start, preview.source_size, framing);
    const end = toFramedPoint(activeLinear.end, preview.source_size, framing);
    return {
      start,
      end,
      mid: [(start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5] as SourcePoint,
    };
  }, [activeLinear, framing, preview.source_size]);

  const radialFramed = useMemo(() => {
    const cSrc = activeRadial.center;
    const angleRad = (activeRadial.angle * Math.PI) / 180;
    const rx = activeRadial.radii[0];
    const ry = activeRadial.radii[1];
    const rxSrc: SourcePoint = [cSrc[0] + Math.cos(angleRad) * rx, cSrc[1] + Math.sin(angleRad) * rx];
    const rySrc: SourcePoint = [cSrc[0] - Math.sin(angleRad) * ry, cSrc[1] + Math.cos(angleRad) * ry];
    const rotLen = Math.min(0.45, ry + 0.05);
    const rotSrc: SourcePoint = [cSrc[0] + Math.sin(angleRad) * rotLen, cSrc[1] - Math.cos(angleRad) * rotLen];
    const c = toFramedPointUnclamped(cSrc, preview.source_size, framing);
    const rxTip = toFramedPointUnclamped(rxSrc, preview.source_size, framing);
    const ryTip = toFramedPointUnclamped(rySrc, preview.source_size, framing);
    const rotTip = toFramedPointUnclamped(rotSrc, preview.source_size, framing);
    const vx: [number, number] = [rxTip[0] - c[0], rxTip[1] - c[1]];
    const vy: [number, number] = [ryTip[0] - c[0], ryTip[1] - c[1]];
    return {
      center: [clamp01(c[0]), clamp01(c[1])] as SourcePoint,
      rawCenter: c,
      vx,
      vy,
      rx,
      ry,
      angle: activeRadial.angle,
      rxPt: [clamp01(rxTip[0]), clamp01(rxTip[1])] as SourcePoint,
      ryPt: [clamp01(ryTip[0]), clamp01(ryTip[1])] as SourcePoint,
      rotPt: [clamp01(rotTip[0]), clamp01(rotTip[1])] as SourcePoint,
    };
  }, [activeRadial, framing, preview.source_size]);

  if (maskType !== "linear_gradient" && maskType !== "radial_gradient") {
    return null;
  }

  function clientToNorm(clientX: number, clientY: number): SourcePoint {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.5];
    return [
      clamp01((clientX - rect.left) / rect.width),
      clamp01((clientY - rect.top) / rect.height),
    ];
  }

  function applyLinearDraft(next: LinearGradientMask, commit: boolean) {
    onUpdateLayer(
      { ...layer, mask_type: "linear_gradient", linear_gradient: next },
      commit,
      "调整线性渐变蒙版",
    );
  }

  function applyRadialDraft(next: RadialGradientMask, commit: boolean) {
    onUpdateLayer(
      { ...layer, mask_type: "radial_gradient", radial_gradient: next },
      commit,
      "调整径向渐变蒙版",
    );
  }

  function startTargetDrag(
    target:
      | { kind: "linear_start"; draft: LinearGradientMask }
      | { kind: "linear_end"; draft: LinearGradientMask }
      | { kind: "linear_move"; startClient: [number, number]; orig: LinearGradientMask; draft: LinearGradientMask }
      | { kind: "radial_center"; draft: RadialGradientMask }
      | { kind: "radial_rx"; draft: RadialGradientMask }
      | { kind: "radial_ry"; draft: RadialGradientMask }
      | { kind: "radial_rotate"; draft: RadialGradientMask },
    event: ReactPointerEvent<HTMLElement>,
  ) {
    if (suspended || event.button !== 0 || !event.isPrimary) return;
    event.preventDefault();
    event.stopPropagation();
    const withOrig: DragTarget = { ...target, origLayer: layer };
    dragRef.current = withOrig;
    setDrag(withOrig);
    try {
      stageRef.current?.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag) return;
    const pt = clientToNorm(event.clientX, event.clientY);
    if (activeDrag.kind === "linear_start") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: src, end: activeDrag.draft.end };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "linear_end") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: activeDrag.draft.start, end: src };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "linear_move") {
      const startFramed = toFramedPoint(activeDrag.orig.start, preview.source_size, framing);
      const dx = pt[0] - activeDrag.startClient[0];
      const dy = pt[1] - activeDrag.startClient[1];
      const endFramed = toFramedPoint(activeDrag.orig.end, preview.source_size, framing);
      const nextStart: SourcePoint = [clamp01(startFramed[0] + dx), clamp01(startFramed[1] + dy)];
      const nextEnd: SourcePoint = [clamp01(endFramed[0] + dx), clamp01(endFramed[1] + dy)];
      const next: LinearGradientMask = {
        start: toSourcePoint(nextStart, preview.source_size, framing),
        end: toSourcePoint(nextEnd, preview.source_size, framing),
      };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_center") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: RadialGradientMask = { ...activeDrag.draft, center: src };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    const srcPt = toSourcePointUnclamped(pt, preview.source_size, framing);
    const cSrc = activeDrag.draft.center;
    const angleRad = (activeDrag.draft.angle * Math.PI) / 180;
    if (activeDrag.kind === "radial_rx") {
      const dist = Math.abs((srcPt[0] - cSrc[0]) * Math.cos(angleRad) + (srcPt[1] - cSrc[1]) * Math.sin(angleRad));
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        radii: [Math.max(0.03, Math.min(1.5, round4(dist))), activeDrag.draft.radii[1]],
      };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_ry") {
      const dist = Math.abs(-(srcPt[0] - cSrc[0]) * Math.sin(angleRad) + (srcPt[1] - cSrc[1]) * Math.cos(angleRad));
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        radii: [activeDrag.draft.radii[0], Math.max(0.03, Math.min(1.5, round4(dist)))],
      };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_rotate") {
      const deg = (Math.atan2(srcPt[0] - cSrc[0], -(srcPt[1] - cSrc[1])) * 180) / Math.PI;
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        angle: Math.round(Math.max(-180, Math.min(180, deg)) * 10) / 10,
      };
      const updated: DragTarget = { ...activeDrag, draft: next };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
    }
  }

  function handlePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag) return;
    dragRef.current = null;
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if ("start" in activeDrag.draft) applyLinearDraft(activeDrag.draft, true);
    else applyRadialDraft(activeDrag.draft, true);
  }

  function handleCancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag) return;
    dragRef.current = null;
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    onUpdateLayer(activeDrag.origLayer, false, "取消渐变蒙版拖拽");
  }

  const maskHotColor = "rgba(214, 184, 141, 0.36)";
  const maskCoolColor = "rgba(214, 184, 141, 0)";
  const stop0 = invert ? maskCoolColor : maskHotColor;
  const stop1 = invert ? maskHotColor : maskCoolColor;

  const hasFramingTransform =
    framing.rotation !== 0 ||
    Boolean(framing.flip_horizontal) ||
    Boolean(framing.flip_vertical) ||
    framing.aspect_ratio !== "original" ||
    Boolean(framing.crop_box) ||
    Math.abs(framing.straighten_angle ?? 0) > 0.01;
  const radialMatrixTransform = `matrix(${radialFramed.vx[0] * 100} ${radialFramed.vx[1] * 100} ${radialFramed.vy[0] * 100} ${radialFramed.vy[1] * 100} ${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100})`;
  const radialGradientTransform = hasFramingTransform
    ? radialMatrixTransform
    : `translate(${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100}) rotate(${radialFramed.angle}) scale(${radialFramed.rx * 100} ${radialFramed.ry * 100})`;

  return (
    <div
      ref={stageRef}
      className={`local-gradient-overlay ${suspended ? "is-suspended" : ""}`}
      aria-label={maskType === "linear_gradient" ? "线性渐变手柄与蒙版预览" : "径向渐变手柄与蒙版预览"}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handleCancelDrag}
      onLostPointerCapture={handleCancelDrag}
    >
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="local-gradient-svg" aria-hidden="true">
        <defs>
          {maskType === "linear_gradient" && (
            <linearGradient
              id={`lin-${gradId}`}
              gradientUnits="userSpaceOnUse"
              x1={linearFramed.start[0] * 100}
              y1={linearFramed.start[1] * 100}
              x2={linearFramed.end[0] * 100}
              y2={linearFramed.end[1] * 100}
            >
              <stop offset="0%" stopColor={stop0} />
              <stop offset="50%" stopColor="rgba(214, 184, 141, 0.16)" />
              <stop offset="100%" stopColor={stop1} />
            </linearGradient>
          )}
          {maskType === "radial_gradient" && (
            <radialGradient
              id={`rad-${gradId}`}
              gradientUnits="userSpaceOnUse"
              cx={0}
              cy={0}
              r={1}
              gradientTransform={radialGradientTransform}
            >
              <stop offset={`${Math.round((1 - activeRadial.feather) * 55)}%`} stopColor={stop0} />
              <stop offset="100%" stopColor={stop1} />
            </radialGradient>
          )}
        </defs>

        {showMask && maskType === "linear_gradient" && (
          <rect x="0" y="0" width="100" height="100" fill={`url(#lin-${gradId})`} />
        )}
        {showMask && maskType === "radial_gradient" && (
          <rect x="0" y="0" width="100" height="100" fill={`url(#rad-${gradId})`} />
        )}

        {maskType === "linear_gradient" && (
          <line
            x1={linearFramed.start[0] * 100}
            y1={linearFramed.start[1] * 100}
            x2={linearFramed.end[0] * 100}
            y2={linearFramed.end[1] * 100}
            className="gradient-axis-line"
            vectorEffect="non-scaling-stroke"
          />
        )}

        {maskType === "radial_gradient" && (
          <>
            {hasFramingTransform ? (
              <>
                <ellipse
                  cx={0}
                  cy={0}
                  rx={1}
                  ry={1}
                  transform={radialMatrixTransform}
                  className="gradient-ellipse-outer"
                  vectorEffect="non-scaling-stroke"
                />
                <ellipse
                  cx={0}
                  cy={0}
                  rx={1 - activeRadial.feather * 0.75}
                  ry={1 - activeRadial.feather * 0.75}
                  transform={radialMatrixTransform}
                  className="gradient-ellipse-inner"
                  vectorEffect="non-scaling-stroke"
                />
              </>
            ) : (
              <>
                <ellipse
                  cx={radialFramed.center[0] * 100}
                  cy={radialFramed.center[1] * 100}
                  rx={radialFramed.rx * 100}
                  ry={radialFramed.ry * 100}
                  transform={`rotate(${radialFramed.angle} ${radialFramed.center[0] * 100} ${radialFramed.center[1] * 100})`}
                  className="gradient-ellipse-outer"
                  vectorEffect="non-scaling-stroke"
                />
                <ellipse
                  cx={radialFramed.center[0] * 100}
                  cy={radialFramed.center[1] * 100}
                  rx={radialFramed.rx * (1 - activeRadial.feather * 0.75) * 100}
                  ry={radialFramed.ry * (1 - activeRadial.feather * 0.75) * 100}
                  transform={`rotate(${radialFramed.angle} ${radialFramed.center[0] * 100} ${radialFramed.center[1] * 100})`}
                  className="gradient-ellipse-inner"
                  vectorEffect="non-scaling-stroke"
                />
              </>
            )}
            <line
              x1={radialFramed.center[0] * 100}
              y1={radialFramed.center[1] * 100}
              x2={radialFramed.rotPt[0] * 100}
              y2={radialFramed.rotPt[1] * 100}
              className="gradient-axis-line"
              vectorEffect="non-scaling-stroke"
            />
          </>
        )}
      </svg>

      {/* Aspect-independent circular interactive pins */}
      {maskType === "linear_gradient" && (
        <>
          <button
            type="button"
            className="gradient-handle-pin is-center"
            style={{ left: `${linearFramed.mid[0] * 100}%`, top: `${linearFramed.mid[1] * 100}%` }}
            aria-label="整体平移线性渐变"
            onPointerDown={(event) => startTargetDrag({
              kind: "linear_move",
              startClient: clientToNorm(event.clientX, event.clientY),
              orig: activeLinear,
              draft: activeLinear,
            }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin"
            style={{ left: `${linearFramed.start[0] * 100}%`, top: `${linearFramed.start[1] * 100}%` }}
            aria-label="线性渐变起点"
            onPointerDown={(event) => startTargetDrag({ kind: "linear_start", draft: activeLinear }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin is-accent"
            style={{ left: `${linearFramed.end[0] * 100}%`, top: `${linearFramed.end[1] * 100}%` }}
            aria-label="线性渐变终点"
            onPointerDown={(event) => startTargetDrag({ kind: "linear_end", draft: activeLinear }, event)}
          />
        </>
      )}

      {maskType === "radial_gradient" && (
        <>
          <button
            type="button"
            className="gradient-handle-pin is-center"
            style={{ left: `${radialFramed.center[0] * 100}%`, top: `${radialFramed.center[1] * 100}%` }}
            aria-label="径向渐变中心点"
            onPointerDown={(event) => startTargetDrag({ kind: "radial_center", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin"
            style={{ left: `${radialFramed.rxPt[0] * 100}%`, top: `${radialFramed.rxPt[1] * 100}%` }}
            aria-label="径向渐变宽度手柄"
            onPointerDown={(event) => startTargetDrag({ kind: "radial_rx", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin"
            style={{ left: `${radialFramed.ryPt[0] * 100}%`, top: `${radialFramed.ryPt[1] * 100}%` }}
            aria-label="径向渐变高度手柄"
            onPointerDown={(event) => startTargetDrag({ kind: "radial_ry", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin is-accent"
            style={{ left: `${radialFramed.rotPt[0] * 100}%`, top: `${radialFramed.rotPt[1] * 100}%` }}
            aria-label="径向渐变旋转手柄"
            onPointerDown={(event) => startTargetDrag({ kind: "radial_rotate", draft: activeRadial }, event)}
          />
        </>
      )}
    </div>
  );
}
