import { tr } from "../i18n";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import {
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
  | { kind: "linear_start"; pointerId: number; origLayer: LocalAdjustment; draft: LinearGradientMask; moved: boolean }
  | { kind: "linear_end"; pointerId: number; origLayer: LocalAdjustment; draft: LinearGradientMask; moved: boolean }
  | {
      kind: "linear_move";
      pointerId: number;
      origLayer: LocalAdjustment;
      startClient: [number, number];
      orig: LinearGradientMask;
      draft: LinearGradientMask;
      moved: boolean;
    }
  | { kind: "radial_center"; pointerId: number; origLayer: LocalAdjustment; draft: RadialGradientMask; moved: boolean }
  | { kind: "radial_rx"; pointerId: number; origLayer: LocalAdjustment; draft: RadialGradientMask; moved: boolean }
  | { kind: "radial_ry"; pointerId: number; origLayer: LocalAdjustment; draft: RadialGradientMask; moved: boolean }
  | { kind: "radial_rotate"; pointerId: number; origLayer: LocalAdjustment; draft: RadialGradientMask; moved: boolean };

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
    const rawStart = toFramedPointUnclamped(activeLinear.start, preview.source_size, framing);
    const rawEnd = toFramedPointUnclamped(activeLinear.end, preview.source_size, framing);
    const rawMid: SourcePoint = [(rawStart[0] + rawEnd[0]) * 0.5, (rawStart[1] + rawEnd[1]) * 0.5];
    const w1 = Math.max(1, preview.source_size[0] - 1);
    const h1 = Math.max(1, preview.source_size[1] - 1);
    const vxPx = (activeLinear.end[0] - activeLinear.start[0]) * w1;
    const vyPx = (activeLinear.end[1] - activeLinear.start[1]) * h1;
    let linearGradientTransform: string | null = null;
    if (Math.hypot(vxPx, vyPx) > 1e-3) {
      const perpSrc: SourcePoint = [
        activeLinear.start[0] - vyPx / w1,
        activeLinear.start[1] + vxPx / h1,
      ];
      const rawPerp = toFramedPointUnclamped(perpSrc, preview.source_size, framing);
      const ax = (rawEnd[0] - rawStart[0]) * 100;
      const ay = (rawEnd[1] - rawStart[1]) * 100;
      const ix = (rawPerp[0] - rawStart[0]) * 100;
      const iy = (rawPerp[1] - rawStart[1]) * 100;
      if (Math.abs(ax * iy - ay * ix) > 1e-4) {
        linearGradientTransform = `matrix(${ax} ${ay} ${ix} ${iy} ${rawStart[0] * 100} ${rawStart[1] * 100})`;
      }
    }
    return {
      rawStart,
      rawEnd,
      start: [clamp01(rawStart[0]), clamp01(rawStart[1])] as SourcePoint,
      end: [clamp01(rawEnd[0]), clamp01(rawEnd[1])] as SourcePoint,
      mid: [clamp01(rawMid[0]), clamp01(rawMid[1])] as SourcePoint,
      linearGradientTransform,
    };
  }, [activeLinear, framing, preview.source_size]);

  const radialFramed = useMemo(() => {
    const cSrc = activeRadial.center;
    const angleRad = (activeRadial.angle * Math.PI) / 180;
    const rx = activeRadial.radii[0];
    const ry = activeRadial.radii[1];
    const w1 = Math.max(1, preview.source_size[0] - 1);
    const h1 = Math.max(1, preview.source_size[1] - 1);
    const rxSrc: SourcePoint = [
      cSrc[0] + Math.cos(angleRad) * rx,
      cSrc[1] + (Math.sin(angleRad) * rx * w1) / h1,
    ];
    const rySrc: SourcePoint = [
      cSrc[0] - (Math.sin(angleRad) * ry * h1) / w1,
      cSrc[1] + Math.cos(angleRad) * ry,
    ];
    const rotLen = Math.min(0.45, ry + 0.05);
    const rotSrc: SourcePoint = [
      cSrc[0] + (Math.sin(angleRad) * rotLen * h1) / w1,
      cSrc[1] - Math.cos(angleRad) * rotLen,
    ];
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
      rawRotPt: rotTip,
    };
  }, [activeRadial, framing, preview.source_size]);

  const onUpdateLayerRef = useRef(onUpdateLayer);
  onUpdateLayerRef.current = onUpdateLayer;

  useEffect(() => {
    const onWindowBlur = () => {
      const activeDrag = dragRef.current;
      if (!activeDrag) return;
      dragRef.current = null;
      setDrag(null);
      try {
        if (stageRef.current?.hasPointerCapture?.(activeDrag.pointerId)) {
          stageRef.current.releasePointerCapture(activeDrag.pointerId);
        }
      } catch {
        // Ignore already-released capture.
      }
      if (activeDrag.moved) {
        onUpdateLayerRef.current(
          activeDrag.origLayer,
          false,
          "start" in activeDrag.draft ? tr("localGradientOverlay.editLinearMask") : tr("localGradientOverlay.editRadialMask"),
        );
      }
    };
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      dragRef.current = null;
    };
  }, []);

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
      tr("localGradientOverlay.editLinearMask"),
    );
  }

  function applyRadialDraft(next: RadialGradientMask, commit: boolean) {
    onUpdateLayer(
      { ...layer, mask_type: "radial_gradient", radial_gradient: next },
      commit,
      tr("localGradientOverlay.editRadialMask"),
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
    if (suspended || event.button !== 0 || !event.isPrimary || dragRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    const withOrig: DragTarget = { ...target, pointerId: event.pointerId, origLayer: layer, moved: false };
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
    if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
    const pt = clientToNorm(event.clientX, event.clientY);
    if (activeDrag.kind === "linear_start") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: src, end: activeDrag.draft.end };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "linear_end") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: activeDrag.draft.start, end: src };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "linear_move") {
      const startFramed = toFramedPointUnclamped(activeDrag.orig.start, preview.source_size, framing);
      const dx = pt[0] - activeDrag.startClient[0];
      const dy = pt[1] - activeDrag.startClient[1];
      const endFramed = toFramedPointUnclamped(activeDrag.orig.end, preview.source_size, framing);
      const nextStart: SourcePoint = [startFramed[0] + dx, startFramed[1] + dy];
      const nextEnd: SourcePoint = [endFramed[0] + dx, endFramed[1] + dy];
      const next: LinearGradientMask = {
        start: toSourcePoint(nextStart, preview.source_size, framing),
        end: toSourcePoint(nextEnd, preview.source_size, framing),
      };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyLinearDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_center") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: RadialGradientMask = { ...activeDrag.draft, center: src };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    const srcPt = toSourcePointUnclamped(pt, preview.source_size, framing);
    const cSrc = activeDrag.draft.center;
    const angleRad = (activeDrag.draft.angle * Math.PI) / 180;
    const w1 = Math.max(1, preview.source_size[0] - 1);
    const h1 = Math.max(1, preview.source_size[1] - 1);
    const dxPx = (srcPt[0] - cSrc[0]) * w1;
    const dyPx = (srcPt[1] - cSrc[1]) * h1;
    if (activeDrag.kind === "radial_rx") {
      const dist = Math.abs(dxPx * Math.cos(angleRad) + dyPx * Math.sin(angleRad)) / w1;
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        radii: [Math.max(0.03, Math.min(1.5, round4(dist))), activeDrag.draft.radii[1]],
      };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_ry") {
      const dist = Math.abs(-dxPx * Math.sin(angleRad) + dyPx * Math.cos(angleRad)) / h1;
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        radii: [activeDrag.draft.radii[0], Math.max(0.03, Math.min(1.5, round4(dist)))],
      };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
      return;
    }
    if (activeDrag.kind === "radial_rotate") {
      const deg = (Math.atan2(dxPx, -dyPx) * 180) / Math.PI;
      const next: RadialGradientMask = {
        ...activeDrag.draft,
        angle: Math.round(Math.max(-180, Math.min(180, deg)) * 10) / 10,
      };
      const updated: DragTarget = { ...activeDrag, draft: next, moved: true };
      dragRef.current = updated;
      setDrag(updated);
      applyRadialDraft(next, false);
    }
  }

  function handlePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
    dragRef.current = null;
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if (!activeDrag.moved) return;
    if ("start" in activeDrag.draft) applyLinearDraft(activeDrag.draft, false);
    else applyRadialDraft(activeDrag.draft, false);
  }

  function handleCancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
    dragRef.current = null;
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if (activeDrag.moved) {
      onUpdateLayer(
        activeDrag.origLayer,
        false,
        "start" in activeDrag.draft ? tr("localGradientOverlay.editLinearMask") : tr("localGradientOverlay.editRadialMask"),
      );
    }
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
    Math.abs(framing.straighten_angle ?? 0) > 0.01 ||
    Math.abs(framing.perspective_horizontal ?? 0) > 0.01 ||
    Math.abs(framing.perspective_vertical ?? 0) > 0.01 ||
    Math.abs(framing.lens_distortion ?? 0) > 0.01 ||
    (Math.abs(radialFramed.angle) > 0.01 && preview.source_size[0] !== preview.source_size[1]);
  const radialMatrixTransform = `matrix(${radialFramed.vx[0] * 100} ${radialFramed.vx[1] * 100} ${radialFramed.vy[0] * 100} ${radialFramed.vy[1] * 100} ${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100})`;
  const radialGradientTransform = hasFramingTransform
    ? radialMatrixTransform
    : `translate(${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100}) rotate(${radialFramed.angle}) scale(${radialFramed.rx * 100} ${radialFramed.ry * 100})`;

  return (
    <div
      ref={stageRef}
      className={`local-gradient-overlay ${suspended ? "is-suspended" : ""}`}
      aria-label={maskType === "linear_gradient" ? tr("localGradientOverlay.linearControlsAndPreview") : tr("localGradientOverlay.radialControlsAndPreview")}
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
              x1={linearFramed.linearGradientTransform ? 0 : linearFramed.rawStart[0] * 100}
              y1={linearFramed.linearGradientTransform ? 0 : linearFramed.rawStart[1] * 100}
              x2={linearFramed.linearGradientTransform ? 1 : linearFramed.rawEnd[0] * 100}
              y2={linearFramed.linearGradientTransform ? 0 : linearFramed.rawEnd[1] * 100}
              gradientTransform={linearFramed.linearGradientTransform ?? undefined}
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
            x1={linearFramed.rawStart[0] * 100}
            y1={linearFramed.rawStart[1] * 100}
            x2={linearFramed.rawEnd[0] * 100}
            y2={linearFramed.rawEnd[1] * 100}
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
                  cx={radialFramed.rawCenter[0] * 100}
                  cy={radialFramed.rawCenter[1] * 100}
                  rx={radialFramed.rx * 100}
                  ry={radialFramed.ry * 100}
                  transform={`rotate(${radialFramed.angle} ${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100})`}
                  className="gradient-ellipse-outer"
                  vectorEffect="non-scaling-stroke"
                />
                <ellipse
                  cx={radialFramed.rawCenter[0] * 100}
                  cy={radialFramed.rawCenter[1] * 100}
                  rx={radialFramed.rx * (1 - activeRadial.feather * 0.75) * 100}
                  ry={radialFramed.ry * (1 - activeRadial.feather * 0.75) * 100}
                  transform={`rotate(${radialFramed.angle} ${radialFramed.rawCenter[0] * 100} ${radialFramed.rawCenter[1] * 100})`}
                  className="gradient-ellipse-inner"
                  vectorEffect="non-scaling-stroke"
                />
              </>
            )}
            <line
              x1={radialFramed.rawCenter[0] * 100}
              y1={radialFramed.rawCenter[1] * 100}
              x2={radialFramed.rawRotPt[0] * 100}
              y2={radialFramed.rawRotPt[1] * 100}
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
            aria-label={tr("localGradientOverlay.moveLinearGradient")}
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
            aria-label={tr("localGradientOverlay.linearStart")}
            onPointerDown={(event) => startTargetDrag({ kind: "linear_start", draft: activeLinear }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin is-accent"
            style={{ left: `${linearFramed.end[0] * 100}%`, top: `${linearFramed.end[1] * 100}%` }}
            aria-label={tr("localGradientOverlay.linearEnd")}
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
            aria-label={tr("localGradientOverlay.radialCenter")}
            onPointerDown={(event) => startTargetDrag({ kind: "radial_center", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin"
            style={{ left: `${radialFramed.rxPt[0] * 100}%`, top: `${radialFramed.rxPt[1] * 100}%` }}
            aria-label={tr("localGradientOverlay.radialWidthHandle")}
            onPointerDown={(event) => startTargetDrag({ kind: "radial_rx", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin"
            style={{ left: `${radialFramed.ryPt[0] * 100}%`, top: `${radialFramed.ryPt[1] * 100}%` }}
            aria-label={tr("localGradientOverlay.radialHeightHandle")}
            onPointerDown={(event) => startTargetDrag({ kind: "radial_ry", draft: activeRadial }, event)}
          />
          <button
            type="button"
            className="gradient-handle-pin is-accent"
            style={{ left: `${radialFramed.rotPt[0] * 100}%`, top: `${radialFramed.rotPt[1] * 100}%` }}
            aria-label={tr("localGradientOverlay.radialRotationHandle")}
            onPointerDown={(event) => startTargetDrag({ kind: "radial_rotate", draft: activeRadial }, event)}
          />
        </>
      )}
    </div>
  );
}
