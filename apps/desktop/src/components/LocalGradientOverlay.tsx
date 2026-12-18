import { useId, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { toFramedPoint, toSourcePoint } from "../services/framing";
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
  | { kind: "linear_start"; draft: LinearGradientMask }
  | { kind: "linear_end"; draft: LinearGradientMask }
  | {
      kind: "linear_move";
      startClient: [number, number];
      orig: LinearGradientMask;
      draft: LinearGradientMask;
    }
  | { kind: "radial_center"; draft: RadialGradientMask }
  | { kind: "radial_rx"; draft: RadialGradientMask }
  | { kind: "radial_ry"; draft: RadialGradientMask }
  | { kind: "radial_rotate"; draft: RadialGradientMask };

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
    const c = toFramedPoint(activeRadial.center, preview.source_size, framing);
    const angleRad = (activeRadial.angle * Math.PI) / 180;
    const rx = activeRadial.radii[0];
    const ry = activeRadial.radii[1];
    const rxPt: SourcePoint = [clamp01(c[0] + Math.cos(angleRad) * rx), clamp01(c[1] + Math.sin(angleRad) * rx)];
    const ryPt: SourcePoint = [clamp01(c[0] - Math.sin(angleRad) * ry), clamp01(c[1] + Math.cos(angleRad) * ry)];
    const rotPt: SourcePoint = [
      clamp01(c[0] + Math.sin(angleRad) * Math.min(0.45, ry + 0.05)),
      clamp01(c[1] - Math.cos(angleRad) * Math.min(0.45, ry + 0.05)),
    ];
    return { center: c, rx, ry, angle: activeRadial.angle, rxPt, ryPt, rotPt };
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

  function startTargetDrag(target: DragTarget, event: ReactPointerEvent<HTMLElement>) {
    if (suspended || event.button !== 0 || !event.isPrimary) return;
    event.preventDefault();
    event.stopPropagation();
    try {
      stageRef.current?.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
    setDrag(target);
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!drag) return;
    const pt = clientToNorm(event.clientX, event.clientY);
    if (drag.kind === "linear_start") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: src, end: drag.draft.end };
      setDrag({ ...drag, draft: next });
      applyLinearDraft(next, false);
      return;
    }
    if (drag.kind === "linear_end") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: LinearGradientMask = { start: drag.draft.start, end: src };
      setDrag({ ...drag, draft: next });
      applyLinearDraft(next, false);
      return;
    }
    if (drag.kind === "linear_move") {
      const startFramed = toFramedPoint(drag.orig.start, preview.source_size, framing);
      const dx = pt[0] - drag.startClient[0];
      const dy = pt[1] - drag.startClient[1];
      const endFramed = toFramedPoint(drag.orig.end, preview.source_size, framing);
      const nextStart: SourcePoint = [clamp01(startFramed[0] + dx), clamp01(startFramed[1] + dy)];
      const nextEnd: SourcePoint = [clamp01(endFramed[0] + dx), clamp01(endFramed[1] + dy)];
      const next: LinearGradientMask = {
        start: toSourcePoint(nextStart, preview.source_size, framing),
        end: toSourcePoint(nextEnd, preview.source_size, framing),
      };
      setDrag({ ...drag, draft: next });
      applyLinearDraft(next, false);
      return;
    }
    if (drag.kind === "radial_center") {
      const src = toSourcePoint(pt, preview.source_size, framing);
      const next: RadialGradientMask = { ...drag.draft, center: src };
      setDrag({ ...drag, draft: next });
      applyRadialDraft(next, false);
      return;
    }
    const c = toFramedPoint(drag.draft.center, preview.source_size, framing);
    const angleRad = (drag.draft.angle * Math.PI) / 180;
    if (drag.kind === "radial_rx") {
      const dist = Math.abs((pt[0] - c[0]) * Math.cos(angleRad) + (pt[1] - c[1]) * Math.sin(angleRad));
      const next: RadialGradientMask = {
        ...drag.draft,
        radii: [Math.max(0.03, Math.min(1.5, round4(dist))), drag.draft.radii[1]],
      };
      setDrag({ ...drag, draft: next });
      applyRadialDraft(next, false);
      return;
    }
    if (drag.kind === "radial_ry") {
      const dist = Math.abs(-(pt[0] - c[0]) * Math.sin(angleRad) + (pt[1] - c[1]) * Math.cos(angleRad));
      const next: RadialGradientMask = {
        ...drag.draft,
        radii: [drag.draft.radii[0], Math.max(0.03, Math.min(1.5, round4(dist)))],
      };
      setDrag({ ...drag, draft: next });
      applyRadialDraft(next, false);
      return;
    }
    if (drag.kind === "radial_rotate") {
      const deg = (Math.atan2(pt[0] - c[0], -(pt[1] - c[1])) * 180) / Math.PI;
      const next: RadialGradientMask = {
        ...drag.draft,
        angle: Math.round(Math.max(-180, Math.min(180, deg)) * 10) / 10,
      };
      setDrag({ ...drag, draft: next });
      applyRadialDraft(next, false);
    }
  }

  function handlePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    if (!drag) return;
    if ("start" in drag.draft) applyLinearDraft(drag.draft, true);
    else applyRadialDraft(drag.draft, true);
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
  }

  const maskHotColor = "rgba(214, 184, 141, 0.36)";
  const maskCoolColor = "rgba(214, 184, 141, 0)";
  const stop0 = invert ? maskCoolColor : maskHotColor;
  const stop1 = invert ? maskHotColor : maskCoolColor;

  return (
    <div
      ref={stageRef}
      className={`local-gradient-overlay ${suspended ? "is-suspended" : ""}`}
      aria-label={maskType === "linear_gradient" ? "线性渐变手柄与蒙版预览" : "径向渐变手柄与蒙版预览"}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onLostPointerCapture={handlePointerUp}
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
              gradientTransform={`translate(${radialFramed.center[0] * 100} ${radialFramed.center[1] * 100}) rotate(${radialFramed.angle}) scale(${Math.max(0.5, radialFramed.rx * 100)} ${Math.max(0.5, radialFramed.ry * 100)})`}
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
