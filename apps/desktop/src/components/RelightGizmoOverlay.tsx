import { tr } from "../i18n";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { presetVirtualLights } from "../services/parameterRegistry";
import { toFramedPointUnclamped, toSourcePointUnclamped } from "../services/framing";
import type {
  EditPreview,
  Framing,
  RelightSettings,
  VirtualLightSource,
} from "../types/api";

export interface RelightGizmoOverlayProps {
  preview: EditPreview;
  framing: Framing;
  relight: RelightSettings;
  suspended: boolean;
  onUpdateRelight: (next: RelightSettings, commit: boolean, label: string) => void;
}

type LightSlot = "key" | "rim";

interface DragState {
  slot: LightSlot;
  pointerId: number;
  origSettings: RelightSettings;
  draft: RelightSettings;
}

const clamp = (v: number, min: number, max: number) => Math.max(min, Math.min(max, v));
const round3 = (v: number) => Math.round(v * 1000) / 1000;

function lightTintColor(light: VirtualLightSource, slot: LightSlot): string {
  if (light.color_hex && /^#[0-9A-Fa-f]{6}$/.test(light.color_hex)) {
    return light.color_hex;
  }
  if (light.warmth >= 18) return "#ffb36b";
  if (light.warmth <= -18) return "#79c2ff";
  return slot === "key" ? "#f5c478" : "#74c8f2";
}

function buildConePolygon(
  originPct: [number, number],
  targetPct: [number, number],
  coneAngleDeg: number,
  falloff: number,
): string {
  const dx = targetPct[0] - originPct[0];
  const dy = targetPct[1] - originPct[1];
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return "";
  const baseAngle = Math.atan2(dy, dx);
  const halfRad = (clamp(coneAngleDeg, 15, 120) * 0.5 * Math.PI) / 180;
  const reachScale = 1.18 - clamp(falloff, 0, 100) / 220;
  const length = Math.max(16, Math.min(82, dist * reachScale));
  const x1 = originPct[0] + Math.cos(baseAngle - halfRad) * length;
  const y1 = originPct[1] + Math.sin(baseAngle - halfRad) * length;
  const x2 = originPct[0] + Math.cos(baseAngle + halfRad) * length;
  const y2 = originPct[1] + Math.sin(baseAngle + halfRad) * length;
  return `${originPct[0].toFixed(2)},${originPct[1].toFixed(2)} ${x1.toFixed(2)},${y1.toFixed(2)} ${x2.toFixed(2)},${y2.toFixed(2)}`;
}

export function RelightGizmoOverlay({
  preview,
  framing,
  relight,
  suspended,
  onUpdateRelight,
}: RelightGizmoOverlayProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const uid = useId();
  const dragRef = useRef<DragState | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [selectedSlot, setSelectedSlot] = useState<LightSlot>("key");

  const activeSettings = drag ? drag.draft : relight;
  const presetLights = useMemo(() => presetVirtualLights(activeSettings.preset), [activeSettings.preset]);
  const keyLight: VirtualLightSource = activeSettings.key_light ?? presetLights.key;
  const rimLight: VirtualLightSource = activeSettings.rim_light ?? presetLights.rim;

  const targetFramed: [number, number] = useMemo(() => {
    const face = preview.face_regions[0];
    if (face) {
      return [
        clamp(face.x + face.width * 0.5, 0.1, 0.9),
        clamp(face.y + face.height * 0.45, 0.1, 0.9),
      ];
    }
    return [0.5, 0.45];
  }, [preview.face_regions]);

  const mapLightToFramed = (light: VirtualLightSource): [number, number] => {
    const mapped = toFramedPointUnclamped([light.x, light.y], preview.source_size, framing);
    return [clamp(mapped[0], 0.02, 0.98), clamp(mapped[1], 0.02, 0.98)];
  };

  const keyFramed = mapLightToFramed(keyLight);
  const rimFramed = mapLightToFramed(rimLight);
  const targetPct: [number, number] = [targetFramed[0] * 100, targetFramed[1] * 100];
  const keyPct: [number, number] = [keyFramed[0] * 100, keyFramed[1] * 100];
  const rimPct: [number, number] = [rimFramed[0] * 100, rimFramed[1] * 100];

  function buildUpdatedSettings(
    base: RelightSettings,
    slot: LightSlot,
    patch: Partial<VirtualLightSource>,
  ): RelightSettings {
    const defaults = presetVirtualLights(base.preset);
    const curKey = base.key_light ?? defaults.key;
    const curRim = base.rim_light ?? defaults.rim;
    const nextKey = slot === "key" ? { ...curKey, ...patch } : { ...curKey };
    const nextRim = slot === "rim" ? { ...curRim, ...patch } : { ...curRim };
    return {
      ...base,
      preset: "custom",
      strength: base.strength > 0 ? base.strength : 85,
      key_light: nextKey,
      rim_light: nextRim,
    };
  }

  function clientToSourceCoords(clientX: number, clientY: number): [number, number] {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.35];
    const rawX = clamp((clientX - rect.left) / rect.width, -0.22, 1.22);
    const rawY = clamp((clientY - rect.top) / rect.height, -0.22, 1.22);
    const src = toSourcePointUnclamped([rawX, rawY], preview.source_size, framing);
    return [round3(clamp(src[0], -0.22, 1.22)), round3(clamp(src[1], -0.22, 1.22))];
  }

  const slotDragLabel = (slot: LightSlot) =>
    slot === "key" ? tr("relightGizmoOverlay.move3dKeyLight") : tr("relightGizmoOverlay.move3dRimFillLight");

  function handleHandlePointerDown(slot: LightSlot, event: ReactPointerEvent<HTMLButtonElement>) {
    if (suspended || event.button !== 0 || !event.isPrimary || dragRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    setSelectedSlot(slot);
    const [sx, sy] = clientToSourceCoords(event.clientX, event.clientY);
    const next = buildUpdatedSettings(relight, slot, { x: sx, y: sy, enabled: true });
    const nextDrag: DragState = { slot, pointerId: event.pointerId, origSettings: relight, draft: next };
    dragRef.current = nextDrag;
    setDrag(nextDrag);
    try {
      stageRef.current?.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
    onUpdateRelight(next, false, slotDragLabel(slot));
  }

  function handleStagePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
    event.preventDefault();
    const [sx, sy] = clientToSourceCoords(event.clientX, event.clientY);
    const next = buildUpdatedSettings(activeDrag.draft, activeDrag.slot, { x: sx, y: sy });
    const updated: DragState = { ...activeDrag, draft: next };
    dragRef.current = updated;
    setDrag(updated);
    onUpdateRelight(next, false, slotDragLabel(activeDrag.slot));
  }

  function handleStagePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
    event.preventDefault();
    dragRef.current = null;
    setDrag(null);
    try {
      if (stageRef.current?.hasPointerCapture?.(event.pointerId)) {
        stageRef.current.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    onUpdateRelight(activeDrag.draft, false, slotDragLabel(activeDrag.slot));
  }

  const onUpdateRelightRef = useRef(onUpdateRelight);
  onUpdateRelightRef.current = onUpdateRelight;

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
      onUpdateRelightRef.current(activeDrag.origSettings, false, slotDragLabel(activeDrag.slot));
    };
    window.addEventListener("blur", onWindowBlur);
    return () => {
      window.removeEventListener("blur", onWindowBlur);
      dragRef.current = null;
    };
  }, []);

  function handleStageCancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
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
    onUpdateRelight(activeDrag.origSettings, false, slotDragLabel(activeDrag.slot));
  }

  const wheelHandlerRef = useRef<(slot: LightSlot, event: WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (slot: LightSlot, event: WheelEvent) => {
    if (suspended) return;
    event.preventDefault();
    event.stopPropagation();
    const light = slot === "key" ? keyLight : rimLight;
    const step = event.deltaY < 0 ? 0.06 : -0.06;
    const nextZ = round3(clamp(light.z + step, 0.05, 1.5));
    const next = buildUpdatedSettings(relight, slot, { z: nextZ, enabled: true });
    onUpdateRelight(next, true, slot === "key" ? tr("relightGizmoOverlay.keyLightDepthZ") : tr("relightGizmoOverlay.rimLightDepthZ"));
  };

  useEffect(() => {
    const node = stageRef.current;
    if (!node) return;
    const onNativeWheel = (event: WheelEvent) => {
      const handle = (event.target as HTMLElement | null)?.closest<HTMLButtonElement>(".relight-light-handle");
      const slot = handle?.dataset.lightSlot;
      if (slot === "key" || slot === "rim") {
        wheelHandlerRef.current(slot, event);
      }
    };
    node.addEventListener("wheel", onNativeWheel, { passive: false });
    return () => node.removeEventListener("wheel", onNativeWheel);
  }, []);

  const lights: Array<{
    slot: LightSlot;
    label: string;
    shortTag: string;
    light: VirtualLightSource;
    pct: [number, number];
  }> = [
    { slot: "key", label: tr("relightGizmoOverlay.keyLight"), shortTag: "K", light: keyLight, pct: keyPct },
    { slot: "rim", label: tr("relightGizmoOverlay.rimFill"), shortTag: "R", light: rimLight, pct: rimPct },
  ];

  const activeLightForReadout = selectedSlot === "key" ? keyLight : rimLight;

  return (
    <div
      ref={stageRef}
      className={`relight-gizmo-overlay ${drag ? "is-dragging" : ""} ${suspended ? "is-suspended" : ""}`}
      aria-label={tr("relightGizmoOverlay.3dDualLightControls")}
      data-relight-gizmo="active"
      onPointerMove={handleStagePointerMove}
      onPointerUp={handleStagePointerUp}
      onPointerCancel={handleStageCancelDrag}
      onLostPointerCapture={handleStageCancelDrag}
    >
      <svg className="relight-gizmo-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          {lights.map(({ slot, light }) => {
            const color = lightTintColor(light, slot);
            return (
              <linearGradient key={slot} id={`${uid}-${slot}`} x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor={color} stopOpacity={light.enabled ? 0.34 : 0.06} />
                <stop offset="100%" stopColor={color} stopOpacity="0" />
              </linearGradient>
            );
          })}
        </defs>

        {lights.map(({ slot, light, pct }) => {
          if (!light.enabled) return null;
          const color = lightTintColor(light, slot);
          const conePoints = buildConePolygon(pct, targetPct, light.cone_angle, light.falloff);
          return (
            <g key={slot} className={`relight-beam beam-${slot}`}>
              {conePoints && (
                <polygon points={conePoints} fill={`url(#${uid}-${slot})`} stroke="none" />
              )}
              <line
                x1={pct[0]}
                y1={pct[1]}
                x2={targetPct[0]}
                y2={targetPct[1]}
                stroke={color}
                strokeWidth={selectedSlot === slot ? "0.42" : "0.28"}
                strokeDasharray="1.6 1.2"
                strokeOpacity={selectedSlot === slot ? "0.88" : "0.52"}
              />
            </g>
          );
        })}

        {/* Portrait lighting focus target anchor */}
        <circle
          cx={targetPct[0]}
          cy={targetPct[1]}
          r="1.35"
          fill="none"
          stroke="rgba(255,255,255,0.78)"
          strokeWidth="0.32"
        />
        <line
          x1={targetPct[0] - 2.3}
          y1={targetPct[1]}
          x2={targetPct[0] + 2.3}
          y2={targetPct[1]}
          stroke="rgba(255,255,255,0.55)"
          strokeWidth="0.24"
        />
        <line
          x1={targetPct[0]}
          y1={targetPct[1] - 2.3}
          x2={targetPct[0]}
          y2={targetPct[1] + 2.3}
          stroke="rgba(255,255,255,0.55)"
          strokeWidth="0.24"
        />
      </svg>

      {lights.map(({ slot, label, shortTag, light, pct }) => {
        const color = lightTintColor(light, slot);
        const radiusPx = Math.round(22 + clamp(light.z, 0.05, 1.5) * 14);
        const glowOpacity = light.enabled ? clamp(0.22 + (light.intensity / 100) * 0.55, 0.18, 0.82) : 0.1;
        return (
          <button
            key={slot}
            type="button"
            data-light-slot={slot}
            className={`relight-light-handle handle-${slot} ${selectedSlot === slot ? "is-selected" : ""} ${!light.enabled ? "is-disabled" : ""}`}
            aria-label={tr("relightGizmoOverlay.dragXYZ", { label, value: Math.round(light.x * 100), value3: Math.round(light.y * 100), value4: light.z.toFixed(2) })}
            title={tr("relightGizmoOverlay.dragScrollForZDepth", { label, value: light.z.toFixed(2) })}
            style={{
              left: `${pct[0]}%`,
              top: `${pct[1]}%`,
              width: `${radiusPx}px`,
              height: `${radiusPx}px`,
              borderColor: color,
              boxShadow: `0 0 ${Math.round(14 + light.intensity * 0.18)}px rgba(0, 0, 0, 0.45), 0 0 ${Math.round(16 + light.intensity * 0.2)}px ${color}${Math.round(glowOpacity * 255).toString(16).padStart(2, "0")}`,
            }}
            onPointerDown={(event) => handleHandlePointerDown(slot, event)}
          >
            <span className="relight-handle-core" style={{ backgroundColor: color }}>
              {shortTag}
            </span>
            <span className="relight-handle-caption tnum">
              {label} {light.enabled ? `${Math.round(light.intensity)}%` : tr("relightGizmoOverlay.off")}
            </span>
          </button>
        );
      })}

      <div className="relight-gizmo-hud pc-glass-l2 tnum" role="status">
        <span>
          3D {selectedSlot === "key" ? tr("relightGizmoOverlay.keyLight") : tr("relightGizmoOverlay.rimFill")}
        </span>
        <span>
          X {Math.round(activeLightForReadout.x * 100)}% · Y {Math.round(activeLightForReadout.y * 100)}% · Z {activeLightForReadout.z.toFixed(2)}
        </span>
        <span>{tr("relightGizmoOverlay.coneAngle")} {Math.round(activeLightForReadout.cone_angle)}°</span>
      </div>
    </div>
  );
}
