import { tr } from "../i18n";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { predictInteractiveMask } from "../services/client";
import { toFramedPointUnclamped, toSourcePoint } from "../services/framing";
import { normalizeInteractiveBox } from "../services/local";
import type {
  EditPreview,
  Framing,
  InteractiveMaskPrompt,
  InteractiveMaskRequest,
  LocalAdjustment,
  SourcePoint,
} from "../types/api";

interface LocalInteractiveOverlayProps {
  sourcePath: string;
  preview: EditPreview;
  cleanupId?: string | null;
  framing: Framing;
  layer: LocalAdjustment;
  pointLabelMode: 0 | 1;
  showMask: boolean;
  suspended: boolean;
  onUpdateLayer: (updated: LocalAdjustment, commit: boolean, label: string) => void;
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const BOX_DRAG_PX = 5;

interface PromptDrag {
  pointerId: number;
  start: SourcePoint;
  clientX: number;
  clientY: number;
  isNegative: boolean;
}

export function LocalInteractiveOverlay({
  sourcePath,
  preview,
  cleanupId,
  framing,
  layer,
  pointLabelMode,
  showMask,
  suspended,
  onUpdateLayer,
}: LocalInteractiveOverlayProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [dragBox, setDragBox] = useState<{ start: SourcePoint; current: SourcePoint } | null>(null);
  const [fastOverlay, setFastOverlay] = useState<{
    key: string;
    maskPng: string;
  } | null>(null);

  const prompt: InteractiveMaskPrompt = useMemo(
    () => layer.interactive_prompt ?? { points: [], labels: [], box: null },
    [layer.interactive_prompt],
  );

  // Only the single unrefined mask can be served by the quick endpoint.
  const simpleMask = !layer.strokes.length && !layer.modifiers?.length &&
    (!layer.range_mask || layer.range_mask.mode === "none");
  const target = {
    input_path: sourcePath,
    semantic_mask_key: preview.semantic_mask_key,
    cleanup_id: cleanupId,
    points: prompt.points,
    labels: prompt.labels,
    box: prompt.box ?? null,
    framing,
  };
  const dragKey = JSON.stringify([layer.id, preview.source_size, target]);
  // A tone edit may recreate the recipe objects with identical prompt data.
  // Key the request by its actual payload so this does not restart inference.
  // Without the displayed geometry key, wait for the composited preview.
  const promptKey = showMask && simpleMask && sourcePath && preview.semantic_mask_key &&
    (prompt.points.length || prompt.box)
    ? JSON.stringify({
        ...target,
        invert: layer.invert === true,
        feather: layer.feather ?? 0,
        opacity: layer.opacity,
      } satisfies InteractiveMaskRequest)
    : null;

  useEffect(() => {
    if (!promptKey) {
      setFastOverlay(null);
      return;
    }
    const ctrl = new AbortController();
    void predictInteractiveMask(JSON.parse(promptKey), ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted && res.mask_png) {
          setFastOverlay({ key: promptKey, maskPng: res.mask_png });
        }
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, [promptKey]);

  const dragRef = useRef<PromptDrag | null>(null);
  const cancelDrag = useCallback(() => {
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    setDragBox(null);
    const stage = stageRef.current;
    if (stage?.hasPointerCapture?.(drag.pointerId)) {
      stage.releasePointerCapture(drag.pointerId);
    }
  }, []);

  useLayoutEffect(() => {
    cancelDrag();
  }, [cancelDrag, dragKey, suspended]);

  useEffect(() => {
    window.addEventListener("blur", cancelDrag);
    return () => window.removeEventListener("blur", cancelDrag);
  }, [cancelDrag]);

  const framedPoints = useMemo(
    () =>
      prompt.points.map((pt, idx) => ({
        framed: toFramedPointUnclamped(pt, preview.source_size, framing),
        label: prompt.labels[idx] ?? 1,
        origIdx: idx,
      })),
    [framing, preview.source_size, prompt.labels, prompt.points],
  );

  const framedBox = useMemo(() => {
    if (!prompt.box) return null;
    const [bx0, by0, bx1, by1] = prompt.box;
    const corners: SourcePoint[] = [
      [bx0, by0],
      [bx1, by0],
      [bx1, by1],
      [bx0, by1],
    ];
    const mapped = corners.map((pt) => toFramedPointUnclamped(pt, preview.source_size, framing));
    const xs = mapped.map((p) => p[0]);
    const ys = mapped.map((p) => p[1]);
    return [
      Math.min(...xs),
      Math.min(...ys),
      Math.max(...xs),
      Math.max(...ys),
    ] as const;
  }, [framing, preview.source_size, prompt.box]);

  function clientToNorm(clientX: number, clientY: number): SourcePoint {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.5];
    return [
      clamp01((clientX - rect.left) / rect.width),
      clamp01((clientY - rect.top) / rect.height),
    ];
  }

  function handlePointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (suspended || !event.isPrimary || (event.button !== 0 && event.button !== 2) || dragRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    const norm = clientToNorm(event.clientX, event.clientY);
    const isNegative = event.button === 2 || event.altKey || pointLabelMode === 0;
    dragRef.current = {
      pointerId: event.pointerId,
      start: norm,
      clientX: event.clientX,
      clientY: event.clientY,
      isNegative,
    };
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
    if (!isNegative) {
      setDragBox({ start: norm, current: norm });
    }
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const drag = dragRef.current;
    if (!drag || drag.isNegative || suspended || event.pointerId !== drag.pointerId) return;
    setDragBox({ start: drag.start, current: clientToNorm(event.clientX, event.clientY) });
  }

  function handlePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const currentDrag = dragRef.current;
    if (!currentDrag || event.pointerId !== currentDrag.pointerId) return;
    cancelDrag();
    if (suspended) return;

    const endNorm = clientToNorm(event.clientX, event.clientY);
    const dx = Math.abs(event.clientX - currentDrag.clientX);
    const dy = Math.abs(event.clientY - currentDrag.clientY);
    if (!currentDrag.isNegative && dx >= BOX_DRAG_PX && dy >= BOX_DRAG_PX) {
      const fx0 = Math.min(currentDrag.start[0], endNorm[0]);
      const fy0 = Math.min(currentDrag.start[1], endNorm[1]);
      const fx1 = Math.max(currentDrag.start[0], endNorm[0]);
      const fy1 = Math.max(currentDrag.start[1], endNorm[1]);
      const sourceCorners = ([
        [fx0, fy0],
        [fx1, fy0],
        [fx1, fy1],
        [fx0, fy1],
      ] as SourcePoint[]).map((pt) => toSourcePoint(pt, preview.source_size, framing));
      const xs = sourceCorners.map((p) => p[0]);
      const ys = sourceCorners.map((p) => p[1]);
      const box = normalizeInteractiveBox([
        Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys),
      ]);
      if (box) {
        onUpdateLayer(
          {
            ...layer,
            mask_type: "interactive_ai",
            interactive_prompt: {
              points: prompt.points,
              labels: prompt.labels,
              box,
            },
          },
          true,
          tr("localInteractiveOverlay.sam21BoxMask"),
        );
      }
      return;
    }

    if (prompt.points.length >= 64) return;
    const srcPt = toSourcePoint(endNorm, preview.source_size, framing);
    const nextLabel: 0 | 1 = currentDrag.isNegative ? 0 : 1;
    onUpdateLayer(
      {
        ...layer,
        mask_type: "interactive_ai",
        interactive_prompt: {
          points: [...prompt.points, srcPt],
          labels: [...prompt.labels, nextLabel],
          box: prompt.box ?? null,
        },
      },
      true,
      nextLabel === 1 ? tr("localInteractiveOverlay.sam21IncludePoint") : tr("localInteractiveOverlay.sam21ExcludePoint"),
    );
  }

  function handleCancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
    if (dragRef.current?.pointerId === event.pointerId) cancelDrag();
  }

  const draftRect = dragBox
    ? ([
        Math.min(dragBox.start[0], dragBox.current[0]),
        Math.min(dragBox.start[1], dragBox.current[1]),
        Math.max(dragBox.start[0], dragBox.current[0]),
        Math.max(dragBox.start[1], dragBox.current[1]),
      ] as const)
    : null;

  const activeFastMask = fastOverlay?.key === promptKey ? fastOverlay : null;

  return (
    <div
      ref={stageRef}
      className={`local-gradient-overlay local-interactive-overlay ${suspended ? "is-suspended" : ""}`}
      style={{
        cursor: suspended ? "grab" : "crosshair",
        pointerEvents: suspended ? "none" : "auto",
      }}
      aria-label={tr("localInteractiveOverlay.sam21SelectionCanvas")}
      onContextMenu={(e) => e.preventDefault()}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handleCancelDrag}
      onLostPointerCapture={handleCancelDrag}
    >
      {activeFastMask && (
        <img
          src={activeFastMask.maskPng}
          alt={tr("localInteractiveOverlay.sam21LiveMask")}
          className="clothing-mask-overlay"
          style={{ pointerEvents: "none" }}
        />
      )}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="local-gradient-svg" aria-hidden="true">
        {framedBox && (
          <rect
            x={framedBox[0] * 100}
            y={framedBox[1] * 100}
            width={Math.max(0.5, (framedBox[2] - framedBox[0]) * 100)}
            height={Math.max(0.5, (framedBox[3] - framedBox[1]) * 100)}
            fill="rgba(72, 212, 138, 0.08)"
            stroke="#48d48a"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            vectorEffect="non-scaling-stroke"
          />
        )}
        {draftRect && (draftRect[2] - draftRect[0] >= 0.01 || draftRect[3] - draftRect[1] >= 0.01) && (
          <rect
            x={draftRect[0] * 100}
            y={draftRect[1] * 100}
            width={(draftRect[2] - draftRect[0]) * 100}
            height={(draftRect[3] - draftRect[1]) * 100}
            fill="rgba(214, 184, 141, 0.14)"
            stroke="#d6b88d"
            strokeWidth="1.5"
            strokeDasharray="3 2"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      {framedPoints
        .filter((item) => item.framed[0] >= 0 && item.framed[0] <= 1 && item.framed[1] >= 0 && item.framed[1] <= 1)
        .map((item) => (
          <span
            key={`${item.origIdx}_${item.framed[0]}_${item.framed[1]}`}
            title={item.label === 1 ? tr("localInteractiveOverlay.include", { value: item.origIdx + 1 }) : tr("localInteractiveOverlay.exclude", { value: item.origIdx + 1 })}
            style={{
              position: "absolute",
              left: `${item.framed[0] * 100}%`,
              top: `${item.framed[1] * 100}%`,
              transform: "translate(-50%, -50%)",
              width: "14px",
              height: "14px",
              borderRadius: "999px",
              background: item.label === 1 ? "#2fc47c" : "#ee5c5c",
              border: "2px solid #ffffff",
              boxShadow: "0 1px 4px rgba(0,0,0,0.45)",
              color: "#ffffff",
              fontSize: "10px",
              fontWeight: 700,
              lineHeight: "10px",
              textAlign: "center",
              pointerEvents: "none",
            }}
          >
            {item.label === 1 ? "+" : "−"}
          </span>
        ))}
    </div>
  );
}
