import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { predictInteractiveMask } from "../services/client";
import { toFramedPointUnclamped, toSourcePoint } from "../services/framing";
import type {
  EditPreview,
  Framing,
  InteractiveMaskPrompt,
  LocalAdjustment,
  SourcePoint,
} from "../types/api";

interface LocalInteractiveOverlayProps {
  sourcePath: string;
  preview: EditPreview;
  framing: Framing;
  layer: LocalAdjustment;
  pointLabelMode: 0 | 1;
  showMask: boolean;
  suspended: boolean;
  onUpdateLayer: (updated: LocalAdjustment, commit: boolean, label: string) => void;
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const round4 = (v: number) => Math.round(v * 10000) / 10000;

export function LocalInteractiveOverlay({
  sourcePath,
  preview,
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
    iou: number;
    modelId: string;
  } | null>(null);

  const prompt: InteractiveMaskPrompt = useMemo(
    () => layer.interactive_prompt ?? { points: [], labels: [], box: null },
    [layer.interactive_prompt],
  );

  const promptKey = useMemo(
    () =>
      JSON.stringify({
        sourcePath,
        points: prompt.points,
        labels: prompt.labels,
        box: prompt.box ?? null,
        invert: layer.invert === true,
        feather: layer.feather ?? 0,
        framing,
      }),
    [framing, layer.feather, layer.invert, prompt.box, prompt.labels, prompt.points, sourcePath],
  );

  useEffect(() => {
    const hasPrompt = prompt.points.length > 0 || Boolean(prompt.box);
    if (!sourcePath || !hasPrompt || !showMask) {
      setFastOverlay(null);
      return;
    }
    const ctrl = new AbortController();
    void predictInteractiveMask(
      {
        input_path: sourcePath,
        points: prompt.points,
        labels: prompt.labels,
        box: prompt.box ?? null,
        framing,
        invert: layer.invert === true,
        feather: layer.feather ?? 0,
      },
      ctrl.signal,
    )
      .then((res) => {
        if (!ctrl.signal.aborted && res.mask_png) {
          setFastOverlay({
            key: promptKey,
            maskPng: res.mask_png,
            iou: res.iou_score,
            modelId: res.model_id,
          });
        }
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, [framing, layer.feather, layer.invert, prompt.box, prompt.labels, prompt.points, promptKey, showMask, sourcePath]);

  const activePointerIdRef = useRef<number | null>(null);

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
    const p0 = toFramedPointUnclamped([prompt.box[0], prompt.box[1]], preview.source_size, framing);
    const p1 = toFramedPointUnclamped([prompt.box[2], prompt.box[3]], preview.source_size, framing);
    return [
      Math.min(p0[0], p1[0]),
      Math.min(p0[1], p1[1]),
      Math.max(p0[0], p1[0]),
      Math.max(p0[1], p1[1]),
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
    if (suspended || !event.isPrimary || (event.button !== 0 && event.button !== 2) || activePointerIdRef.current !== null) return;
    event.preventDefault();
    event.stopPropagation();
    const norm = clientToNorm(event.clientX, event.clientY);
    activePointerIdRef.current = event.pointerId;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
    setDragBox({ start: norm, current: norm });
  }

  function handlePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!dragBox || suspended) return;
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    const norm = clientToNorm(event.clientX, event.clientY);
    setDragBox({ ...dragBox, current: norm });
  }

  function handlePointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    if (!dragBox) return;
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    activePointerIdRef.current = null;
    const endNorm = clientToNorm(event.clientX, event.clientY);
    const dx = Math.abs(endNorm[0] - dragBox.start[0]);
    const dy = Math.abs(endNorm[1] - dragBox.start[1]);
    setDragBox(null);
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
    if (suspended) return;

    if (dx >= 0.02 && dy >= 0.02) {
      const s0 = toSourcePoint(dragBox.start, preview.source_size, framing);
      const s1 = toSourcePoint(endNorm, preview.source_size, framing);
      const box: [number, number, number, number] = [
        round4(clamp01(Math.min(s0[0], s1[0]))),
        round4(clamp01(Math.min(s0[1], s1[1]))),
        round4(clamp01(Math.max(s0[0], s1[0]))),
        round4(clamp01(Math.max(s0[1], s1[1]))),
      ];
      if (box[2] - box[0] >= 0.008 && box[3] - box[1] >= 0.008) {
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
          "SAM 2.1 框选局部蒙版",
        );
      }
      return;
    }

    if (prompt.points.length >= 64) return;
    const srcPt = toSourcePoint(endNorm, preview.source_size, framing);
    const quantized: SourcePoint = [round4(clamp01(srcPt[0])), round4(clamp01(srcPt[1]))];
    const isNegative = event.button === 2 || event.altKey || pointLabelMode === 0;
    const nextLabel: 0 | 1 = isNegative ? 0 : 1;
    onUpdateLayer(
      {
        ...layer,
        mask_type: "interactive_ai",
        interactive_prompt: {
          points: [...prompt.points, quantized],
          labels: [...prompt.labels, nextLabel],
          box: prompt.box ?? null,
        },
      },
      true,
      nextLabel === 1 ? "SAM 2.1 正向点选目标" : "SAM 2.1 负向排除点",
    );
  }

  function handleCancelDrag(event: ReactPointerEvent<HTMLDivElement>) {
    if (activePointerIdRef.current !== null && event.pointerId !== activePointerIdRef.current) return;
    activePointerIdRef.current = null;
    setDragBox(null);
  }

  const draftRect = dragBox
    ? ([
        Math.min(dragBox.start[0], dragBox.current[0]),
        Math.min(dragBox.start[1], dragBox.current[1]),
        Math.max(dragBox.start[0], dragBox.current[0]),
        Math.max(dragBox.start[1], dragBox.current[1]),
      ] as const)
    : null;

  const activeFastMask =
    showMask && fastOverlay && fastOverlay.key === promptKey ? fastOverlay : null;

  return (
    <div
      ref={stageRef}
      className={`local-gradient-overlay local-interactive-overlay ${suspended ? "is-suspended" : ""}`}
      style={{
        cursor: suspended ? "grab" : "crosshair",
        pointerEvents: suspended ? "none" : "auto",
      }}
      aria-label="SAM 2.1 AI 点选与框选交互画布"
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
          alt="SAM 2.1 实时分割蒙版预览"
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
            title={item.label === 1 ? `正向锚点 #${item.origIdx + 1}` : `排除锚点 #${item.origIdx + 1}`}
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
