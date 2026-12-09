import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart2,
  Cpu,
  Eraser,
  Eye,
  FolderOpen,
  ImagePlus,
  Loader2,
  MoveHorizontal,
  Server,
  Sparkles,
  Undo2,
  UserCheck,
  WifiOff,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  computeCanvasHistogramRgb,
  MobileWebglRenderer,
} from "../services/mobileWebgl";
import { formatRawExifBadge } from "../services/rawLocalDecoder";
import { ROI_ZOOM_THRESHOLD } from "../services/viewportAdaptive";
import type {
  HomeRigConnection,
  MobileColorRecipe,
  MobileComputeSource,
  MobileHistogramRgb,
  MobilePhotoSource,
  MobileRepairStroke,
  PreviewFaceBox,
} from "../types/mobile";

interface MobileCanvasStageProps {
  photo: MobilePhotoSource | null;
  recipe: MobileColorRecipe;
  computeSource: MobileComputeSource;
  homeRig: HomeRigConnection;
  remoteHistogram: MobileHistogramRgb | null;
  isRenderingRemote: boolean;
  isRenderingRoi: boolean;
  statusMessage: string | null;
  zoom: number;
  pan: { x: number; y: number };
  onViewportChange: (zoom: number, pan: { x: number; y: number }) => void;
  onStageMeasure: (size: { stageW: number; stageH: number; mediaW: number; mediaH: number }) => void;
  faceRegions: PreviewFaceBox[];
  selectedFaceIndex: number | null;
  onSelectFace: (index: number | null) => void;
  spotHealActive: boolean;
  spotBrushSize: number;
  repairs: MobileRepairStroke[];
  onToggleSpotHeal: () => void;
  onChangeSpotBrushSize: (size: number) => void;
  onAddRepairStroke: (stroke: MobileRepairStroke) => void;
  onUndoRepairStroke: () => void;
  onPickLocalPhoto: () => void;
  onOpenHomeRigSheet: () => void;
  onLoadSamplePortrait: () => void;
}

function buildHistogramPolyline(bins: number[], width: number, height: number): string {
  if (!bins || bins.length === 0) return "";
  const step = Math.max(1, Math.floor(bins.length / 64));
  const reduced: number[] = [];
  let maxVal = 1;
  for (let i = 0; i < bins.length; i += step) {
    let sum = 0;
    for (let j = i; j < Math.min(bins.length, i + step); j++) {
      sum += bins[j];
    }
    reduced.push(sum);
    if (sum > maxVal) maxVal = sum;
  }
  return reduced
    .map((val, idx) => {
      const x = (idx / Math.max(1, reduced.length - 1)) * width;
      const y = height - (val / maxVal) * (height - 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export const MobileCanvasStage: React.FC<MobileCanvasStageProps> = ({
  photo,
  recipe,
  computeSource,
  homeRig,
  remoteHistogram,
  isRenderingRemote,
  isRenderingRoi,
  statusMessage,
  zoom,
  pan,
  onViewportChange,
  onStageMeasure,
  faceRegions,
  selectedFaceIndex,
  onSelectFace,
  spotHealActive,
  spotBrushSize,
  repairs,
  onToggleSpotHeal,
  onChangeSpotBrushSize,
  onAddRepairStroke,
  onUndoRepairStroke,
  onPickLocalPhoto,
  onOpenHomeRigSheet,
  onLoadSamplePortrait,
}) => {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const mediaBoxRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const loadedImageRef = useRef<HTMLImageElement | null>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{ dist: number; zoom: number } | null>(null);
  const dragLastRef = useRef<{ x: number; y: number } | null>(null);
  const longPressTimerRef = useRef<number | null>(null);
  const activeStrokeRef = useRef<[number, number][]>([]);
  const draggingSplitRef = useRef(false);

  const [imageReadySeq, setImageReadySeq] = useState(0);
  const [holdingBefore, setHoldingBefore] = useState(false);
  const [splitCompareOpen, setSplitCompareOpen] = useState(false);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [showHistogram, setShowHistogram] = useState(false);
  const [localHistogram, setLocalHistogram] = useState<MobileHistogramRgb | null>(null);
  const [showFaceBoxes, setShowFaceBoxes] = useState(true);
  const [draftPoints, setDraftPoints] = useState<[number, number][]>([]);

  const activeVisualUrl = useMemo(() => {
    if (!photo) return null;
    if (computeSource === "home_rig" && photo.remoteAfterUrl) {
      return holdingBefore
        ? photo.remoteBeforeUrl || photo.localPreviewUrl || photo.remoteAfterUrl
        : photo.remoteAfterUrl;
    }
    return photo.localPreviewUrl || photo.remoteAfterUrl;
  }, [photo, computeSource, holdingBefore]);

  const useDirectRemoteImage =
    computeSource === "home_rig" && Boolean(photo?.remoteAfterUrl);

  const splitBeforeUrl = useMemo(() => {
    if (!photo) return null;
    if (useDirectRemoteImage) {
      return photo.remoteBeforeUrl || photo.localPreviewUrl || null;
    }
    return photo.localPreviewUrl || null;
  }, [photo, useDirectRemoteImage]);

  const showSplitOverlay =
    splitCompareOpen && !spotHealActive && !holdingBefore && Boolean(splitBeforeUrl);

  const reportStageMetrics = (mediaW: number, mediaH: number) => {
    const rect = frameRef.current?.getBoundingClientRect();
    if (rect && rect.width > 0 && rect.height > 0 && mediaW > 0 && mediaH > 0) {
      onStageMeasure({ stageW: rect.width, stageH: rect.height, mediaW, mediaH });
    }
  };

  useEffect(() => {
    if (useDirectRemoteImage || !photo?.localPreviewUrl) {
      loadedImageRef.current = null;
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      loadedImageRef.current = img;
      const canvas = canvasRef.current;
      if (canvas) {
        const maxSide = 1440;
        const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
        canvas.width = Math.max(1, Math.round((img.naturalWidth || 960) * scale));
        canvas.height = Math.max(1, Math.round((img.naturalHeight || 1280) * scale));
        if (!rendererRef.current) {
          rendererRef.current = new MobileWebglRenderer(canvas);
        }
        rendererRef.current.setSource(img);
        reportStageMetrics(canvas.width, canvas.height);
      }
      setImageReadySeq((v) => v + 1);
    };
    img.src = photo.localPreviewUrl;
    return () => {
      cancelled = true;
    };
  }, [photo?.localPreviewUrl, useDirectRemoteImage]);

  useEffect(() => {
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
      if (longPressTimerRef.current !== null) {
        window.clearTimeout(longPressTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (useDirectRemoteImage || !loadedImageRef.current || !canvasRef.current) return;
    const canvas = canvasRef.current;
    if (!rendererRef.current) {
      rendererRef.current = new MobileWebglRenderer(canvas);
      rendererRef.current.setSource(loadedImageRef.current);
    }
    const neutralRecipe: MobileColorRecipe = holdingBefore
      ? {
          ...recipe,
          exposure: 0,
          contrast: 0,
          highlights: 0,
          shadows: 0,
          whites: 0,
          blacks: 0,
          temperature: 0,
          tint: 0,
          vibrance: 0,
          saturation: 0,
          vignette: 0,
          hsl: {
            red: { hue: 0, saturation: 0, lightness: 0 },
            orange: { hue: 0, saturation: 0, lightness: 0 },
            yellow: { hue: 0, saturation: 0, lightness: 0 },
            green: { hue: 0, saturation: 0, lightness: 0 },
            aqua: { hue: 0, saturation: 0, lightness: 0 },
            blue: { hue: 0, saturation: 0, lightness: 0 },
            purple: { hue: 0, saturation: 0, lightness: 0 },
            magenta: { hue: 0, saturation: 0, lightness: 0 },
          },
        }
      : recipe;

    rendererRef.current.render(neutralRecipe);
    const hist = computeCanvasHistogramRgb(canvas);
    if (hist) {
      setLocalHistogram(hist);
    }
  }, [recipe, holdingBefore, imageReadySeq, useDirectRemoteImage]);

  const clientToNormalizedImagePoint = (clientX: number, clientY: number): [number, number] | null => {
    const box = mediaBoxRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0 || box.height <= 0) return null;
    const u = (clientX - box.left) / box.width;
    const v = (clientY - box.top) / box.height;
    if (u < 0 || u > 1 || v < 0 || v > 1) return null;
    return [Number(clamp(u, 0, 1).toFixed(4)), Number(clamp(v, 0, 1).toFixed(4))];
  };

  const clearLongPress = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  };

  const updateSplitFromClientX = (clientX: number) => {
    const box = mediaBoxRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0) return;
    const next = clamp((clientX - box.left) / box.width, 0.06, 0.94);
    setSplitRatio(Number(next.toFixed(4)));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingSplitRef.current) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      clearLongPress();
      setHoldingBefore(false);
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      pinchStartRef.current = { dist: Math.max(1, dist), zoom };
      return;
    }

    if (spotHealActive) {
      const norm = clientToNormalizedImagePoint(e.clientX, e.clientY);
      if (norm) {
        activeStrokeRef.current = [norm];
        setDraftPoints([norm]);
      }
      return;
    }

    if (zoom > 1.05) {
      dragLastRef.current = { x: e.clientX, y: e.clientY };
    } else if (!showSplitOverlay) {
      clearLongPress();
      longPressTimerRef.current = window.setTimeout(() => {
        setHoldingBefore(true);
      }, 170);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const nextZoom = clamp(
        (pinchStartRef.current.zoom * dist) / pinchStartRef.current.dist,
        1,
        4,
      );
      onViewportChange(
        Number(nextZoom.toFixed(2)),
        nextZoom <= 1.02 ? { x: 0, y: 0 } : pan,
      );
      return;
    }

    if (spotHealActive && activeStrokeRef.current.length > 0) {
      const norm = clientToNormalizedImagePoint(e.clientX, e.clientY);
      if (norm && activeStrokeRef.current.length < 180) {
        const prev = activeStrokeRef.current[activeStrokeRef.current.length - 1];
        if (Math.hypot(norm[0] - prev[0], norm[1] - prev[1]) >= 0.004) {
          activeStrokeRef.current.push(norm);
          setDraftPoints([...activeStrokeRef.current]);
        }
      }
      return;
    }

    if (zoom > 1.05 && dragLastRef.current) {
      const dx = e.clientX - dragLastRef.current.x;
      const dy = e.clientY - dragLastRef.current.y;
      dragLastRef.current = { x: e.clientX, y: e.clientY };
      const limit = 260 * zoom;
      onViewportChange(zoom, {
        x: clamp(pan.x + dx, -limit, limit),
        y: clamp(pan.y + dy, -limit, limit),
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    clearLongPress();
    setHoldingBefore(false);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      dragLastRef.current = null;
    }
    if (spotHealActive && activeStrokeRef.current.length > 0) {
      const points = activeStrokeRef.current;
      activeStrokeRef.current = [];
      setDraftPoints([]);
      onAddRepairStroke({
        kind: "heal",
        size: spotBrushSize,
        feather: 0.5,
        flow: 0.88,
        points,
        engine: "auto",
      });
    }
  };

  const activeHistogram = useDirectRemoteImage ? remoteHistogram : localHistogram;

  const roiOverlayStyle = useMemo<React.CSSProperties | null>(() => {
    if (
      !useDirectRemoteImage ||
      holdingBefore ||
      zoom < ROI_ZOOM_THRESHOLD ||
      !photo?.remoteRoiUrl ||
      !photo.remoteRoiBox ||
      !photo.remoteFramedSize
    ) {
      return null;
    }
    const [rx, ry, rw, rh] = photo.remoteRoiBox;
    const [fw, fh] = photo.remoteFramedSize;
    if (fw <= 0 || fh <= 0 || rw <= 0 || rh <= 0) return null;
    return {
      left: `${(rx / fw) * 100}%`,
      top: `${(ry / fh) * 100}%`,
      width: `${(rw / fw) * 100}%`,
      height: `${(rh / fh) * 100}%`,
    };
  }, [useDirectRemoteImage, holdingBefore, zoom, photo]);

  if (!photo) {
    return (
      <section className="pc-stage pc-stage-empty" aria-label="暗房画布">
        <div className="pc-empty-card">
          <div className="pc-empty-mark" aria-hidden="true">
            <Sparkles size={20} />
          </div>
          <h1>Portrait Craft 移动修图舱</h1>
          <p>
            断网可 60fps 实时调色与离线直开 RAW；出门 5G 通过内置 QUIC 打洞直连家里电脑显卡，全套商业人像精修零云端费。
          </p>

          <div className="pc-empty-actions">
            <button type="button" className="pc-btn pc-btn-primary" onClick={onPickLocalPhoto}>
              <ImagePlus size={18} />
              <span>打开照片 / 相机 RAW 原片 (.ARW)</span>
            </button>
            <button type="button" className="pc-btn pc-btn-secondary" onClick={onOpenHomeRigSheet}>
              <Server size={18} />
              <span>{homeRig.connected ? "浏览家里电脑原片" : "配对家里电脑算力"}</span>
            </button>
            <button type="button" className="pc-btn pc-btn-ghost" onClick={onLoadSamplePortrait}>
              <FolderOpen size={16} />
              <span>载入内置人像样张体验</span>
            </button>
          </div>
        </div>
      </section>
    );
  }

  const fileBadgeText =
    photo.isRaw && photo.rawExif ? formatRawExifBadge(photo.rawExif) : photo.name;

  return (
    <section className="pc-stage pc-stage-immersive" aria-label="暗房预览画布">
      <div
        ref={frameRef}
        className={`pc-canvas-frame ${spotHealActive ? "is-healing" : ""}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={() => {
          if (spotHealActive) return;
          if (zoom > 1.2) {
            onViewportChange(1, { x: 0, y: 0 });
          } else {
            onViewportChange(2.5, { x: 0, y: 0 });
          }
        }}
      >
        <div
          ref={mediaBoxRef}
          className="pc-media-transform"
          style={{
            transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
          }}
        >
          {useDirectRemoteImage && activeVisualUrl ? (
            <img
              src={activeVisualUrl}
              alt={photo.name}
              className="pc-stage-media"
              draggable={false}
              onLoad={(e) => {
                const img = e.currentTarget;
                reportStageMetrics(img.naturalWidth || 1280, img.naturalHeight || 960);
              }}
            />
          ) : (
            <canvas ref={canvasRef} className="pc-stage-media" />
          )}

          {roiOverlayStyle && photo.remoteRoiUrl && (
            <img
              src={photo.remoteRoiUrl}
              alt="1:1 局部高清细节"
              className="pc-roi-patch"
              style={roiOverlayStyle}
              draggable={false}
            />
          )}

          {showSplitOverlay && splitBeforeUrl && (
            <>
              <img
                src={splitBeforeUrl}
                alt="原图对比层"
                className="pc-split-before-img"
                style={{ clipPath: `inset(0 ${(1 - splitRatio) * 100}% 0 0)` }}
                draggable={false}
              />
              <div
                className="pc-split-divider"
                style={{ left: `${splitRatio * 100}%` }}
                role="slider"
                tabIndex={0}
                aria-label="原图与精修分屏对比分割线"
                aria-valuemin={6}
                aria-valuemax={94}
                aria-valuenow={Math.round(splitRatio * 100)}
                onPointerDown={(ev) => {
                  ev.stopPropagation();
                  draggingSplitRef.current = true;
                  ev.currentTarget.setPointerCapture?.(ev.pointerId);
                  updateSplitFromClientX(ev.clientX);
                }}
                onPointerMove={(ev) => {
                  if (!draggingSplitRef.current) return;
                  ev.stopPropagation();
                  updateSplitFromClientX(ev.clientX);
                }}
                onPointerUp={(ev) => {
                  ev.stopPropagation();
                  draggingSplitRef.current = false;
                }}
                onPointerCancel={(ev) => {
                  ev.stopPropagation();
                  draggingSplitRef.current = false;
                }}
                onKeyDown={(ev) => {
                  if (ev.key === "ArrowLeft") {
                    ev.preventDefault();
                    setSplitRatio((r) => clamp(Number((r - 0.04).toFixed(3)), 0.06, 0.94));
                  } else if (ev.key === "ArrowRight") {
                    ev.preventDefault();
                    setSplitRatio((r) => clamp(Number((r + 0.04).toFixed(3)), 0.06, 0.94));
                  }
                }}
              >
                <span className="pc-split-tag pc-split-tag-left">原图</span>
                <span className="pc-split-handle" aria-hidden="true">
                  <MoveHorizontal size={14} />
                </span>
                <span className="pc-split-tag pc-split-tag-right">效果</span>
              </div>
            </>
          )}

          {showFaceBoxes &&
            faceRegions.length > 0 &&
            !spotHealActive &&
            !holdingBefore &&
            faceRegions.map((face) => {
              const selected = selectedFaceIndex === face.face_index;
              return (
                <button
                  key={face.face_index}
                  type="button"
                  className={`pc-face-box ${selected ? "is-selected" : ""}`}
                  style={{
                    left: `${face.x * 100}%`,
                    top: `${face.y * 100}%`,
                    width: `${face.width * 100}%`,
                    height: `${face.height * 100}%`,
                  }}
                  onPointerDown={(ev) => ev.stopPropagation()}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    onSelectFace(selected ? null : face.face_index);
                  }}
                  title={`点击单独精修脸 #${face.face_index + 1}`}
                >
                  <span>#{face.face_index + 1}</span>
                </button>
              );
            })}

          {(spotHealActive || draftPoints.length > 0) && (
            <div className="pc-heal-overlay" aria-hidden="true">
              {repairs.map((stroke, idx) => {
                const pt = stroke.points[0];
                if (!pt) return null;
                return (
                  <span
                    key={`r_${idx}`}
                    className="pc-heal-pin"
                    style={{
                      left: `${pt[0] * 100}%`,
                      top: `${pt[1] * 100}%`,
                    }}
                  />
                );
              })}
              {draftPoints.map((pt, idx) => (
                <span
                  key={`d_${idx}`}
                  className="pc-heal-pin is-draft"
                  style={{
                    left: `${pt[0] * 100}%`,
                    top: `${pt[1] * 100}%`,
                  }}
                />
              ))}
            </div>
          )}
        </div>

        {/* Top-left floating compute & RAW/histogram HUD */}
        <div className="pc-stage-corner pc-corner-tl" onPointerDown={(e) => e.stopPropagation()}>
          <button
            type="button"
            className={`pc-compute-pill ${computeSource === "home_rig" ? "is-remote" : "is-local"}`}
            onClick={onOpenHomeRigSheet}
          >
            {computeSource === "home_rig" ? (
              <>
                {homeRig.transportMode === "p2p_hole_punch" ? (
                  <Zap size={12} />
                ) : (
                  <Server size={12} />
                )}
                <span>
                  {homeRig.nodeInfo?.gpu_name ?? "家庭显卡"}
                  {homeRig.latencyMs ? ` · ${homeRig.latencyMs}ms` : ""}
                </span>
              </>
            ) : (
              <>
                {homeRig.connected ? <Cpu size={12} /> : <WifiOff size={12} />}
                <span>离线暗房</span>
              </>
            )}
          </button>

          <span className="pc-stage-meta-pill" title={photo.remotePath ?? photo.name}>
            {photo.isRaw && <strong className="pc-raw-inline">RAW</strong>}
            <span>{fileBadgeText}</span>
          </span>

          {activeHistogram && (
            <button
              type="button"
              className={`pc-tool-pill pc-tool-icon-only ${showHistogram ? "is-on" : ""}`}
              onClick={() => setShowHistogram((v) => !v)}
              title={showHistogram ? "收起 RGB 直方图" : "查看 RGB 直方图"}
              aria-label="切换 RGB 直方图"
            >
              <BarChart2 size={13} />
            </button>
          )}
        </div>

        {showHistogram && activeHistogram && (
          <div
            className="pc-floating-histogram"
            aria-label="RGB 直方图"
            onPointerDown={(e) => e.stopPropagation()}
          >
            <svg viewBox="0 0 96 30" preserveAspectRatio="none">
              <rect x="54" y="0" width="26" height="30" fill="rgba(255, 138, 0, 0.14)" />
              <polyline
                fill="none"
                stroke="rgba(248, 113, 113, 0.85)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.r, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(74, 222, 128, 0.85)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.g, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(96, 165, 250, 0.88)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.b, 96, 30)}
              />
            </svg>
          </div>
        )}

        {/* Top-right floating precision tool pills */}
        <div className="pc-stage-tools" onPointerDown={(e) => e.stopPropagation()}>
          <button
            type="button"
            className={`pc-tool-pill ${zoom >= ROI_ZOOM_THRESHOLD ? "is-on" : ""}`}
            onClick={() =>
              zoom > 1.2
                ? onViewportChange(1, { x: 0, y: 0 })
                : onViewportChange(2.5, { x: 0, y: 0 })
            }
            title="切换 1x 全图 / 2.5x 细节（放大自动拉取电脑 1:1 高清切片）"
          >
            {zoom > 1.2 ? <ZoomOut size={13} /> : <ZoomIn size={13} />}
            <span>{zoom > 1.05 ? `${zoom.toFixed(1)}x` : "2.5x"}</span>
          </button>

          <button
            type="button"
            className={`pc-tool-pill ${spotHealActive ? "is-on" : ""}`}
            onClick={onToggleSpotHeal}
            title="开启手指点涂祛痘/消除杂物"
          >
            <Eraser size={13} />
            <span>祛痘{repairs.length > 0 ? `(${repairs.length})` : ""}</span>
          </button>

          {spotHealActive && (
            <>
              <button
                type="button"
                className="pc-tool-pill"
                onClick={() =>
                  onChangeSpotBrushSize(
                    spotBrushSize < 0.025 ? 0.035 : spotBrushSize < 0.05 ? 0.065 : 0.018,
                  )
                }
                title="切换笔刷粗细"
              >
                <span>
                  {spotBrushSize < 0.025 ? "细" : spotBrushSize < 0.05 ? "中" : "粗"}
                </span>
              </button>
              {repairs.length > 0 && (
                <button
                  type="button"
                  className="pc-tool-pill"
                  onClick={onUndoRepairStroke}
                  title="撤销上一笔祛痘"
                  aria-label="撤销上一笔祛痘"
                >
                  <Undo2 size={13} />
                </button>
              )}
            </>
          )}

          {faceRegions.length > 0 && (
            <button
              type="button"
              className={`pc-tool-pill ${showFaceBoxes ? "is-on" : ""}`}
              onClick={() => setShowFaceBoxes((v) => !v)}
              title="显示/隐藏人脸选框"
            >
              <UserCheck size={13} />
              <span>{selectedFaceIndex !== null ? `脸#${selectedFaceIndex + 1}` : `${faceRegions.length}脸`}</span>
            </button>
          )}
        </div>

        {/* Bottom-left: Split-wipe toggle & 1:1 ROI status */}
        <div className="pc-stage-corner pc-corner-bl" onPointerDown={(e) => e.stopPropagation()}>
          <button
            type="button"
            className={`pc-tool-pill ${splitCompareOpen ? "is-on" : ""}`}
            disabled={!splitBeforeUrl || spotHealActive}
            onClick={() => setSplitCompareOpen((v) => !v)}
            title="开启/关闭左右拉线分屏对比原图"
          >
            <MoveHorizontal size={13} />
            <span>分屏</span>
          </button>

          {roiOverlayStyle && (
            <span className="pc-roi-pill">1:1 原像素</span>
          )}
        </div>

        {/* Bottom-right: Dedicated PixCake-style hold-to-compare original button */}
        <div className="pc-stage-corner pc-corner-br" onPointerDown={(e) => e.stopPropagation()}>
          <button
            type="button"
            className={`pc-compare-hold-btn ${holdingBefore ? "is-holding" : ""}`}
            aria-label="按住对比原图"
            title="按住随时查看原图（2.5x 放大时同样可用）"
            onPointerDown={(ev) => {
              ev.stopPropagation();
              setHoldingBefore(true);
            }}
            onPointerUp={(ev) => {
              ev.stopPropagation();
              setHoldingBefore(false);
            }}
            onPointerLeave={() => setHoldingBefore(false)}
            onPointerCancel={() => setHoldingBefore(false)}
          >
            <Eye size={14} />
            <span>对比</span>
          </button>
        </div>

        {holdingBefore && (
          <div className="pc-before-badge">
            <Eye size={13} />
            <span>原图</span>
          </div>
        )}

        {(isRenderingRemote || isRenderingRoi) && (
          <div className="pc-rendering-pill">
            <Loader2 size={13} className="pc-spin" />
            <span>{isRenderingRoi ? "拉取 1:1 局部原像素…" : "电脑显卡精修中…"}</span>
          </div>
        )}

        {statusMessage && !isRenderingRemote && !isRenderingRoi && (
          <div className="pc-stage-toast" role="status">
            {statusMessage}
          </div>
        )}
      </div>
    </section>
  );
};
