import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Cpu,
  Eraser,
  Eye,
  FolderOpen,
  ImagePlus,
  Loader2,
  Server,
  Sparkles,
  Undo2,
  UserCheck,
  WifiOff,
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

  const [imageReadySeq, setImageReadySeq] = useState(0);
  const [holdingBefore, setHoldingBefore] = useState(false);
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

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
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
    } else {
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
          <div className="pc-empty-badge">
            <Sparkles size={14} />
            <span>端侧 WebGL2 离线 + 家庭 PC 私有算力</span>
          </div>
          <h1>Portrait Craft Mobile</h1>
          <p>
            断网即可在手机端 60fps 实时调色与导出；连回家里电脑即可调用独立显卡跑全套人像 AI 精修，原片永不上传第三方云端。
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

  return (
    <section className="pc-stage" aria-label="暗房预览画布">
      <div className="pc-stage-hud">
        <button
          type="button"
          className={`pc-compute-pill ${computeSource === "home_rig" ? "is-remote" : "is-local"}`}
          onClick={onOpenHomeRigSheet}
        >
          {computeSource === "home_rig" ? (
            <>
              <Server size={13} />
              <span>
                家庭算力 · {homeRig.nodeInfo?.gpu_name ?? "已连接"}
                {homeRig.latencyMs ? ` · ${homeRig.latencyMs}ms` : ""}
              </span>
            </>
          ) : (
            <>
              {homeRig.connected ? <Cpu size={13} /> : <WifiOff size={13} />}
              <span>端侧 WebGL2 · 60fps 离线</span>
            </>
          )}
        </button>

        {activeHistogram && (
          <div className="pc-mini-histogram" aria-label="RGB 直方图">
            <svg viewBox="0 0 96 30" preserveAspectRatio="none">
              <rect x="54" y="0" width="26" height="30" fill="rgba(251, 191, 36, 0.12)" />
              <polyline
                fill="none"
                stroke="rgba(248, 113, 113, 0.78)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.r, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(74, 222, 128, 0.78)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.g, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(96, 165, 250, 0.82)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.b, 96, 30)}
              />
            </svg>
          </div>
        )}
      </div>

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

        <div
          className="pc-stage-tools"
          onPointerDown={(e) => e.stopPropagation()}
        >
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
            <span>{zoom > 1.05 ? `${zoom.toFixed(1)}x` : "2.5x细节"}</span>
          </button>

          <button
            type="button"
            className={`pc-tool-pill ${spotHealActive ? "is-on" : ""}`}
            onClick={onToggleSpotHeal}
            title="开启手指点涂祛痘/消除杂物"
          >
            <Eraser size={13} />
            <span>点涂祛痘{repairs.length > 0 ? `(${repairs.length})` : ""}</span>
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
                  {spotBrushSize < 0.025 ? "细笔" : spotBrushSize < 0.05 ? "中笔" : "粗笔"}
                </span>
              </button>
              {repairs.length > 0 && (
                <button
                  type="button"
                  className="pc-tool-pill"
                  onClick={onUndoRepairStroke}
                  title="撤销上一笔祛痘"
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

        {holdingBefore && (
          <div className="pc-before-badge">
            <Eye size={13} />
            <span>原图对比中</span>
          </div>
        )}

        {roiOverlayStyle && (
          <div className="pc-roi-badge">
            <span>1:1 原片细节</span>
          </div>
        )}

        {(isRenderingRemote || isRenderingRoi) && (
          <div className="pc-rendering-pill">
            <Loader2 size={14} className="pc-spin" />
            <span>{isRenderingRoi ? "拉取 1:1 局部原像素…" : "家庭电脑 AI 精修渲染中…"}</span>
          </div>
        )}
      </div>

      <div className="pc-stage-caption">
        <div className="pc-file-meta">
          {photo.isRaw && <span className="pc-raw-badge">RAW</span>}
          <span className="pc-file-chip" title={photo.remotePath ?? photo.name}>
            {photo.isRaw && photo.rawExif ? formatRawExifBadge(photo.rawExif) : photo.name}
          </span>
        </div>
        <span className="pc-hint-text">
          {statusMessage || (spotHealActive ? "在痘印/杂物上点涂即可修复" : "双指放大看毛孔 · 长按比原图")}
        </span>
      </div>
    </section>
  );
};
