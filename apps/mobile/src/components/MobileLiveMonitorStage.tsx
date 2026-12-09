import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Aperture,
  Camera,
  FlipHorizontal2,
  Grid3X3,
  HelpCircle,
  RefreshCw,
  ScanEye,
  Sun,
  Usb,
  X,
} from "lucide-react";
import {
  computeCanvasHistogramRgb,
  MobileWebglRenderer,
} from "../services/mobileWebgl";
import {
  buildSonyLiveFrameUrl,
  isSonyAndroidUsbSupported,
  type SonyUsbStatus,
} from "../services/sonyUsbCamera";
import {
  captureVideoFrameDataUrl,
  enumerateUvcCameras,
  openUvcCameraStream,
  renderSimulatedZve10Frame,
} from "../services/uvcCameraMonitor";
import {
  createDefaultMonitorAssist,
  type MobileColorRecipe,
  type MobileHistogramRgb,
  type MonitorAssistSettings,
  type UvcCameraDevice,
} from "../types/mobile";

const SONY_USB_DEVICE_ID = "__sony_usb_ptp__";
const SIMULATED_DEVICE_ID = "__sim_sony_zve10__";

interface MobileLiveMonitorStageProps {
  recipe: MobileColorRecipe;
  activePresetLabel: string | null;
  sonyUsbStatus: SonyUsbStatus;
  sonyLocalHttpPort: number;
  sonyImportedCount: number;
  onConnectSonyUsb: () => void;
  onTriggerSonyShutter: () => void;
  onCaptureFrame: (dataUrl: string, name: string) => void;
  onExitMonitor: () => void;
}

function buildHistogramPath(bins: number[], width: number, height: number): string {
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

export const MobileLiveMonitorStage: React.FC<MobileLiveMonitorStageProps> = ({
  recipe,
  activePresetLabel,
  sonyUsbStatus,
  sonyLocalHttpPort,
  sonyImportedCount,
  onConnectSonyUsb,
  onTriggerSonyShutter,
  onCaptureFrame,
  onExitMonitor,
}) => {
  const isAndroidNative = isSonyAndroidUsbSupported();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sonyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const assistRef = useRef<MonitorAssistSettings>(createDefaultMonitorAssist());
  const sonyStatusRef = useRef<SonyUsbStatus>(sonyUsbStatus);
  const sonyPortRef = useRef<number>(sonyLocalHttpPort);

  const [devices, setDevices] = useState<UvcCameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>(
    isAndroidNative ? SONY_USB_DEVICE_ID : SIMULATED_DEVICE_ID,
  );
  const [streamSpec, setStreamSpec] = useState<string>("等待连接索尼相机…");
  const [assist, setAssist] = useState<MonitorAssistSettings>(() => createDefaultMonitorAssist());
  const [histogram, setHistogram] = useState<MobileHistogramRgb | null>(null);
  const [showGuide, setShowGuide] = useState(false);
  const [shutterFlash, setShutterFlash] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  recipeRef.current = recipe;
  assistRef.current = assist;
  sonyStatusRef.current = sonyUsbStatus;
  sonyPortRef.current = sonyLocalHttpPort;

  const stopActiveStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshDevices = useCallback(async () => {
    setErrorText(null);
    if (isAndroidNative) {
      onConnectSonyUsb();
    }
    const list = await enumerateUvcCameras();
    setDevices(list);
    if (!isAndroidNative) {
      const preferred = list.find((d) => d.isSonyCamera) ?? list.find((d) => d.isExternalUvc);
      if (preferred) {
        setSelectedDeviceId(preferred.deviceId);
      }
    }
  }, [isAndroidNative, onConnectSonyUsb]);

  useEffect(() => {
    refreshDevices().catch(() => {
      // Fallback gracefully when media devices are unavailable.
    });
    return () => {
      stopActiveStream();
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [refreshDevices, stopActiveStream]);

  // Connect selected USB/UVC source or Sony Native PTP session.
  useEffect(() => {
    let cancelled = false;
    stopActiveStream();
    setErrorText(null);

    if (selectedDeviceId === SONY_USB_DEVICE_ID) {
      if (isAndroidNative) {
        onConnectSonyUsb();
      }
      return;
    }

    if (selectedDeviceId === SIMULATED_DEVICE_ID) {
      setStreamSpec("模拟 ZV-E10 · 1280×720 · 60fps");
      return;
    }

    openUvcCameraStream(selectedDeviceId)
      .then((opened) => {
        if (cancelled) {
          opened.stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = opened.stream;
        setStreamSpec(`${opened.width}×${opened.height} · ${opened.fps}fps`);
        const video = videoRef.current;
        if (video) {
          video.srcObject = opened.stream;
          video.play().catch(() => {});
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorText(err instanceof Error ? err.message : "无法打开选中的相机/UVC 视频流");
        setSelectedDeviceId(isAndroidNative ? SONY_USB_DEVICE_ID : SIMULATED_DEVICE_ID);
      });

    return () => {
      cancelled = true;
      stopActiveStream();
    };
  }, [selectedDeviceId, stopActiveStream, isAndroidNative, onConnectSonyUsb]);

  // Backpressure-controlled binary JPEG pull loop from Android localhost Sony PTP HTTP server.
  useEffect(() => {
    if (selectedDeviceId !== SONY_USB_DEVICE_ID || !isAndroidNative) return;

    let cancelled = false;
    let inFlight = false;
    let lastFetchedSeq = -1;

    if (!sonyCanvasRef.current && typeof document !== "undefined") {
      const c = document.createElement("canvas");
      c.width = 1024;
      c.height = 680;
      sonyCanvasRef.current = c;
    }

    const pullLoop = async () => {
      while (!cancelled) {
        const st = sonyStatusRef.current;
        const port = sonyPortRef.current;
        if (st.liveViewReady && port > 0 && st.frameSeq !== lastFetchedSeq && !inFlight) {
          inFlight = true;
          const targetSeq = st.frameSeq;
          try {
            const url = buildSonyLiveFrameUrl(port, targetSeq);
            const res = await fetch(url, { cache: "no-store" });
            if (res.status === 200) {
              const blob = await res.blob();
              if (!cancelled && blob.size > 0) {
                const targetCanvas = sonyCanvasRef.current;
                if (targetCanvas) {
                  if (typeof createImageBitmap === "function") {
                    const bmp = await createImageBitmap(blob);
                    if (!cancelled) {
                      if (targetCanvas.width !== bmp.width || targetCanvas.height !== bmp.height) {
                        targetCanvas.width = bmp.width;
                        targetCanvas.height = bmp.height;
                      }
                      const ctx = targetCanvas.getContext("2d");
                      ctx?.drawImage(bmp, 0, 0);
                      setStreamSpec(
                        `${st.model || "Sony"} PC 遥控 · ${bmp.width}×${bmp.height} · ${Math.max(1, st.fps)}fps`,
                      );
                    }
                    bmp.close();
                  } else {
                    const objUrl = URL.createObjectURL(blob);
                    await new Promise<void>((resolve) => {
                      const img = new Image();
                      img.onload = () => {
                        if (!cancelled) {
                          if (
                            targetCanvas.width !== img.naturalWidth ||
                            targetCanvas.height !== img.naturalHeight
                          ) {
                            targetCanvas.width = img.naturalWidth;
                            targetCanvas.height = img.naturalHeight;
                          }
                          const ctx = targetCanvas.getContext("2d");
                          ctx?.drawImage(img, 0, 0);
                          setStreamSpec(
                            `${st.model || "Sony"} PC 遥控 · ${img.naturalWidth}×${img.naturalHeight} · ${Math.max(1, st.fps)}fps`,
                          );
                        }
                        URL.revokeObjectURL(objUrl);
                        resolve();
                      };
                      img.onerror = () => {
                        URL.revokeObjectURL(objUrl);
                        resolve();
                      };
                      img.src = objUrl;
                    });
                  }
                }
                lastFetchedSeq = targetSeq;
              }
            }
          } catch {
            // Transient loopback fetch interruption; retry on next tick.
          } finally {
            inFlight = false;
          }
        }
        await new Promise((r) => window.setTimeout(r, 24));
      }
    };

    void pullLoop();
    return () => {
      cancelled = true;
    };
  }, [selectedDeviceId, isAndroidNative]);

  // Update telemetry spec badge when Sony USB status changes before frames start flowing.
  useEffect(() => {
    if (selectedDeviceId !== SONY_USB_DEVICE_ID) return;
    if (!sonyUsbStatus.liveViewReady) {
      if (sonyUsbStatus.state === "need_pc_remote_menu") {
        setStreamSpec(`${sonyUsbStatus.model || "Sony"} · 需开启 PC 遥控`);
      } else if (sonyUsbStatus.state === "connecting") {
        setStreamSpec(`正在握手 ${sonyUsbStatus.model || "Sony 相机"}…`);
      } else if (sonyUsbStatus.state === "awaiting_permission") {
        setStreamSpec("等待授予 USB 相机权限…");
      } else if (sonyUsbStatus.pcRemoteActive) {
        setStreamSpec(`${sonyUsbStatus.model || "Sony"} · 等待取景画面…`);
      } else {
        setStreamSpec("Sony USB PC 遥控 · 未连接");
      }
    }
  }, [selectedDeviceId, sonyUsbStatus]);

  // 60fps WebGL2 live rendering loop (applies active color recipe + focus peaking + zebra).
  useEffect(() => {
    let rafId = 0;
    let frameCount = 0;

    if (!simCanvasRef.current && typeof document !== "undefined") {
      const sim = document.createElement("canvas");
      sim.width = 1280;
      sim.height = 720;
      simCanvasRef.current = sim;
    }

    const tick = (now: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        if (!rendererRef.current) {
          rendererRef.current = new MobileWebglRenderer(canvas);
        }
        let source: HTMLVideoElement | HTMLCanvasElement | null = null;
        let srcW = 1280;
        let srcH = 720;

        if (selectedDeviceId === SONY_USB_DEVICE_ID) {
          if (sonyStatusRef.current.liveViewReady && sonyCanvasRef.current) {
            source = sonyCanvasRef.current;
            srcW = sonyCanvasRef.current.width;
            srcH = sonyCanvasRef.current.height;
          }
        } else if (selectedDeviceId === SIMULATED_DEVICE_ID) {
          const sim = simCanvasRef.current;
          if (sim) {
            renderSimulatedZve10Frame(sim, now);
            source = sim;
            srcW = sim.width;
            srcH = sim.height;
          }
        } else {
          const video = videoRef.current;
          if (video && video.readyState >= 2 && video.videoWidth > 0) {
            source = video;
            srcW = video.videoWidth;
            srcH = video.videoHeight;
          }
        }

        if (source) {
          if (canvas.width !== srcW || canvas.height !== srcH) {
            canvas.width = srcW;
            canvas.height = srcH;
          }
          rendererRef.current.setSource(source);
          rendererRef.current.render(recipeRef.current, {
            focusPeaking: assistRef.current.focusPeaking,
            zebra: assistRef.current.zebra,
          });
          frameCount += 1;
          if (frameCount % 12 === 0) {
            const hist = computeCanvasHistogramRgb(canvas);
            if (hist) setHistogram(hist);
          }
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [selectedDeviceId]);

  const handleCapture = () => {
    const source =
      selectedDeviceId === SONY_USB_DEVICE_ID
        ? sonyCanvasRef.current
        : selectedDeviceId === SIMULATED_DEVICE_ID
          ? simCanvasRef.current
          : videoRef.current;
    if (!source) return;
    try {
      const { dataUrl } = captureVideoFrameDataUrl(source);
      const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "");
      const prefix = selectedDeviceId === SIMULATED_DEVICE_ID ? "ZVE10_Sim" : "ZVE10_Live";
      onCaptureFrame(dataUrl, `${prefix}_${stamp}.jpg`);
      setShutterFlash(true);
      window.setTimeout(() => setShutterFlash(false), 180);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : "定格抓拍失败");
    }
  };

  const handleRemoteCameraShutter = () => {
    setShutterFlash(true);
    window.setTimeout(() => setShutterFlash(false), 200);
    onTriggerSonyShutter();
  };

  const toggleAssist = (key: keyof MonitorAssistSettings) => {
    setAssist((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const isSonyUsbSelected = selectedDeviceId === SONY_USB_DEVICE_ID;
  const showSonySetupOverlay = isSonyUsbSelected && !sonyUsbStatus.liveViewReady;

  return (
    <section className="pc-stage pc-monitor-stage" aria-label="相机实时取景监视器">
      <video ref={videoRef} playsInline muted autoPlay className="pc-hidden-input" />

      {/* Top Live Monitor Telemetry Bar */}
      <div className="pc-monitor-topbar">
        <div className="pc-monitor-source">
          <span
            className={`pc-live-dot ${isSonyUsbSelected && !sonyUsbStatus.liveViewReady ? "is-standby" : ""}`}
          />
          <select
            aria-label="选择相机或 UVC 视频源"
            className="pc-monitor-select"
            value={selectedDeviceId}
            onChange={(e) => setSelectedDeviceId(e.target.value)}
          >
            <option value={SONY_USB_DEVICE_ID}>
              [Sony USB] {sonyUsbStatus.model || "ZV-E10 / Alpha"}（PC 遥控 · 拍照+取景）
            </option>
            {devices.map((dev) => (
              <option key={dev.deviceId} value={dev.deviceId}>
                {dev.isSonyCamera
                  ? "[Sony UVC] "
                  : dev.isExternalUvc
                    ? "[外接采集卡] "
                    : "[手机镜头] "}
                {dev.label}
              </option>
            ))}
            <option value={SIMULATED_DEVICE_ID}>模拟索尼 ZV-E10 测试信号</option>
          </select>
          <button
            type="button"
            className="pc-icon-btn pc-icon-sm"
            onClick={() => refreshDevices()}
            title="重新扫描 USB 相机"
            aria-label="重新扫描相机"
          >
            <RefreshCw size={14} />
          </button>
        </div>

        <div className="pc-monitor-right">
          {histogram && (
            <div className="pc-mini-histogram" aria-label="实时 RGB 直方图">
              <svg viewBox="0 0 96 30" preserveAspectRatio="none">
                <polyline
                  fill="none"
                  stroke="rgba(248, 113, 113, 0.8)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.r, 96, 30)}
                />
                <polyline
                  fill="none"
                  stroke="rgba(74, 222, 128, 0.8)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.g, 96, 30)}
                />
                <polyline
                  fill="none"
                  stroke="rgba(96, 165, 250, 0.85)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.b, 96, 30)}
                />
              </svg>
            </div>
          )}
          <button
            type="button"
            className="pc-icon-btn pc-icon-sm"
            onClick={onExitMonitor}
            title="退出相机取景"
            aria-label="退出相机取景"
          >
            <X size={16} />
          </button>
        </div>
      </div>

      {/* Live WebGL2 Canvas Viewport */}
      <div className="pc-canvas-frame pc-monitor-frame">
        <canvas
          ref={canvasRef}
          className={`pc-stage-media ${assist.mirror ? "is-mirrored" : ""}`}
        />

        {showSonySetupOverlay && (
          <div className="pc-usb-setup-overlay">
            <div className="pc-usb-setup-card">
              <div className="pc-usb-setup-head">
                <Usb size={20} />
                <strong>
                  {sonyUsbStatus.state === "need_pc_remote_menu"
                    ? `已识别到 ${sonyUsbStatus.model || "索尼相机"}，请开启 PC 遥控`
                    : sonyUsbStatus.state === "awaiting_permission"
                      ? "请在系统弹窗中允许访问 USB 相机"
                      : sonyUsbStatus.state === "connecting"
                        ? `正在握手 ${sonyUsbStatus.model || "索尼相机"}…`
                        : "索尼 ZV-E10 拍照档单线联机（PC 遥控）"}
                </strong>
              </div>

              {(sonyUsbStatus.hintMessage || sonyUsbStatus.lastError) && (
                <p className="pc-usb-setup-status">
                  {sonyUsbStatus.lastError || sonyUsbStatus.hintMessage}
                </p>
              )}

              <ol className="pc-usb-steps">
                <li>
                  <strong>相机保持正常「拍照档」不变</strong>（无需切视频档、不影响快门与追焦）
                </li>
                <li>
                  进入相机 <code>MENU</code> → <strong>网络</strong> → 开启{" "}
                  <strong>「PC 遥控功能」</strong>，并将静态影像保存目的地设为{" "}
                  <strong>「电脑 + 拍摄装置」</strong>
                </li>
                <li>
                  开启手机系统 <strong>OTG</strong>，用支持传输数据的双头 Type-C 线直连相机
                </li>
              </ol>

              <div className="pc-usb-setup-actions">
                <button
                  type="button"
                  className="pc-btn pc-btn-primary"
                  onClick={onConnectSonyUsb}
                >
                  <Usb size={15} />
                  <span>扫描并连接 USB 相机</span>
                </button>
                <button
                  type="button"
                  className="pc-btn pc-btn-secondary pc-btn-sm"
                  onClick={() => setSelectedDeviceId(SIMULATED_DEVICE_ID)}
                >
                  <span>先看模拟取景</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {assist.grid && !showSonySetupOverlay && (
          <div className="pc-grid-overlay" aria-hidden="true">
            <span className="pc-grid-v pc-grid-v1" />
            <span className="pc-grid-v pc-grid-v2" />
            <span className="pc-grid-h pc-grid-h1" />
            <span className="pc-grid-h pc-grid-h2" />
          </div>
        )}

        {shutterFlash && <div className="pc-shutter-flash" aria-hidden="true" />}

        <div className="pc-monitor-badge">
          <span>{streamSpec}</span>
          {activePresetLabel && <span>· {activePresetLabel}</span>}
          {sonyImportedCount > 0 && <span>· 已进片 {sonyImportedCount} 张</span>}
        </div>
      </div>

      {(errorText || (isSonyUsbSelected && sonyUsbStatus.lastError && !showSonySetupOverlay)) && (
        <div className="pc-monitor-error">{errorText || sonyUsbStatus.lastError}</div>
      )}

      {showGuide && (
        <div className="pc-zve10-guide">
          <strong>索尼 ZV-E10 拍照档联机指南（PC 遥控）：</strong>
          <span>
            ① 保持拍照档：MENU → 网络 →【PC 遥控功能】设为【开】，保存目的地选【电脑+拍摄装置】。
          </span>
          <span>
            ② 插上双头 C 线并允许 USB 权限：大屏实时取景的同时，直接按机身快门拍 RAW/JPG 1 秒自动进片。
          </span>
        </div>
      )}

      {/* Assist Controls + Remote Camera Shutter / Freeze Capture */}
      <div className="pc-monitor-controls">
        <div className="pc-assist-group">
          <button
            type="button"
            className={`pc-assist-chip ${assist.focusPeaking ? "is-on" : ""}`}
            onClick={() => toggleAssist("focusPeaking")}
          >
            <ScanEye size={13} />
            <span>峰值对焦</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.zebra ? "is-on" : ""}`}
            onClick={() => toggleAssist("zebra")}
          >
            <Sun size={13} />
            <span>斑马纹</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.grid ? "is-on" : ""}`}
            onClick={() => toggleAssist("grid")}
          >
            <Grid3X3 size={13} />
            <span>九宫格</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.mirror ? "is-on" : ""}`}
            onClick={() => toggleAssist("mirror")}
          >
            <FlipHorizontal2 size={13} />
            <span>镜像</span>
          </button>
        </div>

        <div className="pc-monitor-actions">
          {isSonyUsbSelected && sonyUsbStatus.pcRemoteActive ? (
            <>
              <button
                type="button"
                className="pc-shutter-btn"
                onClick={handleRemoteCameraShutter}
                title="触发索尼相机对焦并拍原片自动导入本项目（也可直接按相机机身快门）"
              >
                <Aperture size={16} />
                <span>遥控快门</span>
              </button>
              <button
                type="button"
                className="pc-icon-btn pc-icon-sm"
                onClick={handleCapture}
                title="截取当前取景画面"
                aria-label="截取当前取景画面"
              >
                <Camera size={15} />
              </button>
            </>
          ) : (
            <button
              type="button"
              className="pc-shutter-btn"
              onClick={handleCapture}
              disabled={showSonySetupOverlay}
              title="定格抓拍当前画面并加入胶片条"
            >
              <Camera size={16} />
              <span>定格抓拍</span>
            </button>
          )}
          <button
            type="button"
            className={`pc-icon-btn pc-icon-sm ${showGuide ? "is-connected" : ""}`}
            onClick={() => setShowGuide((v) => !v)}
            title="ZV-E10 拍照档联机说明"
            aria-label="ZV-E10 拍照档联机说明"
          >
            <HelpCircle size={15} />
          </button>
        </div>
      </div>
    </section>
  );
};
