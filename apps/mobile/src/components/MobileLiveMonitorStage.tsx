import { t } from "../i18n";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, Usb } from "lucide-react";
import { MobileWebglRenderer } from "../services/mobileWebgl";
import {
  buildSonyLiveFrameUrl,
  getSonyLiveFrameSeq,
  isSonyAndroidUsbSupported,
  type SonyUsbStatus,
} from "../services/sonyUsbCamera";
import {
  captureVideoFrameDataUrl,
  enumerateUvcCameras,
  openUvcCameraStream,
  renderSimulatedZve10Frame,
} from "../services/uvcCameraMonitor";
import type {
  MobileColorRecipe,
  MonitorAssistSettings,
  UvcCameraDevice,
} from "../types/mobile";

const SONY_USB_DEVICE_ID = "__sony_usb_ptp__";
const SIMULATED_DEVICE_ID = "__sim_sony_zve10__";

interface MobileLiveMonitorStageProps {
  recipe: MobileColorRecipe;
  activePresetLabel: string | null;
  assist: MonitorAssistSettings;
  sonyUsbStatus: SonyUsbStatus;
  sonyLocalHttpPort: number;
  sonyImportedCount: number;
  statusMessage?: string | null;
  captureSignal: number;
  onConnectSonyUsb: (options?: { forceReconnect?: boolean }) => void;
  onExitMonitor?: () => void;
  onCaptureFrame: (dataUrl: string, name: string) => void;
}

export const MobileLiveMonitorStage: React.FC<MobileLiveMonitorStageProps> = ({
  recipe,
  activePresetLabel,
  assist,
  sonyUsbStatus,
  sonyLocalHttpPort,
  sonyImportedCount,
  statusMessage,
  captureSignal,
  onConnectSonyUsb,
  onExitMonitor,
  onCaptureFrame,
}) => {
  const isAndroidNative = isSonyAndroidUsbSupported();

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sonyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const assistRef = useRef<MonitorAssistSettings>(assist);
  const sonyStatusRef = useRef<SonyUsbStatus>(sonyUsbStatus);
  const sonyPortRef = useRef<number>(sonyLocalHttpPort);
  const sonyFrameVersionRef = useRef<number>(0);
  const lastCaptureSignalRef = useRef<number>(captureSignal);
  const lastImportedCountRef = useRef<number>(sonyImportedCount);

  const [devices, setDevices] = useState<UvcCameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>(
    isAndroidNative ? SONY_USB_DEVICE_ID : SIMULATED_DEVICE_ID,
  );
  const [streamSpec, setStreamSpec] = useState<string>(t("monitor.wait"));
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

  const refreshDevices = useCallback(
    async (forceReconnect = false) => {
      setErrorText(null);
      if (isAndroidNative) {
        setSelectedDeviceId(SONY_USB_DEVICE_ID);
        onConnectSonyUsb({ forceReconnect });
        return;
      }
      const list = await enumerateUvcCameras();
      setDevices(list);
      const preferred = list.find((d) => d.isSonyCamera) ?? list.find((d) => d.isExternalUvc);
      if (preferred) {
        setSelectedDeviceId(preferred.deviceId);
      }
    },
    [isAndroidNative, onConnectSonyUsb],
  );

  // Brief shutter flash feedback whenever a physical/remote shot finishes auto-importing.
  useEffect(() => {
    if (sonyImportedCount > lastImportedCountRef.current) {
      setShutterFlash(true);
      const timer = window.setTimeout(() => setShutterFlash(false), 180);
      lastImportedCountRef.current = sonyImportedCount;
      return () => window.clearTimeout(timer);
    }
    lastImportedCountRef.current = sonyImportedCount;
  }, [sonyImportedCount]);

  useEffect(() => {
    if (!isAndroidNative) {
      refreshDevices(false).catch(() => {});
    }
    return () => {
      stopActiveStream();
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [isAndroidNative, refreshDevices, stopActiveStream]);

  // Single non-destructive connect trigger when USB mode is selected (never interrupts an ongoing handshake).
  useEffect(() => {
    let cancelled = false;
    stopActiveStream();
    setErrorText(null);

    if (selectedDeviceId === SONY_USB_DEVICE_ID) {
      const st = sonyStatusRef.current;
      if (
        isAndroidNative &&
        !st.pcRemoteActive &&
        st.state !== "connecting" &&
        st.state !== "awaiting_permission"
      ) {
        onConnectSonyUsb({ forceReconnect: false });
      }
      return;
    }

    if (selectedDeviceId === SIMULATED_DEVICE_ID) {
      setStreamSpec(t("monitor.live"));
      return;
    }

    openUvcCameraStream(selectedDeviceId)
      .then((opened) => {
        if (cancelled) {
          opened.stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = opened.stream;
        setStreamSpec(opened.label || t("monitor.external"));
        const video = videoRef.current;
        if (video) {
          video.srcObject = opened.stream;
          video.play().catch(() => {});
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorText(err instanceof Error ? err.message : t("monitor.unavailable"));
        setSelectedDeviceId(isAndroidNative ? SONY_USB_DEVICE_ID : SIMULATED_DEVICE_ID);
      });

    return () => {
      cancelled = true;
      stopActiveStream();
    };
  }, [selectedDeviceId, stopActiveStream, isAndroidNative, onConnectSonyUsb]);

  // Native USB live frame pull loop (Keep-Alive friendly, zero 204 busy-spin).
  useEffect(() => {
    if (selectedDeviceId !== SONY_USB_DEVICE_ID || !isAndroidNative) return;

    let cancelled = false;
    let lastFetchedSeq = -1;

    if (!sonyCanvasRef.current && typeof document !== "undefined") {
      const c = document.createElement("canvas");
      c.width = 1024;
      c.height = 680;
      sonyCanvasRef.current = c;
    }

    const pullLoop = async () => {
      while (!cancelled) {
        const port = sonyPortRef.current;
        const st = sonyStatusRef.current;
        const latestSeq = getSonyLiveFrameSeq();

        if (st.liveViewReady && port > 0 && latestSeq > 0 && latestSeq !== lastFetchedSeq) {
          try {
            const url = buildSonyLiveFrameUrl(port, latestSeq);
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
                      targetCanvas.getContext("2d")?.drawImage(bmp, 0, 0);
                      sonyFrameVersionRef.current += 1;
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
                          targetCanvas.getContext("2d")?.drawImage(img, 0, 0);
                          sonyFrameVersionRef.current += 1;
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
                  const curr = sonyStatusRef.current;
                  setStreamSpec(curr.model || t("camera.otg"));
                }
                lastFetchedSeq = latestSeq;
                continue;
              }
            }
            // Non-200 (e.g. 204 during reconnect): yield cleanly to prevent 0ms busy-spin.
            await new Promise((r) => window.setTimeout(r, 32));
          } catch {
            await new Promise((r) => window.setTimeout(r, 45));
          }
          continue;
        }
        await new Promise((r) => window.setTimeout(r, 10));
      }
    };

    void pullLoop();
    return () => {
      cancelled = true;
    };
  }, [selectedDeviceId, isAndroidNative]);

  useEffect(() => {
    if (selectedDeviceId !== SONY_USB_DEVICE_ID) return;
    if (!sonyUsbStatus.liveViewReady) {
      if (sonyUsbStatus.state === "need_pc_remote_menu") {
        setStreamSpec(t("monitor.remote"));
      } else if (sonyUsbStatus.state === "connecting") {
        setStreamSpec(t("monitor.connecting"));
      } else if (sonyUsbStatus.state === "awaiting_permission") {
        setStreamSpec(t("monitor.usb"));
      } else if (sonyUsbStatus.pcRemoteActive && !sonyUsbStatus.supportsLiveView) {
        setStreamSpec(t("monitor.auto", { model: sonyUsbStatus.model || t("monitor.ptp") }));
      } else if (sonyUsbStatus.pcRemoteActive) {
        setStreamSpec(sonyUsbStatus.model || t("monitor.waitFeed"));
      } else {
        setStreamSpec(t("camera.none"));
      }
    }
  }, [selectedDeviceId, sonyUsbStatus]);

  // Keep the latest camera texture while recipe and monitor overlays change.
  useEffect(() => {
    let rafId = 0;
    let lastSource: HTMLVideoElement | HTMLCanvasElement | null = null;
    let lastDrawnFrameVer = -1;
    let lastDrawnRecipe: MobileColorRecipe | null = null;
    let lastDrawnAssist: MonitorAssistSettings | null = null;
    const video = videoRef.current;
    const usesVideo = selectedDeviceId !== SONY_USB_DEVICE_ID && selectedDeviceId !== SIMULATED_DEVICE_ID;
    let videoFrameCallback: number | null = null;
    let presentedFrames: number | null = null;

    if (usesVideo && video && typeof video.requestVideoFrameCallback === "function") {
      const onFrame: VideoFrameRequestCallback = (_, metadata) => {
        presentedFrames = metadata.presentedFrames;
        videoFrameCallback = video.requestVideoFrameCallback(onFrame);
      };
      videoFrameCallback = video.requestVideoFrameCallback(onFrame);
    }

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
          lastSource = null;
        }
        let source: HTMLVideoElement | HTMLCanvasElement | null = null;
        let frameVersion = now;

        if (selectedDeviceId === SONY_USB_DEVICE_ID) {
          if (sonyStatusRef.current.liveViewReady && sonyCanvasRef.current && sonyFrameVersionRef.current > 0) {
            source = sonyCanvasRef.current;
            frameVersion = sonyFrameVersionRef.current;
          }
        } else if (selectedDeviceId === SIMULATED_DEVICE_ID) {
          const sim = simCanvasRef.current;
          if (sim) {
            renderSimulatedZve10Frame(sim, now);
            source = sim;
          }
        } else if (video && video.readyState >= 2 && video.videoWidth > 0) {
          source = video;
          const quality = presentedFrames === null ? video.getVideoPlaybackQuality?.() : undefined;
          frameVersion = presentedFrames ?? (
            quality?.totalVideoFrames ? quality.totalVideoFrames - quality.droppedVideoFrames : video.currentTime
          );
        }

        if (source) {
          const width = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
          const height = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
          const resized = canvas.width !== width || canvas.height !== height;
          const newFrame = resized || source !== lastSource || frameVersion !== lastDrawnFrameVer;
          if (resized) {
            canvas.width = width;
            canvas.height = height;
          }
          if (newFrame) {
            rendererRef.current.setSource(source);
            lastDrawnFrameVer = frameVersion;
          }
          const currentRecipe = recipeRef.current;
          const currentAssist = assistRef.current;
          if (newFrame || currentRecipe !== lastDrawnRecipe || currentAssist !== lastDrawnAssist) {
            rendererRef.current.render(currentRecipe, {
              focusPeaking: currentAssist.focusPeaking,
              zebra: currentAssist.zebra,
            });
            lastDrawnRecipe = currentRecipe;
            lastDrawnAssist = currentAssist;
          }
        }
        lastSource = source;
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      if (videoFrameCallback !== null) video?.cancelVideoFrameCallback?.(videoFrameCallback);
    };
  }, [selectedDeviceId]);

  useEffect(() => {
    if (captureSignal === lastCaptureSignalRef.current) return;
    lastCaptureSignalRef.current = captureSignal;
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
      onCaptureFrame(dataUrl, `SHOT_${stamp}.jpg`);
      setShutterFlash(true);
      window.setTimeout(() => setShutterFlash(false), 180);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : t("monitor.failed"));
    }
  }, [captureSignal, selectedDeviceId, onCaptureFrame]);

  const isSonyUsbSelected = selectedDeviceId === SONY_USB_DEVICE_ID;
  const isNoLiveViewConnected =
    isSonyUsbSelected &&
    sonyUsbStatus.pcRemoteActive &&
    !sonyUsbStatus.supportsLiveView;
  const showSonySetupOverlay = isSonyUsbSelected && !sonyUsbStatus.liveViewReady;

  return (
    <section className="pc-stage pc-stage-immersive pc-monitor-stage" aria-label={t("monitor.title")}>
      <video ref={videoRef} playsInline muted autoPlay className="pc-hidden-input" />

      <div className="pc-canvas-frame pc-monitor-frame">
        <canvas
          ref={canvasRef}
          className={`pc-stage-media ${assist.mirror ? "is-mirrored" : ""}`}
        />

        {showSonySetupOverlay && (
          <div className="pc-usb-setup-overlay">
            <div className="pc-usb-setup-card">
              <div className="pc-usb-setup-head">
                <Usb size={17} />
                <strong>
                  {isNoLiveViewConnected
                    ? t("monitor.connected", { model: sonyUsbStatus.model || t("camera.otg") })
                    : sonyUsbStatus.state === "need_pc_remote_menu"
                      ? t("monitor.enable")
                      : sonyUsbStatus.state === "awaiting_permission"
                        ? t("monitor.allow")
                        : sonyUsbStatus.state === "connecting"
                          ? t("monitor.connectCamera")
                          : sonyUsbStatus.pcRemoteActive
                            ? t("monitor.waitLive")
                            : t("monitor.connect")}
                </strong>
              </div>

              {(sonyUsbStatus.hintMessage || sonyUsbStatus.lastError) && (
                <p className="pc-usb-setup-status">
                  {sonyUsbStatus.lastError || sonyUsbStatus.hintMessage}
                </p>
              )}

              {isNoLiveViewConnected ? (
                <ol className="pc-usb-steps">
                  <li>
                    {t("monitor.shutter")}</li>
                  <li>
                    {t("monitor.noLive")}</li>
                </ol>
              ) : sonyUsbStatus.menuSetupTip ? (
                <ol className="pc-usb-steps">
                  <li>{sonyUsbStatus.menuSetupTip}</li>
                  <li>{t("monitor.troubleshoot")}</li>
                </ol>
              ) : (
                <ol className="pc-usb-steps">
                  <li>
                    {t("monitor.setup")}</li>
                  <li>
                    {t("monitor.other")}</li>
                </ol>
              )}

              <div className="pc-usb-setup-actions">
                {isNoLiveViewConnected && onExitMonitor ? (
                  <button
                    type="button"
                    className="pc-btn pc-btn-yellow pc-btn-sm"
                    onClick={onExitMonitor}
                  >
                    <span>{t("monitor.back")}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="pc-btn pc-btn-yellow pc-btn-sm"
                    onClick={() => onConnectSonyUsb({ forceReconnect: true })}
                  >
                    <span>{t("monitor.retry")}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="pc-btn pc-btn-secondary pc-btn-sm"
                  onClick={() => setSelectedDeviceId(SIMULATED_DEVICE_ID)}
                >
                  <span>{t("monitor.preview")}</span>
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

        {statusMessage && (
          <div className="pc-stage-toast" role="status">
            {statusMessage}
          </div>
        )}

        <div className="pc-monitor-badge">
          <span>{streamSpec}</span>
          {activePresetLabel && <span>· {activePresetLabel}</span>}
          {sonyImportedCount > 0 && <span>{t("monitor.count", { count: sonyImportedCount })}</span>}
        </div>

        <div className="pc-monitor-float-right">
          {!isAndroidNative && devices.some((d) => d.isSonyCamera || d.isExternalUvc) && (
            <select
              aria-label={t("monitor.choose")}
              className="pc-monitor-pill-select"
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
            >
              <option value={SONY_USB_DEVICE_ID}>{t("camera.otg")}</option>
              {devices
                .filter((d) => d.isSonyCamera || d.isExternalUvc)
                .map((dev) => (
                  <option key={dev.deviceId} value={dev.deviceId}>
                    {dev.label}
                  </option>
                ))}
              <option value={SIMULATED_DEVICE_ID}>{t("monitor.preview")}</option>
            </select>
          )}
          <button
            type="button"
            className="pc-compare-icon-btn"
            onClick={() => void refreshDevices(true)}
            aria-label={t("monitor.reconnect")}
            title={t("monitor.reconnect")}
          >
            <RefreshCw size={14} />
          </button>
        </div>
      </div>

      {(errorText || (isSonyUsbSelected && sonyUsbStatus.lastError && !showSonySetupOverlay)) && (
        <div className="pc-monitor-error">{errorText || sonyUsbStatus.lastError}</div>
      )}
    </section>
  );
};
