/** USB UVC camera discovery (Sony ZV-E10 / HDMI capture cards) & live monitor helpers. */

import type { UvcCameraDevice } from "../types/mobile";

const SONY_CAMERA_RE = /zv-?e10|sony|alpha|ilce|imaging/i;
const EXTERNAL_UVC_RE =
  /usb|uvc|hdmi|capture|cam\s*link|elgato|ms2109|ms2130|zv-?e10|sony|canon|nikon|fuji/i;

export function classifyVideoDevice(
  device: Pick<MediaDeviceInfo, "deviceId" | "label">,
  index: number,
): UvcCameraDevice {
  const rawLabel = (device.label || "").trim();
  const label = rawLabel || `视频输入设备 #${index + 1}`;
  const isSonyCamera = SONY_CAMERA_RE.test(rawLabel);
  const isExternalUvc = isSonyCamera || EXTERNAL_UVC_RE.test(rawLabel);
  return {
    deviceId: device.deviceId,
    label,
    isExternalUvc,
    isSonyCamera,
  };
}

/** Rank Sony cameras first, then generic USB/HDMI UVC capture devices, then built-in cameras. */
export function sortUvcDevicesFirst(devices: UvcCameraDevice[]): UvcCameraDevice[] {
  return [...devices].sort((a, b) => {
    const score = (item: UvcCameraDevice) =>
      (item.isSonyCamera ? 2 : 0) + (item.isExternalUvc ? 1 : 0);
    const diff = score(b) - score(a);
    if (diff !== 0) return diff;
    return a.label.localeCompare(b.label);
  });
}

/** Enumerate available video inputs, prioritizing Sony ZV-E10 and USB UVC capture cards. */
export async function enumerateUvcCameras(): Promise<UvcCameraDevice[]> {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }

  // Request a transient stream once so browsers reveal full USB device labels (e.g. "ZV-E10").
  if (navigator.mediaDevices.getUserMedia) {
    try {
      const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      probe.getTracks().forEach((track) => track.stop());
    } catch {
      // Permission denied or no physical camera attached; fall through to whatever labels exist.
    }
  }

  const all = await navigator.mediaDevices.enumerateDevices();
  const videos = all
    .filter((item) => item.kind === "videoinput")
    .map((item, idx) => classifyVideoDevice(item, idx));
  return sortUvcDevicesFirst(videos);
}

export interface OpenedUvcStream {
  stream: MediaStream;
  width: number;
  height: number;
  fps: number;
  label: string;
}

/** Open a UVC / camera stream preferring 1080p60 while gracefully negotiating down (e.g. ZV-E10 720p30). */
export async function openUvcCameraStream(deviceId?: string): Promise<OpenedUvcStream> {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
    throw new Error("当前运行环境不支持摄像头 / UVC 视频流接口。");
  }

  const videoConstraints: MediaTrackConstraints = {
    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 60 },
  };

  const stream = await navigator.mediaDevices.getUserMedia({
    video: videoConstraints,
    audio: false,
  });
  const track = stream.getVideoTracks()[0];
  const settings = track?.getSettings?.() ?? {};
  return {
    stream,
    width: settings.width ?? 1280,
    height: settings.height ?? 720,
    fps: Math.round(settings.frameRate ?? 30),
    label: track?.label || "UVC Camera",
  };
}

/** Capture one full-quality JPEG still frame from the live monitor source into the filmstrip. */
export function captureVideoFrameDataUrl(
  source: HTMLVideoElement | HTMLCanvasElement,
): { dataUrl: string; width: number; height: number } {
  const width =
    "videoWidth" in source ? source.videoWidth || 1280 : source.width || 1280;
  const height =
    "videoHeight" in source ? source.videoHeight || 720 : source.height || 720;

  const offscreen = document.createElement("canvas");
  offscreen.width = Math.max(1, width);
  offscreen.height = Math.max(1, height);
  const ctx = offscreen.getContext("2d");
  if (!ctx) {
    throw new Error("无法创建离屏画布以定格抓拍画面。");
  }
  ctx.drawImage(source, 0, 0, offscreen.width, offscreen.height);
  return {
    dataUrl: offscreen.toDataURL("image/jpeg", 0.94),
    width: offscreen.width,
    height: offscreen.height,
  };
}

/**
 * Draw an animated Sony ZV-E10 portrait test signal when no physical camera is plugged in.
 * Includes crisp focus target lines (for focus peaking) and a 98% specular patch (for zebra).
 */
export function renderSimulatedZve10Frame(canvas: HTMLCanvasElement, tickMs: number): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const phase = tickMs * 0.0014;
  const driftX = Math.sin(phase) * (w * 0.018);
  const driftY = Math.cos(phase * 0.7) * (h * 0.012);

  // Studio dark teal backdrop.
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, "#1d2d3e");
  bg.addColorStop(0.55, "#151d28");
  bg.addColorStop(1, "#0d1118");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Moving studio softbox rim light (reaches >95% luma near center to exercise Zebra).
  const keyX = w * 0.24 + driftX * 1.4;
  const keyY = h * 0.22 + driftY;
  const softbox = ctx.createRadialGradient(keyX, keyY, 8, keyX, keyY, Math.min(w, h) * 0.22);
  softbox.addColorStop(0, "#ffffff");
  softbox.addColorStop(0.32, "rgba(255, 248, 232, 0.96)");
  softbox.addColorStop(1, "rgba(255, 240, 210, 0)");
  ctx.fillStyle = softbox;
  ctx.fillRect(0, 0, w, h);

  // Portrait subject silhouette with warm skin highlight.
  const cx = w * 0.52 + driftX;
  const cy = h * 0.44 + driftY;
  const headR = Math.min(w, h) * 0.19;
  const skin = ctx.createRadialGradient(cx - headR * 0.25, cy - headR * 0.2, headR * 0.1, cx, cy, headR * 1.15);
  skin.addColorStop(0, "#f7dac4");
  skin.addColorStop(0.6, "#dca689");
  skin.addColorStop(1, "#98644c");
  ctx.fillStyle = skin;
  ctx.beginPath();
  ctx.ellipse(cx, cy, headR * 0.82, headR * 1.05, 0, 0, Math.PI * 2);
  ctx.fill();

  // Sharp iris / eyelash focus target lines (triggers red Focus Peaking cleanly).
  ctx.strokeStyle = "#0b0c10";
  ctx.lineWidth = Math.max(2, w * 0.003);
  for (const dir of [-1, 1]) {
    const ex = cx + dir * headR * 0.32;
    const ey = cy - headR * 0.08;
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.ellipse(ex, ey, headR * 0.15, headR * 0.085, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#18181b";
    ctx.beginPath();
    ctx.arc(ex, ey, headR * 0.065, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(ex - headR * 0.02, ey - headR * 0.02, headR * 0.022, 0, Math.PI * 2);
    ctx.fill();
  }

  // Shoulders & clothing.
  ctx.fillStyle = "#2b3749";
  ctx.beginPath();
  ctx.ellipse(cx, h * 0.88, headR * 1.9, headR * 1.35, 0, Math.PI, Math.PI * 2);
  ctx.lineTo(cx + headR * 1.9, h);
  ctx.lineTo(cx - headR * 1.9, h);
  ctx.closePath();
  ctx.fill();

  // Sharp focus-chart corner marks to verify focus peaking sensitivity.
  ctx.strokeStyle = "rgba(248, 250, 252, 0.88)";
  ctx.lineWidth = 2;
  const bx = w * 0.82;
  const by = h * 0.78;
  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo(bx, by + i * 8);
    ctx.lineTo(bx + 42, by + i * 8);
    ctx.stroke();
  }
}
