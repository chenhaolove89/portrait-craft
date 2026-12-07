import type { Framing, SourcePoint } from "../types/api";

export interface FrameGeometry {
  width: number;
  height: number;
  left: number;
  top: number;
  cropWidth: number;
  cropHeight: number;
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));

export function frameGeometry([sourceWidth, sourceHeight]: [number, number], settings: Framing): FrameGeometry {
  const rotated = settings.rotation === 90 || settings.rotation === 270;
  const width = rotated ? sourceHeight : sourceWidth;
  const height = rotated ? sourceWidth : sourceHeight;
  let cropWidth = width;
  let cropHeight = height;
  if (settings.aspect_ratio !== "original") {
    const [x, y] = settings.aspect_ratio.split(":").map(Number);
    cropWidth = Math.max(1, Math.min(width, Math.round(height * x / y)));
    cropHeight = Math.max(1, Math.min(height, Math.round(width * y / x)));
  }
  return {
    width, height, cropWidth, cropHeight,
    left: Math.floor((width - cropWidth) / 2),
    top: Math.floor((height - cropHeight) / 2),
  };
}

/** Convert a displayed, framed point into normalized original-image coordinates. */
export function toSourcePoint(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [width, height] = sourceSize;
  const frame = frameGeometry(sourceSize, settings);
  // Match Pillow's transposed pixel centres and the backend's (size - 1) rasterization.
  let x = frame.left + clamp(point[0]) * Math.max(1, frame.cropWidth - 1);
  let y = frame.top + clamp(point[1]) * Math.max(1, frame.cropHeight - 1);
  if (settings.flip_horizontal) x = frame.width - 1 - x;
  switch (settings.rotation) {
    case 90: [x, y] = [y, height - 1 - x]; break;
    case 180: [x, y] = [width - 1 - x, height - 1 - y]; break;
    case 270: [x, y] = [width - 1 - y, x]; break;
  }
  return [clamp(x / Math.max(1, width - 1)), clamp(y / Math.max(1, height - 1))];
}

/** Convert a saved source-space point into the displayed, framed canvas. */
export function toFramedPoint(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [width, height] = sourceSize;
  const frame = frameGeometry(sourceSize, settings);
  let x = clamp(point[0]) * Math.max(1, width - 1);
  let y = clamp(point[1]) * Math.max(1, height - 1);
  switch (settings.rotation) {
    case 90: [x, y] = [height - 1 - y, x]; break;
    case 180: [x, y] = [width - 1 - x, height - 1 - y]; break;
    case 270: [x, y] = [y, width - 1 - x]; break;
  }
  if (settings.flip_horizontal) x = frame.width - 1 - x;
  return [
    clamp((x - frame.left) / Math.max(1, frame.cropWidth - 1)),
    clamp((y - frame.top) / Math.max(1, frame.cropHeight - 1)),
  ];
}

export function brushDisplaySize(
  size: number,
  sourceSize: [number, number],
  settings: Framing,
  displaySize: [number, number],
): number {
  const frame = frameGeometry(sourceSize, settings);
  return size * Math.min(...sourceSize) * Math.min(
    displaySize[0] / frame.cropWidth,
    displaySize[1] / frame.cropHeight,
  );
}
