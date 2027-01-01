import { t } from "../i18n";
/**
 * Zero-dependency on-device offline camera RAW decoder for Portrait Craft Mobile.
 *
 * Supports Sony ZV-E10 (.ARW), Canon (.CR2/.CR3), Nikon (.NEF), Fujifilm (.RAF),
 * Adobe/Phone (.DNG), Panasonic (.RW2), and Olympus (.ORF):
 * 1. Fast structured extraction of embedded high-res JPEG previews + EXIF metadata.
 * 2. Pure-TS uncompressed RGB / Bayer RGGB CFA soft raster fallback for strip-based DNG/TIFF.
 * 3. EXIF Orientation auto-rotation (vertical portraits stand upright automatically).
 */

import type { RawExifSummary } from "../types/mobile";

export const SUPPORTED_RAW_EXTENSIONS: readonly string[] = [
  ".arw",
  ".srf",
  ".sr2",
  ".cr2",
  ".cr3",
  ".nef",
  ".nrw",
  ".dng",
  ".raf",
  ".orf",
  ".rw2",
  ".pef",
  ".srw",
  ".3fr",
  ".iiq",
];

export const MOBILE_FILE_ACCEPT =
  "image/*,.arw,.srf,.sr2,.cr2,.cr3,.nef,.nrw,.dng,.raf,.orf,.rw2,.pef,.srw,.ARW,.CR2,.CR3,.NEF,.DNG,.RAF,.ORF,.RW2";

export type RawDecoderPath =
  | "tiff_ifd_jpeg"
  | "cr3_bmff_jpeg"
  | "raf_container_jpeg"
  | "jpeg_stream_scan"
  | "tiff_uncompressed_raster";

export interface DecodedLocalRaw {
  previewBlob: Blob;
  previewMime: "image/jpeg" | "image/bmp";
  exif: RawExifSummary;
  decoderPath: RawDecoderPath;
  embeddedByteLength: number;
}

export function isRawFilename(name: string): boolean {
  const lower = name.trim().toLowerCase();
  return SUPPORTED_RAW_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function formatRawExifBadge(exif?: RawExifSummary | null): string {
  if (!exif) return t("raw.original");
  const parts: string[] = [];
  const camera = [exif.make, exif.model]
    .filter((v): v is string => Boolean(v && v.trim()))
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
  if (camera) {
    // Avoid duplicated manufacturer prefix like "SONY SONY ZV-E10".
    const words = camera.split(" ");
    const deduped =
      words.length >= 2 && words[0].toLowerCase() === words[1].toLowerCase()
        ? words.slice(1).join(" ")
        : camera;
    parts.push(deduped);
  }
  if (exif.focalLengthMm && exif.focalLengthMm > 0) {
    parts.push(`${Math.round(exif.focalLengthMm)}mm`);
  }
  if (exif.fNumber && exif.fNumber > 0) {
    parts.push(`f/${Number(exif.fNumber.toFixed(1))}`);
  }
  if (exif.exposureTimeSec && exif.exposureTimeSec > 0) {
    parts.push(
      exif.exposureTimeSec >= 1
        ? `${Number(exif.exposureTimeSec.toFixed(1))}s`
        : `1/${Math.max(1, Math.round(1 / exif.exposureTimeSec))}s`,
    );
  }
  if (exif.iso && exif.iso > 0) {
    parts.push(`ISO ${Math.round(exif.iso)}`);
  }
  return parts.length > 0 ? parts.join(" · ") : t("raw.original");
}

function readAscii(bytes: Uint8Array, offset: number, length: number): string {
  const end = Math.min(bytes.length, offset + length);
  let out = "";
  for (let i = offset; i < end; i++) {
    const ch = bytes[i];
    if (ch === 0) break;
    if (ch >= 32 && ch <= 126) {
      out += String.fromCharCode(ch);
    }
  }
  return out.trim();
}

interface JpegCandidate {
  offset: number;
  length: number;
}

interface UncompressedRasterCandidate {
  width: number;
  height: number;
  samplesPerPixel: number;
  bitsPerSample: number;
  photometric: number;
  stripOffsets: number[];
  stripByteCounts: number[];
  littleEndian: boolean;
}

const TIFF_TYPE_SIZES: Record<number, number> = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  7: 1, // UNDEFINED
  9: 4, // SLONG
  10: 8, // SRATIONAL
  13: 4, // IFD pointer
};

function readTiffTagNumbers(
  view: DataView,
  type: number,
  count: number,
  valueFieldOffset: number,
  tiffBase: number,
  le: boolean,
): number[] {
  const elemSize = TIFF_TYPE_SIZES[type] ?? 0;
  if (elemSize === 0 || count <= 0 || count > 2048) return [];
  const totalBytes = elemSize * count;
  const dataOffset =
    totalBytes <= 4 ? valueFieldOffset : tiffBase + view.getUint32(valueFieldOffset, le);
  if (dataOffset < 0 || dataOffset + totalBytes > view.byteLength) return [];

  const values: number[] = [];
  for (let i = 0; i < count; i++) {
    const pos = dataOffset + i * elemSize;
    if (type === 1 || type === 7) {
      values.push(view.getUint8(pos));
    } else if (type === 3) {
      values.push(view.getUint16(pos, le));
    } else if (type === 4 || type === 13) {
      values.push(view.getUint32(pos, le));
    } else if (type === 9) {
      values.push(view.getInt32(pos, le));
    } else if (type === 5) {
      const num = view.getUint32(pos, le);
      const den = view.getUint32(pos + 4, le);
      values.push(den > 0 ? num / den : 0);
    } else if (type === 10) {
      const num = view.getInt32(pos, le);
      const den = view.getInt32(pos + 4, le);
      values.push(den !== 0 ? num / den : 0);
    }
  }
  return values;
}

function readTiffTagAscii(
  bytes: Uint8Array,
  view: DataView,
  count: number,
  valueFieldOffset: number,
  tiffBase: number,
  le: boolean,
): string {
  if (count <= 0 || count > 512) return "";
  const dataOffset = count <= 4 ? valueFieldOffset : tiffBase + view.getUint32(valueFieldOffset, le);
  if (dataOffset < 0 || dataOffset >= bytes.length) return "";
  return readAscii(bytes, dataOffset, count);
}

interface TiffParseResult {
  exif: RawExifSummary;
  jpegCandidates: JpegCandidate[];
  rasterCandidates: UncompressedRasterCandidate[];
}

function parseTiffStructure(bytes: Uint8Array, tiffBase = 0): TiffParseResult | null {
  if (tiffBase + 8 > bytes.length) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const b0 = bytes[tiffBase];
  const b1 = bytes[tiffBase + 1];
  let le: boolean;
  if (b0 === 0x49 && b1 === 0x49) {
    le = true;
  } else if (b0 === 0x4d && b1 === 0x4d) {
    le = false;
  } else {
    return null;
  }

  const magic = view.getUint16(tiffBase + 2, le);
  // 42 = standard TIFF/ARW/NEF/CR2/DNG, 0x0055 = Panasonic RW2, 0x4F52 = Olympus ORF.
  if (magic !== 42 && magic !== 0x0055 && magic !== 0x4f52) {
    return null;
  }

  const firstIfdRel = view.getUint32(tiffBase + 4, le);
  const exif: RawExifSummary = { orientation: 1 };
  const jpegCandidates: JpegCandidate[] = [];
  const rasterCandidates: UncompressedRasterCandidate[] = [];
  const visited = new Set<number>();

  const parseIfd = (ifdRelOffset: number, depth: number) => {
    if (depth > 8 || ifdRelOffset <= 0) return;
    const ifdAbs = tiffBase + ifdRelOffset;
    if (visited.has(ifdAbs) || ifdAbs + 2 > bytes.length) return;
    visited.add(ifdAbs);

    const entryCount = view.getUint16(ifdAbs, le);
    if (entryCount === 0 || entryCount > 512 || ifdAbs + 2 + entryCount * 12 > bytes.length) {
      return;
    }

    let width = 0;
    let height = 0;
    let bitsPerSample = 8;
    let compression = 0;
    let photometric = 2;
    let samplesPerPixel = 3;
    let stripOffsets: number[] = [];
    let stripByteCounts: number[] = [];
    let jpegOffset = 0;
    let jpegLength = 0;
    const childIfdRels: number[] = [];

    for (let i = 0; i < entryCount; i++) {
      const entryPos = ifdAbs + 2 + i * 12;
      const tag = view.getUint16(entryPos, le);
      const type = view.getUint16(entryPos + 2, le);
      const count = view.getUint32(entryPos + 4, le);
      const valFieldPos = entryPos + 8;

      if (tag === 0x0100) {
        width = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
      } else if (tag === 0x0101) {
        height = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
      } else if (tag === 0x0102) {
        bitsPerSample = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 8;
      } else if (tag === 0x0103) {
        compression = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
      } else if (tag === 0x0106) {
        photometric = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 2;
      } else if (tag === 0x010f && !exif.make) {
        exif.make = readTiffTagAscii(bytes, view, count, valFieldPos, tiffBase, le);
      } else if (tag === 0x0110 && !exif.model) {
        exif.model = readTiffTagAscii(bytes, view, count, valFieldPos, tiffBase, le);
      } else if (tag === 0x0111) {
        stripOffsets = readTiffTagNumbers(view, type, count, valFieldPos, tiffBase, le);
      } else if (tag === 0x0112 && exif.orientation === 1) {
        const ori = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 1;
        if (ori >= 1 && ori <= 8) exif.orientation = ori;
      } else if (tag === 0x0115) {
        samplesPerPixel = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 3;
      } else if (tag === 0x0117) {
        stripByteCounts = readTiffTagNumbers(view, type, count, valFieldPos, tiffBase, le);
      } else if (tag === 0x014a) {
        // SubIFDs pointer array (Sony ARW / Nikon NEF / DNG store previews & full RAW here).
        const subs = readTiffTagNumbers(view, type, count, valFieldPos, tiffBase, le);
        childIfdRels.push(...subs);
      } else if (tag === 0x0201) {
        jpegOffset = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
      } else if (tag === 0x0202) {
        jpegLength = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
      } else if (tag === 0x829a && exif.exposureTimeSec === undefined) {
        exif.exposureTimeSec = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0];
      } else if (tag === 0x829d && exif.fNumber === undefined) {
        exif.fNumber = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0];
      } else if ((tag === 0x8827 || tag === 0x8833) && exif.iso === undefined) {
        exif.iso = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0];
      } else if (tag === 0x920a && exif.focalLengthMm === undefined) {
        exif.focalLengthMm = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0];
      } else if (tag === 0x8769) {
        // ExifIFD pointer.
        const exifRel = readTiffTagNumbers(view, type, 1, valFieldPos, tiffBase, le)[0] ?? 0;
        if (exifRel > 0) childIfdRels.push(exifRel);
      }
    }

    // Candidate 1: Standard JPEGInterchangeFormat (used by Sony ARW, Nikon NEF, Canon CR2).
    if (jpegOffset > 0 && jpegLength > 32) {
      const absStart = tiffBase + jpegOffset;
      if (
        absStart + jpegLength <= bytes.length &&
        bytes[absStart] === 0xff &&
        bytes[absStart + 1] === 0xd8
      ) {
        jpegCandidates.push({ offset: absStart, length: jpegLength });
      }
    }

    // Candidate 2: Single JPEG-compressed strip preview.
    if (
      (compression === 6 || compression === 7) &&
      stripOffsets.length === 1 &&
      stripByteCounts.length === 1
    ) {
      const absStart = tiffBase + stripOffsets[0];
      const len = stripByteCounts[0];
      if (absStart + len <= bytes.length && bytes[absStart] === 0xff && bytes[absStart + 1] === 0xd8) {
        jpegCandidates.push({ offset: absStart, length: len });
      }
    }

    // Candidate 3: Uncompressed RGB or single-channel Bayer CFA strip raster (pure DNG/TIFF).
    if (
      compression === 1 &&
      width > 0 &&
      height > 0 &&
      width <= 12000 &&
      height <= 12000 &&
      (samplesPerPixel === 3 || samplesPerPixel === 1) &&
      (bitsPerSample === 8 || bitsPerSample === 16) &&
      stripOffsets.length > 0 &&
      stripOffsets.length === stripByteCounts.length
    ) {
      rasterCandidates.push({
        width,
        height,
        samplesPerPixel,
        bitsPerSample,
        photometric,
        stripOffsets: stripOffsets.map((rel) => tiffBase + rel),
        stripByteCounts,
        littleEndian: le,
      });
    }

    for (const childRel of childIfdRels) {
      parseIfd(childRel, depth + 1);
    }

    // Follow chained NextIFD offset.
    const nextIfdFieldPos = ifdAbs + 2 + entryCount * 12;
    if (nextIfdFieldPos + 4 <= bytes.length) {
      const nextRel = view.getUint32(nextIfdFieldPos, le);
      if (nextRel > 0) {
        parseIfd(nextRel, depth + 1);
      }
    }
  };

  parseIfd(firstIfdRel, 0);
  return { exif, jpegCandidates, rasterCandidates };
}

/** Extract EXIF metadata from a JPEG APP1 ("Exif\0\0") segment when decoding RAF/CR3 previews. */
function parseExifFromJpeg(jpegBytes: Uint8Array): RawExifSummary {
  if (jpegBytes.length < 16 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) {
    return { orientation: 1 };
  }
  const view = new DataView(jpegBytes.buffer, jpegBytes.byteOffset, jpegBytes.byteLength);
  let pos = 2;
  while (pos + 4 < jpegBytes.length && pos < 65536) {
    if (jpegBytes[pos] !== 0xff) break;
    const marker = jpegBytes[pos + 1];
    if (marker === 0xda || marker === 0xd9) break;
    const segLen = view.getUint16(pos + 2, false);
    if (segLen < 2 || pos + 2 + segLen > jpegBytes.length) break;
    if (
      marker === 0xe1 &&
      segLen >= 16 &&
      readAscii(jpegBytes, pos + 4, 4) === "Exif"
    ) {
      const parsed = parseTiffStructure(jpegBytes, pos + 10);
      if (parsed) return parsed.exif;
    }
    pos += 2 + segLen;
  }
  return { orientation: 1 };
}

/** Scan binary buffer for the largest structurally valid JPEG (FF D8 FF ... FF D9) stream. */
function scanLargestJpegStream(bytes: Uint8Array): JpegCandidate | null {
  let best: JpegCandidate | null = null;
  let i = 0;
  const limit = bytes.length - 4;
  while (i < limit) {
    if (bytes[i] === 0xff && bytes[i + 1] === 0xd8 && bytes[i + 2] === 0xff) {
      const start = i;
      // Advance through JPEG segments safely to find matching EOI (FF D9).
      let pos = start + 2;
      let validEnd = -1;
      while (pos + 1 < bytes.length) {
        if (bytes[pos] !== 0xff) {
          pos += 1;
          continue;
        }
        const marker = bytes[pos + 1];
        if (marker === 0xd9) {
          validEnd = pos + 2;
          break;
        }
        if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd8)) {
          pos += 2;
          continue;
        }
        if (marker === 0xda) {
          // Entropy-coded scan payload: find next non-stuffed FF D9.
          let scan = pos + 2;
          while (scan + 1 < bytes.length) {
            if (bytes[scan] === 0xff && bytes[scan + 1] === 0xd9) {
              validEnd = scan + 2;
              break;
            }
            scan += 1;
          }
          break;
        }
        if (pos + 3 >= bytes.length) break;
        const segLen = (bytes[pos + 2] << 8) | bytes[pos + 3];
        if (segLen < 2) break;
        pos += 2 + segLen;
      }

      if (validEnd > start + 128) {
        const len = validEnd - start;
        if (!best || len > best.length) {
          best = { offset: start, length: len };
        }
        i = validEnd;
        continue;
      }
    }
    i += 1;
  }
  return best;
}

/** Encode an RGB uint8 pixel buffer into a standard 24-bit BMP Blob (zero Canvas dependency). */
function encodeRgbToBmpBlob(rgb: Uint8Array, width: number, height: number): Blob {
  const rowStride = Math.ceil((width * 3) / 4) * 4;
  const pixelBytes = rowStride * height;
  const fileSize = 54 + pixelBytes;
  const buf = new ArrayBuffer(fileSize);
  const view = new DataView(buf);
  const out = new Uint8Array(buf);

  // BITMAPFILEHEADER (14 bytes)
  out[0] = 0x42; // 'B'
  out[1] = 0x4d; // 'M'
  view.setUint32(2, fileSize, true);
  view.setUint32(10, 54, true);

  // BITMAPINFOHEADER (40 bytes)
  view.setUint32(14, 40, true);
  view.setInt32(18, width, true);
  view.setInt32(22, -height, true); // top-down scanline order
  view.setUint16(26, 1, true);
  view.setUint16(28, 24, true);
  view.setUint32(34, pixelBytes, true);

  for (let y = 0; y < height; y++) {
    const dstRow = 54 + y * rowStride;
    const srcRow = y * width * 3;
    for (let x = 0; x < width; x++) {
      out[dstRow + x * 3] = rgb[srcRow + x * 3 + 2]; // B
      out[dstRow + x * 3 + 1] = rgb[srcRow + x * 3 + 1]; // G
      out[dstRow + x * 3 + 2] = rgb[srcRow + x * 3]; // R
    }
  }
  return new Blob([buf], { type: "image/bmp" });
}

function rasterizeUncompressedTiff(
  bytes: Uint8Array,
  candidate: UncompressedRasterCandidate,
): Blob | null {
  const { width, height, samplesPerPixel, bitsPerSample, photometric, stripOffsets, stripByteCounts, littleEndian } =
    candidate;
  const bytesPerSample = bitsPerSample === 16 ? 2 : 1;
  const expectedBytes = width * height * samplesPerPixel * bytesPerSample;
  const packed = new Uint8Array(expectedBytes);

  let writePos = 0;
  for (let i = 0; i < stripOffsets.length; i++) {
    const start = stripOffsets[i];
    const len = stripByteCounts[i];
    if (start < 0 || len <= 0 || start + len > bytes.length) return null;
    const copyLen = Math.min(len, expectedBytes - writePos);
    if (copyLen <= 0) break;
    packed.set(bytes.subarray(start, start + copyLen), writePos);
    writePos += copyLen;
  }
  if (writePos < expectedBytes) return null;

  const view = new DataView(packed.buffer);
  const sampleAt = (idx: number): number => {
    if (bytesPerSample === 1) return packed[idx];
    const u16 = view.getUint16(idx * 2, littleEndian);
    // Apply quick sRGB gamma 2.2 lift from 16-bit linear sensor data.
    return Math.min(255, Math.round(Math.pow(u16 / 65535, 1 / 2.2) * 255));
  };

  const rgb = new Uint8Array(width * height * 3);
  if (samplesPerPixel === 3) {
    for (let p = 0; p < width * height; p++) {
      rgb[p * 3] = sampleAt(p * 3);
      rgb[p * 3 + 1] = sampleAt(p * 3 + 1);
      rgb[p * 3 + 2] = sampleAt(p * 3 + 2);
    }
  } else if (photometric === 32803) {
    // Single-channel Bayer RGGB CFA quick bilinear demosaic.
    const getMono = (x: number, y: number): number => {
      const cx = Math.max(0, Math.min(width - 1, x));
      const cy = Math.max(0, Math.min(height - 1, y));
      return sampleAt(cy * width + cx);
    };
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const evenY = (y & 1) === 0;
        const evenX = (x & 1) === 0;
        let r = 0;
        let g = 0;
        let b = 0;
        if (evenY && evenX) {
          r = getMono(x, y);
          g = (getMono(x - 1, y) + getMono(x + 1, y) + getMono(x, y - 1) + getMono(x, y + 1)) >> 2;
          b = (getMono(x - 1, y - 1) + getMono(x + 1, y - 1) + getMono(x - 1, y + 1) + getMono(x + 1, y + 1)) >> 2;
        } else if (evenY && !evenX) {
          g = getMono(x, y);
          r = (getMono(x - 1, y) + getMono(x + 1, y)) >> 1;
          b = (getMono(x, y - 1) + getMono(x, y + 1)) >> 1;
        } else if (!evenY && evenX) {
          g = getMono(x, y);
          r = (getMono(x, y - 1) + getMono(x, y + 1)) >> 1;
          b = (getMono(x - 1, y) + getMono(x + 1, y)) >> 1;
        } else {
          b = getMono(x, y);
          g = (getMono(x - 1, y) + getMono(x + 1, y) + getMono(x, y - 1) + getMono(x, y + 1)) >> 2;
          r = (getMono(x - 1, y - 1) + getMono(x + 1, y - 1) + getMono(x - 1, y + 1) + getMono(x + 1, y + 1)) >> 2;
        }
        const dst = (y * width + x) * 3;
        rgb[dst] = r;
        rgb[dst + 1] = g;
        rgb[dst + 2] = b;
      }
    }
  } else {
    for (let p = 0; p < width * height; p++) {
      const v = sampleAt(p);
      rgb[p * 3] = v;
      rgb[p * 3 + 1] = v;
      rgb[p * 3 + 2] = v;
    }
  }
  return encodeRgbToBmpBlob(rgb, width, height);
}

/**
 * Decode a camera RAW ArrayBuffer completely offline on the mobile device.
 * Extracts the highest-resolution embedded preview + EXIF metadata, or soft-decodes
 * uncompressed DNG/TIFF strips when no embedded JPEG exists.
 */
export function decodeRawBufferLocally(
  buffer: ArrayBuffer,
  filename = "photo.arw",
): DecodedLocalRaw {
  const bytes = new Uint8Array(buffer);
  if (bytes.length < 16) {
    throw new Error(t("raw.small", { name: filename }));
  }

  // 1. Fujifilm .RAF container header ("FUJIFILMCCD-RAW ").
  if (readAscii(bytes, 0, 15) === "FUJIFILMCCD-RAW" && bytes.length >= 0x60) {
    const view = new DataView(buffer);
    const jpegOffset = view.getUint32(0x54, false);
    const jpegLength = view.getUint32(0x58, false);
    if (
      jpegOffset > 0 &&
      jpegLength > 128 &&
      jpegOffset + jpegLength <= bytes.length &&
      bytes[jpegOffset] === 0xff &&
      bytes[jpegOffset + 1] === 0xd8
    ) {
      const slice = bytes.slice(jpegOffset, jpegOffset + jpegLength);
      return {
        previewBlob: new Blob([slice], { type: "image/jpeg" }),
        previewMime: "image/jpeg",
        exif: parseExifFromJpeg(slice),
        decoderPath: "raf_container_jpeg",
        embeddedByteLength: jpegLength,
      };
    }
  }

  // 2. Canon .CR3 ISO-BMFF container ("....ftypcrx ").
  if (readAscii(bytes, 4, 4) === "ftyp") {
    const largest = scanLargestJpegStream(bytes);
    if (largest) {
      const slice = bytes.slice(largest.offset, largest.offset + largest.length);
      return {
        previewBlob: new Blob([slice], { type: "image/jpeg" }),
        previewMime: "image/jpeg",
        exif: parseExifFromJpeg(slice),
        decoderPath: "cr3_bmff_jpeg",
        embeddedByteLength: largest.length,
      };
    }
  }

  // 3. Standard TIFF / Exif IFD RAWs (Sony ARW, Nikon NEF, Canon CR2, DNG, RW2, ORF).
  const tiff = parseTiffStructure(bytes, 0);
  if (tiff) {
    if (tiff.jpegCandidates.length > 0) {
      const best = tiff.jpegCandidates.reduce((a, b) => (b.length > a.length ? b : a));
      const slice = bytes.slice(best.offset, best.offset + best.length);
      return {
        previewBlob: new Blob([slice], { type: "image/jpeg" }),
        previewMime: "image/jpeg",
        exif: tiff.exif,
        decoderPath: "tiff_ifd_jpeg",
        embeddedByteLength: best.length,
      };
    }

    // Check deep embedded JPEG stream inside vendor MakerNote before falling back to raster.
    const deepJpeg = scanLargestJpegStream(bytes);
    if (deepJpeg && deepJpeg.length >= 4096) {
      const slice = bytes.slice(deepJpeg.offset, deepJpeg.offset + deepJpeg.length);
      return {
        previewBlob: new Blob([slice], { type: "image/jpeg" }),
        previewMime: "image/jpeg",
        exif: tiff.exif,
        decoderPath: "jpeg_stream_scan",
        embeddedByteLength: deepJpeg.length,
      };
    }

    // Uncompressed RGB / Bayer CFA strip rasterizer (pure DNG / TIFF).
    if (tiff.rasterCandidates.length > 0) {
      const bestRaster = tiff.rasterCandidates.reduce((a, b) =>
        b.width * b.height > a.width * a.height ? b : a,
      );
      const bmp = rasterizeUncompressedTiff(bytes, bestRaster);
      if (bmp) {
        return {
          previewBlob: bmp,
          previewMime: "image/bmp",
          exif: tiff.exif,
          decoderPath: "tiff_uncompressed_raster",
          embeddedByteLength: bmp.size,
        };
      }
    }
  }

  // 4. Generic deep JPEG stream scan fallback.
  const scanned = scanLargestJpegStream(bytes);
  if (scanned) {
    const slice = bytes.slice(scanned.offset, scanned.offset + scanned.length);
    return {
      previewBlob: new Blob([slice], { type: "image/jpeg" }),
      previewMime: "image/jpeg",
      exif: parseExifFromJpeg(slice),
      decoderPath: "jpeg_stream_scan",
      embeddedByteLength: scanned.length,
    };
  }

  throw new Error(t("raw.offline", { name: filename }));
}

/** Browser helper: decode RAW File/ArrayBuffer and auto-rotate vertical EXIF orientations (3/6/8). */
export async function loadLocalRawPreviewUrl(
  input: File | ArrayBuffer,
  filename: string,
): Promise<{
  previewUrl: string;
  exif: RawExifSummary;
  decoderPath: RawDecoderPath;
}> {
  const buffer = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  const decoded = decodeRawBufferLocally(buffer, filename);
  const rawUrl = URL.createObjectURL(decoded.previewBlob);

  // Auto-orient portraits shot vertically (Orientation 3 / 6 / 8) when Canvas is available.
  const orientation = decoded.exif.orientation;
  if (
    typeof document !== "undefined" &&
    (orientation === 3 || orientation === 6 || orientation === 8)
  ) {
    try {
      const rotated = await new Promise<string>((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const w = img.naturalWidth || img.width;
          const h = img.naturalHeight || img.height;
          const swap = orientation === 6 || orientation === 8;
          const canvas = document.createElement("canvas");
          canvas.width = swap ? h : w;
          canvas.height = swap ? w : h;
          const ctx = canvas.getContext("2d");
          if (!ctx) {
            reject(new Error(t("raw.canvas")));
            return;
          }
          if (orientation === 6) {
            ctx.translate(h, 0);
            ctx.rotate(Math.PI / 2);
          } else if (orientation === 8) {
            ctx.translate(0, w);
            ctx.rotate(-Math.PI / 2);
          } else if (orientation === 3) {
            ctx.translate(w, h);
            ctx.rotate(Math.PI);
          }
          ctx.drawImage(img, 0, 0);
          canvas.toBlob(
            (blob) => {
              if (blob) {
                resolve(URL.createObjectURL(blob));
              } else {
                reject(new Error(t("raw.encode")));
              }
            },
            "image/jpeg",
            0.92,
          );
        };
        img.onerror = () => reject(new Error(t("raw.load")));
        img.src = rawUrl;
      });
      URL.revokeObjectURL(rawUrl);
      return {
        previewUrl: rotated,
        exif: decoded.exif,
        decoderPath: decoded.decoderPath,
      };
    } catch {
      // Fall back to direct decoded preview URL if canvas rotation fails.
    }
  }

  return {
    previewUrl: rawUrl,
    exif: decoded.exif,
    decoderPath: decoded.decoderPath,
  };
}
