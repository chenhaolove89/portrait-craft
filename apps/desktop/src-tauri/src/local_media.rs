//! Native Rust L0/L1 thin-client media utilities (zero Python / sidecar dependency).
//!
//! Provides fast local disk scanning, RAW embedded JPEG preview extraction (ARW/CR2/CR3/NEF/DNG/RAF/ORF/RW2),
//! streaming SHA-256 fingerprinting, and resumable chunked upload with instant deduplication
//! against standalone commercial Portrait Craft servers (LAN RTX 5090 or Cloud SaaS).

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};
use walkdir::WalkDir;

const DEFAULT_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MIN_CHUNK_BYTES: usize = 64 * 1024;
const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const MAX_PREVIEW_READ_BYTES: u64 = 128 * 1024 * 1024;
const MIN_EMBEDDED_JPEG_BYTES: usize = 4 * 1024;

const RAW_EXTENSIONS: &[&str] = &[
    "arw", "cr2", "cr3", "nef", "nrw", "dng", "raf", "orf", "rw2", "srw", "pef", "x3f",
];

const STANDARD_IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "heic", "heif",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalMediaItem {
    pub path: String,
    pub filename: String,
    pub extension: String,
    pub is_raw: bool,
    pub size_bytes: u64,
    pub modified_epoch_ms: u64,
    pub companion_raw_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalFolderScanResult {
    pub root: String,
    pub recursive: bool,
    pub total_files: usize,
    pub raw_files: usize,
    pub total_bytes: u64,
    pub items: Vec<LocalMediaItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalPreviewResult {
    pub path: String,
    pub is_raw: bool,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub preview_bytes: usize,
    pub data_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalFileFingerprint {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkedUploadResult {
    pub deduplicated: bool,
    pub uploaded_bytes: u64,
    pub chunks_sent: usize,
    pub sha256: String,
    pub asset: serde_json::Value,
    pub record: Option<serde_json::Value>,
}

fn extension_lower(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn is_raw_ext(ext: &str) -> bool {
    RAW_EXTENSIONS.contains(&ext)
}

fn is_supported_media_ext(ext: &str) -> bool {
    is_raw_ext(ext) || STANDARD_IMAGE_EXTENSIONS.contains(&ext)
}

fn modified_epoch_ms(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn scan_media_folder_impl(dir: &Path, recursive: bool) -> Result<LocalFolderScanResult, String> {
    if !dir.exists() || !dir.is_dir() {
        return Err(format!("native.directory: {}", dir.display()));
    }

    let walker = if recursive {
        WalkDir::new(dir).follow_links(false)
    } else {
        WalkDir::new(dir).max_depth(1).follow_links(false)
    };

    let mut raw_by_stem: HashMap<(PathBuf, String), String> = HashMap::new();
    let mut collected: Vec<LocalMediaItem> = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut raw_files: usize = 0;

    for entry in walker.into_iter().filter_map(|e| e.ok()) {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let Some(ext) = extension_lower(path) else {
            continue;
        };
        if !is_supported_media_ext(&ext) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_raw = is_raw_ext(&ext);
        let size = meta.len();
        total_bytes = total_bytes.saturating_add(size);
        if is_raw {
            raw_files += 1;
            if let (Some(parent), Some(stem)) = (
                path.parent(),
                path.file_stem().and_then(|s| s.to_str()),
            ) {
                raw_by_stem.insert(
                    (parent.to_path_buf(), stem.to_ascii_lowercase()),
                    path.to_string_lossy().to_string(),
                );
            }
        }
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        collected.push(LocalMediaItem {
            path: path.to_string_lossy().to_string(),
            filename,
            extension: format!(".{ext}"),
            is_raw,
            size_bytes: size,
            modified_epoch_ms: modified_epoch_ms(&meta),
            companion_raw_path: None,
        });
    }

    for item in &mut collected {
        if !item.is_raw {
            let p = Path::new(&item.path);
            if let (Some(parent), Some(stem)) = (
                p.parent(),
                p.file_stem().and_then(|s| s.to_str()),
            ) {
                if let Some(raw_path) =
                    raw_by_stem.get(&(parent.to_path_buf(), stem.to_ascii_lowercase()))
                {
                    item.companion_raw_path = Some(raw_path.clone());
                }
            }
        }
    }

    collected.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(LocalFolderScanResult {
        root: dir.to_string_lossy().to_string(),
        recursive,
        total_files: collected.len(),
        raw_files,
        total_bytes,
        items: collected,
    })
}

/// Parse JPEG SOF0/SOF1/SOF2 marker to extract `(width, height)` without full pixel decoding.
pub fn parse_jpeg_dimensions(jpeg: &[u8]) -> Option<(u32, u32)> {
    if jpeg.len() < 12 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 4 <= jpeg.len() {
        if jpeg[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < jpeg.len() && jpeg[i] == 0xFF {
            i += 1;
        }
        if i >= jpeg.len() {
            break;
        }
        let marker = jpeg[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > jpeg.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > jpeg.len() {
            break;
        }
        if matches!(marker, 0xC0 | 0xC1 | 0xC2 | 0xC3) && seg_len >= 7 {
            let height = u16::from_be_bytes([jpeg[i + 3], jpeg[i + 4]]) as u32;
            let width = u16::from_be_bytes([jpeg[i + 5], jpeg[i + 6]]) as u32;
            if width > 0 && height > 0 {
                return Some((width, height));
            }
        }
        i += seg_len;
    }
    None
}

/// Locate the largest valid embedded JPEG preview frame inside a camera RAW container.
pub fn extract_largest_embedded_jpeg(raw_bytes: &[u8]) -> Option<&[u8]> {
    let mut best: Option<&[u8]> = None;
    let len = raw_bytes.len();
    let mut pos = 0usize;

    while pos + 4 < len {
        // JPEG SOI followed by a valid marker prefix (APP0/APP1/DQT/DHT/SOF/etc.)
        if raw_bytes[pos] == 0xFF && raw_bytes[pos + 1] == 0xD8 && raw_bytes[pos + 2] == 0xFF {
            let start = pos;
            let mut cursor = pos + 2;
            let mut found_end: Option<usize> = None;

            // Walk structured JPEG segments until SOS (0xDA), then scan entropy stream for EOI (0xD9)
            while cursor + 4 <= len {
                if raw_bytes[cursor] != 0xFF {
                    break;
                }
                while cursor < len && raw_bytes[cursor] == 0xFF {
                    cursor += 1;
                }
                if cursor >= len {
                    break;
                }
                let marker = raw_bytes[cursor];
                cursor += 1;
                if marker == 0xD9 {
                    found_end = Some(cursor);
                    break;
                }
                if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                    continue;
                }
                if cursor + 2 > len {
                    break;
                }
                let seg_len = u16::from_be_bytes([raw_bytes[cursor], raw_bytes[cursor + 1]]) as usize;
                if seg_len < 2 || cursor + seg_len > len {
                    break;
                }
                cursor += seg_len;
                if marker == 0xDA {
                    // Entropy-coded scan data: advance until unescaped FF D9
                    while cursor + 1 < len {
                        if raw_bytes[cursor] == 0xFF {
                            let next = raw_bytes[cursor + 1];
                            if next == 0xD9 {
                                found_end = Some(cursor + 2);
                                break;
                            }
                            if next == 0x00 || (0xD0..=0xD7).contains(&next) || next == 0xFF {
                                cursor += 2;
                                continue;
                            }
                        }
                        cursor += 1;
                    }
                    break;
                }
            }

            if let Some(end) = found_end {
                let slice = &raw_bytes[start..end];
                if slice.len() >= MIN_EMBEDDED_JPEG_BYTES && parse_jpeg_dimensions(slice).is_some() {
                    if best.map(|b| slice.len() > b.len()).unwrap_or(true) {
                        best = Some(slice);
                    }
                }
                pos = end;
                continue;
            }
        }
        pos += 1;
    }

    best
}

pub fn extract_local_preview_impl(path: &Path) -> Result<LocalPreviewResult, String> {
    if !path.is_file() {
        return Err(format!("native.file: {}", path.display()));
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("native.fileInfo: {e}"))?;
    if meta.len() > MAX_PREVIEW_READ_BYTES {
        return Err("native.previewLimit".to_string());
    }
    let ext = extension_lower(path).unwrap_or_default();
    let is_raw = is_raw_ext(&ext);
    let data = std::fs::read(path).map_err(|e| format!("native.read: {e}"))?;

    let (mime_type, preview_slice): (&str, &[u8]) = if ext == "jpg" || ext == "jpeg" {
        ("image/jpeg", data.as_slice())
    } else if ext == "png" {
        ("image/png", data.as_slice())
    } else if ext == "webp" {
        ("image/webp", data.as_slice())
    } else if is_raw {
        let embedded = extract_largest_embedded_jpeg(&data).ok_or_else(|| {
            format!("native.rawPreview: {}", path.display())
        })?;
        ("image/jpeg", embedded)
    } else {
        return Err(format!("native.previewFormat: .{ext}"));
    };

    let dims = if mime_type == "image/jpeg" {
        parse_jpeg_dimensions(preview_slice)
    } else {
        None
    };
    let encoded = base64::engine::general_purpose::STANDARD.encode(preview_slice);
    Ok(LocalPreviewResult {
        path: path.to_string_lossy().to_string(),
        is_raw,
        mime_type: mime_type.to_string(),
        width: dims.map(|d| d.0),
        height: dims.map(|d| d.1),
        preview_bytes: preview_slice.len(),
        data_url: format!("data:{mime_type};base64,{encoded}"),
    })
}

pub fn compute_file_sha256_impl(path: &Path) -> Result<LocalFileFingerprint, String> {
    if !path.is_file() {
        return Err(format!("native.file: {}", path.display()));
    }
    let file = File::open(path).map_err(|e| format!("native.open: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("native.metadata: {e}"))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("native.stream: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("asset.bin")
        .to_string();
    Ok(LocalFileFingerprint {
        path: path.to_string_lossy().to_string(),
        filename,
        size_bytes: meta.len(),
        sha256: hex,
    })
}

#[tauri::command]
pub async fn scan_local_media_folder(
    dir: String,
    recursive: Option<bool>,
) -> Result<LocalFolderScanResult, String> {
    let target = PathBuf::from(dir);
    let rec = recursive.unwrap_or(false);
    tokio::task::spawn_blocking(move || scan_media_folder_impl(&target, rec))
        .await
        .map_err(|e| format!("native.scanThread: {e}"))?
}

#[tauri::command]
pub async fn extract_local_raw_preview(path: String) -> Result<LocalPreviewResult, String> {
    let target = PathBuf::from(path);
    tokio::task::spawn_blocking(move || extract_local_preview_impl(&target))
        .await
        .map_err(|e| format!("native.previewThread: {e}"))?
}

#[tauri::command]
pub async fn compute_local_file_sha256(path: String) -> Result<LocalFileFingerprint, String> {
    let target = PathBuf::from(path);
    tokio::task::spawn_blocking(move || compute_file_sha256_impl(&target))
        .await
        .map_err(|e| format!("native.hashThread: {e}"))?
}

#[tauri::command]
pub async fn upload_local_asset_chunked(
    endpoint: String,
    token: Option<String>,
    path: String,
    variant: Option<String>,
    chunk_size: Option<usize>,
) -> Result<ChunkedUploadResult, String> {
    let base = endpoint.trim().trim_end_matches('/').to_string();
    if !(base.starts_with("http://") || base.starts_with("https://")) {
        return Err("native.remoteUrl".to_string());
    }
    let variant_str = match variant.as_deref().unwrap_or("original") {
        "proxy_2k" => "proxy_2k",
        _ => "original",
    };
    let req_chunk_size = chunk_size
        .unwrap_or(DEFAULT_CHUNK_BYTES)
        .clamp(MIN_CHUNK_BYTES, MAX_CHUNK_BYTES);

    let file_path = PathBuf::from(&path);
    let fp_path = file_path.clone();
    let fp = tokio::task::spawn_blocking(move || compute_file_sha256_impl(&fp_path))
        .await
        .map_err(|e| format!("native.hash: {e}"))??;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| format!("native.httpClient: {e}"))?;

    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(tok) = token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {tok}")) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
        }
        if let Ok(val) = reqwest::header::HeaderValue::from_str(tok) {
            headers.insert("X-Review-Admin-Token", val);
        }
    }

    // 1. Initialize upload (enables zero-byte SHA-256 instant deduplication)
    let init_url = format!("{base}/api/assets/upload/init");
    let init_resp = client
        .post(&init_url)
        .headers(headers.clone())
        .json(&serde_json::json!({
            "filename": fp.filename,
            "total_bytes": fp.size_bytes,
            "variant": variant_str,
            "sha256": fp.sha256,
            "chunk_size": req_chunk_size,
        }))
        .send()
        .await
        .map_err(|e| format!("native.uploadInit: {e}"))?;

    if !init_resp.status().is_success() {
        let code = init_resp.status();
        let body = init_resp.text().await.unwrap_or_default();
        return Err(format!("native.uploadDenied: HTTP {code} · {body}"));
    }
    let init_json: serde_json::Value = init_resp
        .json()
        .await
        .map_err(|e| format!("native.initResponse: {e}"))?;

    if init_json.get("already_exists").and_then(|v| v.as_bool()) == Some(true) {
        return Ok(ChunkedUploadResult {
            deduplicated: true,
            uploaded_bytes: 0,
            chunks_sent: 0,
            sha256: fp.sha256,
            asset: init_json.get("asset").cloned().unwrap_or(serde_json::Value::Null),
            record: init_json.get("record").cloned(),
        });
    }

    let upload_id = init_json
        .get("upload_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "native.uploadId".to_string())?
        .to_string();
    let server_chunk_size = init_json
        .get("chunk_size")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(req_chunk_size)
        .clamp(MIN_CHUNK_BYTES, MAX_CHUNK_BYTES);
    let total_chunks = init_json
        .get("total_chunks")
        .and_then(|v| v.as_u64())
        .unwrap_or(1) as usize;

    // 2. Stream file chunks sequentially without loading the whole RAW into memory
    let mut uploaded_bytes: u64 = 0;
    for idx in 0..total_chunks {
        let offset = (idx as u64) * (server_chunk_size as u64);
        let read_path = file_path.clone();
        let chunk_bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
            let mut f = File::open(&read_path).map_err(|e| format!("native.chunkFile: {e}"))?;
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("native.chunkOffset: {e}"))?;
            let mut buf = vec![0u8; server_chunk_size];
            let mut filled = 0usize;
            while filled < server_chunk_size {
                let n = f
                    .read(&mut buf[filled..])
                    .map_err(|e| format!("native.chunkRead: {e}"))?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            buf.truncate(filled);
            Ok(buf)
        })
        .await
        .map_err(|e| format!("native.chunkThread: {e}"))??;

        uploaded_bytes = uploaded_bytes.saturating_add(chunk_bytes.len() as u64);
        let chunk_url = format!("{base}/api/assets/upload/{upload_id}/chunk?chunk_index={idx}");
        let put_resp = client
            .put(&chunk_url)
            .headers(headers.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(chunk_bytes)
            .send()
            .await
            .map_err(|e| format!("native.chunkUpload: {idx} · {e}"))?;
        if !put_resp.status().is_success() {
            let code = put_resp.status();
            let body = put_resp.text().await.unwrap_or_default();
            return Err(format!("native.chunkDenied: {idx} · HTTP {code} · {body}"));
        }
    }

    // 3. Finalize and verify SHA-256 on server
    let complete_url = format!("{base}/api/assets/upload/{upload_id}/complete");
    let complete_resp = client
        .post(&complete_url)
        .headers(headers)
        .json(&serde_json::json!({ "expected_sha256": fp.sha256 }))
        .send()
        .await
        .map_err(|e| format!("native.uploadVerify: {e}"))?;
    if !complete_resp.status().is_success() {
        let code = complete_resp.status();
        let body = complete_resp.text().await.unwrap_or_default();
        return Err(format!("native.verifyDenied: HTTP {code} · {body}"));
    }
    let done_json: serde_json::Value = complete_resp
        .json()
        .await
        .map_err(|e| format!("native.completionResponse: {e}"))?;

    Ok(ChunkedUploadResult {
        deduplicated: false,
        uploaded_bytes,
        chunks_sent: total_chunks,
        sha256: fp.sha256,
        asset: done_json.get("asset").cloned().unwrap_or(serde_json::Value::Null),
        record: done_json.get("record").cloned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_jpeg(width: u16, height: u16, payload_padding: usize) -> Vec<u8> {
        let mut out = Vec::new();
        // SOI
        out.extend_from_slice(&[0xFF, 0xD8]);
        // SOF0 marker (length 11: 2 len + 1 precision + 2 height + 2 width + 1 components + 3 comp)
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        // SOS marker (length 8)
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        out.resize(out.len() + payload_padding, 0x2A);
        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn extracts_largest_embedded_jpeg_from_raw_container() {
        let thumb = build_synthetic_jpeg(160, 120, 5000);
        let full_preview = build_synthetic_jpeg(2048, 1365, 18000);

        let mut fake_arw = vec![0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00];
        fake_arw.extend_from_slice(&thumb);
        fake_arw.extend_from_slice(&[0x00; 512]);
        fake_arw.extend_from_slice(&full_preview);
        fake_arw.extend_from_slice(&[0x11; 256]);

        let extracted = extract_largest_embedded_jpeg(&fake_arw).expect("should find full preview");
        assert_eq!(extracted.len(), full_preview.len());
        assert_eq!(parse_jpeg_dimensions(extracted), Some((2048, 1365)));
    }

    #[test]
    fn scans_folder_and_pairs_companion_raw_files() {
        let dir = std::env::temp_dir().join(format!("pc-local-media-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let jpg_path = dir.join("IMG_001.JPG");
        let arw_path = dir.join("IMG_001.ARW");
        let txt_path = dir.join("notes.txt");
        let jpeg_bytes = build_synthetic_jpeg(640, 480, 5000);
        std::fs::write(&jpg_path, &jpeg_bytes).unwrap();
        std::fs::write(&arw_path, &jpeg_bytes).unwrap();
        std::fs::write(&txt_path, b"ignore me").unwrap();

        let scan = scan_media_folder_impl(&dir, false).unwrap();
        assert_eq!(scan.total_files, 2);
        assert_eq!(scan.raw_files, 1);
        let jpg_item = scan.items.iter().find(|i| !i.is_raw).unwrap();
        assert_eq!(jpg_item.companion_raw_path.as_deref(), Some(arw_path.to_string_lossy().as_ref()));

        let preview = extract_local_preview_impl(&arw_path).unwrap();
        assert!(preview.is_raw);
        assert_eq!(preview.width, Some(640));
        assert_eq!(preview.height, Some(480));
        assert!(preview.data_url.starts_with("data:image/jpeg;base64,"));

        let fp = compute_file_sha256_impl(&jpg_path).unwrap();
        assert_eq!(fp.sha256.len(), 64);
        assert_eq!(fp.size_bytes, jpeg_bytes.len() as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
