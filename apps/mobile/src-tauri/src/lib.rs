pub mod p2p_tunnel;

use p2p_tunnel::{P2pConnectConfig, P2pTunnelManager, P2pTunnelStatus};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const MAX_WATCHED_PHOTO_BYTES: u64 = 80 * 1024 * 1024;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MobileRuntimeInfo {
    pub app_name: &'static str,
    pub version: &'static str,
    pub platform: &'static str,
    pub arch: &'static str,
    pub is_mobile_target: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WatchedCameraFile {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub modified_ms: u64,
    pub is_raw: bool,
}

fn classify_photo_ext(path: &Path) -> (bool, bool) {
    let ext = match path.extension().and_then(|s| s.to_str()) {
        Some(e) => e.to_ascii_lowercase(),
        None => return (false, false),
    };
    match ext.as_str() {
        "jpg" | "jpeg" | "png" | "webp" | "heic" | "heif" => (true, false),
        "arw" | "srf" | "sr2" | "cr2" | "cr3" | "nef" | "nrw" | "dng" | "raf" | "orf" | "rw2"
        | "pef" | "srw" | "3fr" | "iiq" => (true, true),
        _ => (false, false),
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn collect_photos_in_dir(dir: &Path, out: &mut Vec<WatchedCameraFile>) {
    let entries = match fs::read_dir(dir) {
        Ok(iter) => iter,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        let (supported, is_raw) = classify_photo_ext(&path);
        if !supported {
            continue;
        }
        let filename = match path.file_name().and_then(|s| s.to_str()) {
            Some(name) => name.to_string(),
            None => continue,
        };
        let modified_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        out.push(WatchedCameraFile {
            path: path.to_string_lossy().to_string(),
            filename,
            size_bytes: meta.len(),
            modified_ms,
            is_raw,
        });
    }
}

#[tauri::command]
fn mobile_runtime_info() -> MobileRuntimeInfo {
    MobileRuntimeInfo {
        app_name: "Portrait Craft Mobile",
        version: env!("CARGO_PKG_VERSION"),
        platform: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        is_mobile_target: cfg!(mobile),
    }
}

/// Scan a local camera mount / Sony Creators' App / DCIM folder (including DCIM/100MSDCF).
#[tauri::command]
fn scan_camera_watch_dir(dir: String) -> Result<Vec<WatchedCameraFile>, String> {
    let root = PathBuf::from(dir.trim());
    if !root.is_dir() {
        return Err("Watch folder is missing or unreadable".to_string());
    }

    let mut found: Vec<WatchedCameraFile> = Vec::new();
    collect_photos_in_dir(&root, &mut found);

    // Automatically inspect standard camera DCIM subfolders (e.g. Sony DCIM/100MSDCF).
    let dcim = root.join("DCIM");
    let sub_parent = if dcim.is_dir() {
        collect_photos_in_dir(&dcim, &mut found);
        Some(dcim)
    } else if root
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("DCIM"))
        .unwrap_or(false)
    {
        Some(root.clone())
    } else {
        None
    };

    if let Some(dcim_root) = sub_parent {
        if let Ok(entries) = fs::read_dir(&dcim_root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    collect_photos_in_dir(&path, &mut found);
                }
            }
        }
    }

    found.sort_by(|a, b| a.modified_ms.cmp(&b.modified_ms).then(a.filename.cmp(&b.filename)));
    Ok(found)
}

/// Read one supported image/RAW file from a watched camera directory as standard Base64.
#[tauri::command]
fn read_watched_photo_b64(path: String) -> Result<String, String> {
    let file_path = PathBuf::from(path.trim());
    let (supported, _) = classify_photo_ext(&file_path);
    if !supported {
        return Err("Only photo and camera RAW files can be read.".to_string());
    }
    let meta = fs::metadata(&file_path).map_err(|e| format!("Could not read file information: {e}"))?;
    if !meta.is_file() {
        return Err("The selected path is not a regular file.".to_string());
    }
    if meta.len() == 0 || meta.len() > MAX_WATCHED_PHOTO_BYTES {
        return Err("The file is empty or exceeds 80 MB.".to_string());
    }
    let bytes = fs::read(&file_path).map_err(|e| format!("Could not read the camera file: {e}"))?;
    Ok(encode_base64(&bytes))
}

#[tauri::command]
async fn p2p_tunnel_connect(
    config: P2pConnectConfig,
    manager: tauri::State<'_, P2pTunnelManager>,
) -> Result<P2pTunnelStatus, String> {
    manager.connect(config).await
}

#[tauri::command]
async fn p2p_tunnel_status(
    manager: tauri::State<'_, P2pTunnelManager>,
) -> Result<P2pTunnelStatus, String> {
    Ok(manager.status().await)
}

#[tauri::command]
async fn p2p_tunnel_disconnect(
    manager: tauri::State<'_, P2pTunnelManager>,
) -> Result<(), String> {
    manager.disconnect().await;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(P2pTunnelManager::default())
        .invoke_handler(tauri::generate_handler![
            mobile_runtime_info,
            scan_camera_watch_dir,
            read_watched_photo_b64,
            p2p_tunnel_connect,
            p2p_tunnel_status,
            p2p_tunnel_disconnect
        ])
        .run(tauri::generate_context!())
        .expect("error while running Portrait Craft Mobile");
}
