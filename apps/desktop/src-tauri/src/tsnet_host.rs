//! Embedded Tailscale (`tsnet`) sidecar host manager & unified `PCM3:` multi-channel
//! pairing ticket generator for Portrait Craft Desktop.
//!
//! Architecture:
//! - Spawns and supervises the local Go `portrait-craft-tsnet` sidecar whose control API
//!   binds exclusively to `127.0.0.1:<ephemeral>` and enforces a per-launch 48-char
//!   `X-Control-Secret` passed via environment variable (never CLI args).
//! - Keeps a stdin pipe open to the sidecar so abnormal desktop exit automatically reaps
//!   the sidecar via EOF without orphan processes.
//! - Probes LAN IPv4 addresses and optional system-installed Tailscale (`100.64.0.0/10`)
//!   addresses so the generated `PCM3:` QR code enables seamless Happy Eyeballs routing:
//!   LAN Direct -> System Tailscale -> Embedded tsnet (Official Cloud / Headscale) -> Backup iroh.

use crate::p2p_host::{
    self, base64url_encode, current_hostname, effective_token_for, generate_random_token,
    load_or_create_config, render_qr_svg_data_url, save_config, DesktopP2pHostStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream as StdTcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Mutex;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const PCM3_PAIRING_PREFIX: &str = "PCM3:";
const CONTROL_SECRET_HEADER: &str = "X-Control-Secret";
const DEFAULT_TSNET_LISTEN_PORT: u16 = 8765;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedTailscaleTicket {
    pub hostname: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dns_name: Option<String>,
    pub ips: Vec<String>,
    pub port: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_url: Option<String>,
    pub embedded_tsnet: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedIrohTicket {
    pub endpoint_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relay_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direct_addrs: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedPairingTicketV3 {
    pub v: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    pub token: String,
    pub lan_urls: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tailscale: Option<UnifiedTailscaleTicket>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iroh: Option<UnifiedIrohTicket>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopTsnetStartOptions {
    #[serde(default)]
    pub hostname: Option<String>,
    #[serde(default)]
    pub control_url: Option<String>,
    #[serde(default)]
    pub auth_key: Option<String>,
    #[serde(default)]
    pub auto_start: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TsnetPeerSummary {
    pub host_name: String,
    #[serde(default)]
    pub dns_name: Option<String>,
    #[serde(default)]
    pub ips: Vec<String>,
    #[serde(default)]
    pub online: bool,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub cur_addr: Option<String>,
    #[serde(default)]
    pub relay: Option<String>,
    #[serde(default)]
    pub route_mode: String,
    #[serde(default)]
    pub os: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemTailscaleInfo {
    pub installed: bool,
    pub running: bool,
    pub hostname: Option<String>,
    pub dns_name: Option<String>,
    pub ips: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopTsnetHostStatus {
    pub sidecar_available: bool,
    pub sidecar_path: Option<String>,
    pub running: bool,
    pub backend_state: String,
    pub needs_login: bool,
    pub auth_url: Option<String>,
    pub hostname: String,
    pub dns_name: Option<String>,
    pub tailscale_ips: Vec<String>,
    pub listen_port: u16,
    pub control_url: Option<String>,
    pub backend_addr: String,
    pub backend_reachable: bool,
    pub auto_start: bool,
    pub using_env_token: bool,
    pub active_streams: i64,
    pub authenticated_requests: u64,
    pub rejected_attempts: u64,
    pub peers: Vec<TsnetPeerSummary>,
    pub lan_urls: Vec<String>,
    pub system_tailscale: SystemTailscaleInfo,
    pub unified_pairing_code: Option<String>,
    pub unified_qr_svg_data_url: Option<String>,
    pub last_error: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SidecarHandshake {
    control_url: String,
    #[allow(dead_code)]
    pid: u32,
    #[allow(dead_code)]
    version: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SidecarHostStatus {
    running: bool,
    backend_state: String,
    needs_login: bool,
    #[serde(default)]
    auth_url: Option<String>,
    hostname: String,
    #[serde(default)]
    dns_name: Option<String>,
    #[serde(default)]
    tailscale_ips: Vec<String>,
    listen_port: u16,
    #[serde(default)]
    control_url: Option<String>,
    backend_addr: String,
    backend_reachable: bool,
    auto_start: bool,
    using_env_token: bool,
    #[serde(default)]
    access_token: Option<String>,
    #[serde(default)]
    active_streams: i64,
    #[serde(default)]
    authenticated_requests: u64,
    #[serde(default)]
    rejected_attempts: u64,
    #[serde(default)]
    peers: Vec<TsnetPeerSummary>,
    #[serde(default)]
    last_error: Option<String>,
}

struct SidecarProcess {
    child: Child,
    _stdin_keepalive: Option<ChildStdin>,
    control_addr: SocketAddr,
    control_secret: String,
    binary_path: PathBuf,
    state_dir: PathBuf,
    tsnet_config_path: PathBuf,
    access_token: String,
    backend_addr: SocketAddr,
    upstream_admin_token: Option<String>,
}

#[derive(Default)]
pub struct DesktopTsnetHostManager {
    lifecycle: Mutex<()>,
    inner: Mutex<Option<SidecarProcess>>,
}

pub fn encode_pcm3_pairing_code(ticket: &UnifiedPairingTicketV3) -> Result<String, String> {
    if ticket.v != 3 {
        return Err("PCM3 统一配对票据版本号必须为 3".to_string());
    }
    if ticket.token.trim().len() < 8 {
        return Err("PCM3 配对票据缺少有效的访问密钥 Token".to_string());
    }
    let json = serde_json::to_vec(ticket).map_err(|e| format!("序列化 PCM3 配对码失败：{e}"))?;
    Ok(format!("{PCM3_PAIRING_PREFIX}{}", base64url_encode(&json)))
}

pub fn base64url_decode(input: &str) -> Result<Vec<u8>, String> {
    let trimmed = input.trim().trim_end_matches('=');
    let mut vals: Vec<u8> = Vec::with_capacity(trimmed.len());
    for byte in trimmed.bytes() {
        let v = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err("Base64URL 包含非法字符".to_string()),
        };
        vals.push(v);
    }
    if vals.len() % 4 == 1 {
        return Err("Base64URL 长度无效".to_string());
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    for chunk in vals.chunks(4) {
        let v0 = chunk[0] as u32;
        let v1 = chunk[1] as u32;
        let v2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let v3 = if chunk.len() > 3 { chunk[3] as u32 } else { 0 };
        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xff) as u8);
        if chunk.len() > 2 {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if chunk.len() > 3 {
            out.push((n & 0xff) as u8);
        }
    }
    Ok(out)
}

pub fn decode_pcm3_pairing_code(raw: &str) -> Result<UnifiedPairingTicketV3, String> {
    let trimmed = raw.trim();
    let encoded = trimmed
        .strip_prefix(PCM3_PAIRING_PREFIX)
        .ok_or_else(|| "统一配对码必须以 PCM3: 开头".to_string())?;
    let bytes = base64url_decode(encoded)?;
    let ticket: UnifiedPairingTicketV3 =
        serde_json::from_slice(&bytes).map_err(|e| format!("解析 PCM3 票据失败：{e}"))?;
    if ticket.v != 3 {
        return Err(format!("不支持的 PCM3 版本号：{}", ticket.v));
    }
    if ticket.token.trim().len() < 8 {
        return Err("PCM3 票据缺少有效访问密钥 Token".to_string());
    }
    Ok(ticket)
}

pub fn tsnet_sidecar_candidate_filenames(triple: &str, is_windows: bool) -> Vec<String> {
    let ext = if is_windows { ".exe" } else { "" };
    let mut names = vec![format!("portrait-craft-tsnet{ext}")];
    if !triple.is_empty() && triple != "unknown" {
        names.push(format!("portrait-craft-tsnet-{triple}{ext}"));
    }
    names
}

pub fn discover_tsnet_sidecar_binary(
    resource_dir: Option<&Path>,
    triple: &str,
) -> Option<PathBuf> {
    if cfg!(feature = "microsoft-store") {
        let exe = std::env::current_exe().ok()?;
        let sidecar = exe.parent()?.join("portrait-craft-tsnet.exe");
        return sidecar.is_file().then_some(sidecar);
    }
    if let Ok(explicit) = std::env::var("PORTRAIT_CRAFT_TSNET_BIN") {
        let candidate = PathBuf::from(explicit.trim());
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    let names = tsnet_sidecar_candidate_filenames(triple, cfg!(target_os = "windows"));
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_dirs.push(parent.to_path_buf());
            search_dirs.push(parent.join("binaries"));
            search_dirs.push(parent.join("resources"));
        }
    }
    if let Some(res_dir) = resource_dir {
        search_dirs.push(res_dir.to_path_buf());
        search_dirs.push(res_dir.join("binaries"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd.join("binaries"));
        search_dirs.push(cwd.join("src-tauri").join("binaries"));
        search_dirs.push(cwd.join("apps").join("desktop").join("src-tauri").join("binaries"));
    }

    for dir in search_dirs {
        for name in &names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn is_tailscale_cgnat_v4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    a == 100 && (64..=127).contains(&b)
}

fn is_lan_private_v4(ip: Ipv4Addr) -> bool {
    if ip.is_loopback() || ip.is_link_local() || ip.is_unspecified() || is_tailscale_cgnat_v4(ip) {
        return false;
    }
    ip.is_private()
}

/// Probe local LAN IPv4 addresses and any system-installed Tailscale overlay IPv4 without
/// transmitting network packets.
pub fn discover_lan_urls_and_cgnat_ips(backend_port: u16) -> (Vec<String>, Vec<String>) {
    let mut lan_ips: BTreeSet<String> = BTreeSet::new();
    let mut cgnat_ips: BTreeSet<String> = BTreeSet::new();

    for target in [
        "192.168.1.1:9",
        "192.168.0.1:9",
        "10.0.0.1:9",
        "172.16.0.1:9",
        "100.100.100.100:9",
        "8.8.8.8:9",
    ] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(target).is_ok() {
                if let Ok(local) = sock.local_addr() {
                    if let IpAddr::V4(v4) = local.ip() {
                        if is_tailscale_cgnat_v4(v4) {
                            cgnat_ips.insert(v4.to_string());
                        } else if is_lan_private_v4(v4) {
                            lan_ips.insert(v4.to_string());
                        }
                    }
                }
            }
        }
    }

    let mut ordered_lan: Vec<String> = lan_ips.into_iter().collect();
    ordered_lan.sort_by(|a, b| {
        let rank = |ip: &str| if ip.starts_with("192.168.") { 0 } else { 1 };
        rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
    });
    let lan_urls = ordered_lan
        .into_iter()
        .map(|ip| format!("http://{ip}:{backend_port}"))
        .collect();

    (lan_urls, cgnat_ips.into_iter().collect())
}

/// Best-effort probe of a system-installed Tailscale CLI (`tailscale status --json`).
/// Never fails or blocks startup when Tailscale desktop app is not installed.
pub fn probe_system_tailscale(fallback_cgnat_ips: &[String]) -> SystemTailscaleInfo {
    let mut cmd = Command::new("tailscale");
    cmd.args(["status", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    if let Ok(output) = cmd.output() {
        if output.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
                let state = val
                    .get("BackendState")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let running = state == "Running";
                let mut ips: Vec<String> = val
                    .get("TailscaleIPs")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| item.as_str().map(ToOwned::to_owned))
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                if ips.is_empty() {
                    ips = fallback_cgnat_ips.to_vec();
                }
                let self_obj = val.get("Self");
                let hostname = self_obj
                    .and_then(|s| s.get("HostName"))
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned);
                let dns_name = self_obj
                    .and_then(|s| s.get("DNSName"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim_end_matches('.').to_string())
                    .filter(|s| !s.is_empty());
                return SystemTailscaleInfo {
                    installed: true,
                    running: running && !ips.is_empty(),
                    hostname,
                    dns_name,
                    ips,
                };
            }
        }
    }

    if !fallback_cgnat_ips.is_empty() {
        return SystemTailscaleInfo {
            installed: true,
            running: true,
            hostname: current_hostname(),
            dns_name: None,
            ips: fallback_cgnat_ips.to_vec(),
        };
    }

    SystemTailscaleInfo::default()
}

fn check_backend_reachable(addr: SocketAddr) -> bool {
    StdTcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

fn sync_shared_token_to_tsnet_config(tsnet_config_path: &Path, shared_token: &str) {
    if shared_token.trim().len() < 8 {
        return;
    }
    let mut doc = if tsnet_config_path.is_file() {
        std::fs::read_to_string(tsnet_config_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .unwrap_or_else(|| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };

    if let Some(obj) = doc.as_object_mut() {
        obj.insert(
            "accessToken".to_string(),
            serde_json::Value::String(shared_token.trim().to_string()),
        );
        if !obj.contains_key("hostname") {
            let default_name = current_hostname()
                .map(|h| format!("portrait-{}", h.to_ascii_lowercase()))
                .unwrap_or_else(|| "portrait-craft-pc".to_string());
            obj.insert("hostname".to_string(), serde_json::Value::String(default_name));
        }
        if !obj.contains_key("listenPort") {
            obj.insert(
                "listenPort".to_string(),
                serde_json::Value::Number(DEFAULT_TSNET_LISTEN_PORT.into()),
            );
        }
        if let Some(parent) = tsnet_config_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(pretty) = serde_json::to_string_pretty(&doc) {
            let _ = std::fs::write(tsnet_config_path, pretty);
        }
    }
}

#[derive(Debug, Default)]
struct PersistedTsnetConfig {
    hostname: Option<String>,
    control_url: Option<String>,
    listen_port: Option<u16>,
    auto_start: bool,
}

fn load_persisted_tsnet_config(tsnet_config_path: &Path) -> PersistedTsnetConfig {
    if !tsnet_config_path.is_file() {
        return PersistedTsnetConfig::default();
    }
    let Some(val) = std::fs::read_to_string(tsnet_config_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
    else {
        return PersistedTsnetConfig::default();
    };
    let hostname = val
        .get("hostname")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let control_url = val
        .get("controlUrl")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let listen_port = val
        .get("listenPort")
        .and_then(|v| v.as_u64())
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&p| p > 0);
    let auto_start = val
        .get("autoStart")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    PersistedTsnetConfig {
        hostname,
        control_url,
        listen_port,
        auto_start,
    }
}

pub fn should_autostart_tsnet_from_disk(tsnet_config_path: &Path) -> bool {
    load_persisted_tsnet_config(tsnet_config_path).auto_start
}

fn is_chunked_transfer_encoding(head: &str) -> bool {
    head.lines().skip(1).any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.trim().eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
        })
    })
}

fn decode_chunked_body(bytes: &[u8]) -> Result<String, String> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(bytes.len());
    loop {
        let rest = &bytes[pos..];
        let Some(crlf) = rest.windows(2).position(|w| w == b"\r\n") else {
            return Err("tsnet 控制面 chunked 响应缺少块长度行结尾".to_string());
        };
        let size_line = std::str::from_utf8(&rest[..crlf])
            .map_err(|_| "tsnet 控制面 chunked 长度行不是有效 UTF-8".to_string())?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| format!("无法解析 tsnet 控制面 chunked 块长度：{hex}"))?;
        pos += crlf + 2;
        if chunk_len == 0 {
            break;
        }
        let Some(chunk_end) = pos.checked_add(chunk_len) else {
            return Err("tsnet 控制面 chunked 响应体被截断".to_string());
        };
        let Some(next_pos) = chunk_end.checked_add(2) else {
            return Err("tsnet 控制面 chunked 响应体被截断".to_string());
        };
        if next_pos > bytes.len() {
            return Err("tsnet 控制面 chunked 响应体被截断".to_string());
        }
        out.extend_from_slice(&bytes[pos..chunk_end]);
        if &bytes[chunk_end..next_pos] != b"\r\n" {
            return Err("tsnet 控制面 chunked 块结尾格式损坏".to_string());
        }
        pos = next_pos;
    }
    String::from_utf8(out).map_err(|_| "tsnet 控制面解码后响应不是有效 UTF-8".to_string())
}

async fn local_control_request(
    addr: SocketAddr,
    secret: &str,
    method: &str,
    path: &str,
    body_json: Option<&str>,
) -> Result<(u16, String), String> {
    if !addr.ip().is_loopback() {
        return Err("拒绝连接非回环控制面地址".to_string());
    }

    let mut stream = tokio::time::timeout(Duration::from_secs(3), TcpStream::connect(addr))
        .await
        .map_err(|_| "连接本机 tsnet 侧车控制面超时".to_string())?
        .map_err(|e| format!("连接本机 tsnet 侧车失败：{e}"))?;

    let payload = body_json.unwrap_or("");
    let req = if body_json.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{CONTROL_SECRET_HEADER}: {secret}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{CONTROL_SECRET_HEADER}: {secret}\r\nConnection: close\r\n\r\n"
        )
    };

    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("写入 tsnet 控制面请求失败：{e}"))?;

    let mut raw = Vec::with_capacity(4096);
    tokio::time::timeout(Duration::from_secs(12), stream.read_to_end(&mut raw))
        .await
        .map_err(|_| "读取 tsnet 控制面响应超时".to_string())?
        .map_err(|e| format!("读取 tsnet 控制面响应失败：{e}"))?;

    let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("tsnet 控制面返回格式损坏".to_string());
    };
    let head = std::str::from_utf8(&raw[..sep])
        .map_err(|_| "tsnet 控制面响应头不是有效 UTF-8".to_string())?;
    let body_bytes = &raw[sep + 4..];
    let status_line = head.lines().next().unwrap_or("");
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("无法解析 tsnet 控制面状态行：{status_line}"))?;

    let decoded_body = if is_chunked_transfer_encoding(head) {
        decode_chunked_body(body_bytes)?
    } else {
        String::from_utf8(body_bytes.to_vec())
            .map_err(|_| "tsnet 控制面响应体不是有效 UTF-8".to_string())?
    };

    Ok((code, decoded_body))
}

fn backend_accepts_direct_network(
    backend_addr: SocketAddr,
    has_managed_session_token: bool,
) -> bool {
    !backend_addr.ip().is_loopback() && !has_managed_session_token
}

fn build_unified_pairing(
    token: &str,
    backend_addr: SocketAddr,
    has_managed_session_token: bool,
    lan_urls: &[String],
    tsnet_status: Option<&SidecarHostStatus>,
    sys_ts: &SystemTailscaleInfo,
    iroh_status: Option<&DesktopP2pHostStatus>,
) -> (Option<String>, Option<String>) {
    if token.trim().len() < 8 {
        return (None, None);
    }

    // Desktop's managed backend binds strictly to 127.0.0.1:<port> with an ephemeral
    // loopback session token. Never write loopback-only/managed backend addresses into
    // `lanUrls` or system Tailscale coordinates, which would otherwise fail 100% with
    // ECONNREFUSED/403 on mobile clients.
    let direct_network_ok =
        backend_accepts_direct_network(backend_addr, has_managed_session_token);
    let effective_lan_urls: Vec<String> = if direct_network_ok {
        lan_urls.to_vec()
    } else {
        Vec::new()
    };

    let tailscale_ticket = if let Some(ts) = tsnet_status.filter(|ts| {
        ts.running && ts.backend_state == "Running" && !ts.tailscale_ips.is_empty()
    }) {
        Some(UnifiedTailscaleTicket {
            hostname: ts.hostname.clone(),
            dns_name: ts.dns_name.clone().filter(|s| !s.is_empty()),
            ips: ts.tailscale_ips.clone(),
            port: ts.listen_port,
            control_url: ts.control_url.clone().filter(|s| !s.is_empty()),
            embedded_tsnet: true,
        })
    } else if direct_network_ok && sys_ts.running && !sys_ts.ips.is_empty() {
        Some(UnifiedTailscaleTicket {
            hostname: sys_ts
                .hostname
                .clone()
                .or_else(current_hostname)
                .unwrap_or_else(|| "portrait-craft-pc".to_string()),
            dns_name: sys_ts.dns_name.clone(),
            ips: sys_ts.ips.clone(),
            port: backend_addr.port(),
            control_url: None,
            embedded_tsnet: false,
        })
    } else {
        None
    };

    let iroh_ticket = iroh_status.and_then(|st| {
        if st.running && !st.endpoint_id.is_empty() {
            Some(UnifiedIrohTicket {
                endpoint_id: st.endpoint_id.clone(),
                relay_url: st.relay_url.clone(),
                direct_addrs: if st.direct_addrs.is_empty() {
                    None
                } else {
                    Some(st.direct_addrs.clone())
                },
            })
        } else {
            None
        }
    });

    if tailscale_ticket.is_none() && iroh_ticket.is_none() && effective_lan_urls.is_empty() {
        return (None, None);
    }

    let ticket = UnifiedPairingTicketV3 {
        v: 3,
        host: current_hostname(),
        token: token.trim().to_string(),
        lan_urls: effective_lan_urls,
        tailscale: tailscale_ticket,
        iroh: iroh_ticket,
    };

    match encode_pcm3_pairing_code(&ticket) {
        Ok(code) => {
            let qr = render_qr_svg_data_url(&code).ok();
            (Some(code), qr)
        }
        Err(_) => (None, None),
    }
}

impl DesktopTsnetHostManager {
    async fn ensure_sidecar_spawned(
        &self,
        binary_path: &Path,
        state_dir: &Path,
        tsnet_config_path: &Path,
        backend_addr: SocketAddr,
        shared_token: &str,
        upstream_admin_token: Option<&str>,
    ) -> Result<(SocketAddr, String), String> {
        let mut guard = self.inner.lock().await;
        if let Some(proc_ref) = guard.as_mut() {
            let still_alive = proc_ref.child.try_wait().ok().flatten().is_none();
            if still_alive
                && proc_ref.access_token == shared_token
                && proc_ref.backend_addr == backend_addr
                && proc_ref.upstream_admin_token.as_deref() == upstream_admin_token
            {
                return Ok((proc_ref.control_addr, proc_ref.control_secret.clone()));
            }
            if still_alive {
                let _ = proc_ref.child.kill();
                let _ = proc_ref.child.wait();
            }
            *guard = None;
        }

        let secret = generate_random_token(48);
        let _ = std::fs::create_dir_all(state_dir);

        let mut cmd = Command::new(binary_path);
        cmd.arg("--state-dir")
            .arg(state_dir)
            .arg("--config-path")
            .arg(tsnet_config_path)
            .arg("--backend-addr")
            .arg(backend_addr.to_string())
            .arg("--watch-stdin=true")
            .env("PORTRAIT_CRAFT_TSNET_SECRET", &secret)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(tok) = upstream_admin_token {
            cmd.env("PORTRAIT_CRAFT_UPSTREAM_ADMIN_TOKEN", tok);
        } else {
            cmd.env_remove("PORTRAIT_CRAFT_UPSTREAM_ADMIN_TOKEN");
        }
        #[cfg(target_os = "windows")]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("启动 portrait-craft-tsnet 侧车失败：{e}"))?;
        let stdin_keepalive = child.stdin.take();
        let stdout = match child.stdout.take() {
            Some(stdout) => stdout,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("无法读取 portrait-craft-tsnet 侧车输出管道".to_string());
            }
        };

        // Read single handshake JSON line off blocking pool with timeout.
        let handshake_line = match tokio::time::timeout(
            Duration::from_secs(8),
            tokio::task::spawn_blocking(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                reader
                    .read_line(&mut line)
                    .map_err(|e| format!("读取 tsnet 侧车握手信息失败：{e}"))?;
                Ok::<String, String>(line)
            }),
        )
        .await
        {
            Ok(Ok(Ok(line))) => line,
            Ok(Ok(Err(err))) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
            Ok(Err(err)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("侧车握手任务异常：{err}"));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("等待 portrait-craft-tsnet 侧车初始化超时（8秒）".to_string());
            }
        };

        let handshake: SidecarHandshake = match serde_json::from_str(handshake_line.trim()) {
            Ok(parsed) => parsed,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("解析 tsnet 侧车握手 JSON 失败：{e}"));
            }
        };

        let host_port = handshake
            .control_url
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches('/');
        let control_addr: SocketAddr = match host_port.parse() {
            Ok(addr) => addr,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("tsnet 侧车返回了非法控制面地址 ({host_port})：{e}"));
            }
        };
        if !control_addr.ip().is_loopback() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("tsnet 侧车控制面必须绑定 127.0.0.1 回环地址".to_string());
        }

        *guard = Some(SidecarProcess {
            child,
            _stdin_keepalive: stdin_keepalive,
            control_addr,
            control_secret: secret.clone(),
            binary_path: binary_path.to_path_buf(),
            state_dir: state_dir.to_path_buf(),
            tsnet_config_path: tsnet_config_path.to_path_buf(),
            access_token: shared_token.to_string(),
            backend_addr,
            upstream_admin_token: upstream_admin_token.map(ToOwned::to_owned),
        });

        Ok((control_addr, secret))
    }

    async fn try_update_sidecar_backend_in_place(
        &self,
        ctrl_addr: SocketAddr,
        ctrl_secret: &str,
        backend_addr: SocketAddr,
        upstream_admin_token: Option<&str>,
    ) -> bool {
        let req_json = serde_json::json!({
            "backendAddr": backend_addr.to_string(),
            "upstreamAdminToken": upstream_admin_token.unwrap_or(""),
            "clearUpstreamToken": upstream_admin_token.is_none(),
        })
        .to_string();

        let Ok((code, _)) = local_control_request(
            ctrl_addr,
            ctrl_secret,
            "POST",
            "/control/update-backend",
            Some(&req_json),
        )
        .await
        else {
            return false;
        };

        if !(200..300).contains(&code) {
            return false;
        }

        let mut guard = self.inner.lock().await;
        if let Some(proc_ref) = guard.as_mut() {
            if proc_ref.control_addr == ctrl_addr {
                proc_ref.backend_addr = backend_addr;
                proc_ref.upstream_admin_token = upstream_admin_token.map(ToOwned::to_owned);
            }
        }
        true
    }

    async fn sync_backend_binding_locked(
        &self,
        backend_addr: SocketAddr,
        upstream_admin_token: Option<String>,
    ) {
        let active_meta = {
            let mut guard = self.inner.lock().await;
            if let Some(proc_ref) = guard.as_mut() {
                if proc_ref.child.try_wait().ok().flatten().is_some() {
                    *guard = None;
                    None
                } else if proc_ref.backend_addr == backend_addr
                    && proc_ref.upstream_admin_token == upstream_admin_token
                {
                    None
                } else {
                    Some((
                        proc_ref.control_addr,
                        proc_ref.control_secret.clone(),
                        proc_ref.binary_path.clone(),
                        proc_ref.state_dir.clone(),
                        proc_ref.tsnet_config_path.clone(),
                        proc_ref.access_token.clone(),
                    ))
                }
            } else {
                None
            }
        };

        let Some((ctrl_addr, ctrl_secret, binary_path, state_dir, tsnet_cfg_path, access_token)) =
            active_meta
        else {
            return;
        };

        if self
            .try_update_sidecar_backend_in_place(
                ctrl_addr,
                &ctrl_secret,
                backend_addr,
                upstream_admin_token.as_deref(),
            )
            .await
        {
            return;
        }

        // Backward-compatible fallback for older sidecar binaries lacking /control/update-backend.
        let was_running = local_control_request(
            ctrl_addr,
            &ctrl_secret,
            "GET",
            "/control/status",
            None,
        )
        .await
        .ok()
        .and_then(|(code, body)| {
            if code == 200 {
                serde_json::from_str::<SidecarHostStatus>(&body).ok()
            } else {
                None
            }
        })
        .map(|st| st.running)
        .unwrap_or(false);

        self.shutdown_locked().await;

        if was_running && binary_path.is_file() {
            if let Ok((new_ctrl_addr, new_ctrl_secret)) = self
                .ensure_sidecar_spawned(
                    &binary_path,
                    &state_dir,
                    &tsnet_cfg_path,
                    backend_addr,
                    &access_token,
                    upstream_admin_token.as_deref(),
                )
                .await
            {
                let persisted = load_persisted_tsnet_config(&tsnet_cfg_path);
                let listen_port = persisted.listen_port.unwrap_or(DEFAULT_TSNET_LISTEN_PORT);
                let req_json = serde_json::json!({
                    "hostname": persisted.hostname.unwrap_or_default(),
                    "controlUrl": persisted.control_url.unwrap_or_default(),
                    "authKey": "",
                    "listenPort": listen_port,
                    "autoStart": Some(persisted.auto_start),
                })
                .to_string();
                let _ = local_control_request(
                    new_ctrl_addr,
                    &new_ctrl_secret,
                    "POST",
                    "/control/start",
                    Some(&req_json),
                )
                .await;
            }
        }
    }

    /// Push the latest managed backend address and loopback session token into any live
    /// tsnet sidecar immediately after backend autostart or restart to avoid 403/502 races.
    pub async fn sync_managed_backend_from_runtime(&self) {
        let _lifecycle = self.lifecycle.lock().await;
        let backend_addr = p2p_host::resolve_local_backend_addr();
        let upstream_admin_token = p2p_host::get_managed_session_token();
        self.sync_backend_binding_locked(backend_addr, upstream_admin_token)
            .await;
    }

    async fn read_status_locked(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let p2p_cfg = load_or_create_config(p2p_config_path)?;
        let (shared_token, using_env_token) = effective_token_for(&p2p_cfg);
        let upstream_admin_token = crate::p2p_host::get_managed_session_token();
        let has_managed_session_token = upstream_admin_token.is_some();
        let tsnet_cfg_path = state_dir.join("portrait-tsnet-host.json");
        sync_shared_token_to_tsnet_config(&tsnet_cfg_path, &shared_token);

        let (discovered_lan_urls, cgnat_ips) = discover_lan_urls_and_cgnat_ips(backend_addr.port());
        let lan_urls = if backend_accepts_direct_network(backend_addr, has_managed_session_token) {
            discovered_lan_urls
        } else {
            Vec::new()
        };
        let sys_ts = probe_system_tailscale(&cgnat_ips);
        let binary_opt = discover_tsnet_sidecar_binary(resource_dir, triple);

        let active_ctrl = {
            let mut guard = self.inner.lock().await;
            if let Some(proc_ref) = guard.as_mut() {
                let still_alive = proc_ref.child.try_wait().ok().flatten().is_none();
                if still_alive
                    && proc_ref.access_token == shared_token
                    && proc_ref.backend_addr == backend_addr
                    && proc_ref.upstream_admin_token == upstream_admin_token
                {
                    Some((
                        proc_ref.control_addr,
                        proc_ref.control_secret.clone(),
                        proc_ref.binary_path.clone(),
                    ))
                } else {
                    if still_alive {
                        let _ = proc_ref.child.kill();
                        let _ = proc_ref.child.wait();
                    }
                    *guard = None;
                    None
                }
            } else {
                None
            }
        };

        if let Some((ctrl_addr, ctrl_secret, bin_path)) = active_ctrl {
            if let Ok((200, body)) =
                local_control_request(ctrl_addr, &ctrl_secret, "GET", "/control/status", None).await
            {
                if let Ok(sidecar) = serde_json::from_str::<SidecarHostStatus>(&body) {
                    let effective_tok = sidecar
                        .access_token
                        .as_deref()
                        .filter(|s| s.len() >= 8)
                        .unwrap_or(&shared_token);
                    let (unified_code, unified_qr) = build_unified_pairing(
                        effective_tok,
                        backend_addr,
                        has_managed_session_token,
                        &lan_urls,
                        Some(&sidecar),
                        &sys_ts,
                        iroh_status,
                    );
                    return Ok(DesktopTsnetHostStatus {
                        sidecar_available: true,
                        sidecar_path: Some(bin_path.to_string_lossy().to_string()),
                        running: sidecar.running,
                        backend_state: sidecar.backend_state,
                        needs_login: sidecar.needs_login,
                        auth_url: sidecar.auth_url.filter(|s| !s.is_empty()),
                        hostname: sidecar.hostname,
                        dns_name: sidecar.dns_name.filter(|s| !s.is_empty()),
                        tailscale_ips: sidecar.tailscale_ips,
                        listen_port: sidecar.listen_port,
                        control_url: sidecar.control_url.filter(|s| !s.is_empty()),
                        backend_addr: sidecar.backend_addr,
                        backend_reachable: sidecar.backend_reachable,
                        auto_start: sidecar.auto_start,
                        using_env_token: sidecar.using_env_token || using_env_token,
                        active_streams: sidecar.active_streams,
                        authenticated_requests: sidecar.authenticated_requests,
                        rejected_attempts: sidecar.rejected_attempts,
                        peers: sidecar.peers,
                        lan_urls,
                        system_tailscale: sys_ts,
                        unified_pairing_code: unified_code,
                        unified_qr_svg_data_url: unified_qr,
                        last_error: sidecar.last_error.filter(|s| !s.is_empty()),
                    });
                }
            }
        }

        let persisted = load_persisted_tsnet_config(&tsnet_cfg_path);
        let (unified_code, unified_qr) = build_unified_pairing(
            &shared_token,
            backend_addr,
            has_managed_session_token,
            &lan_urls,
            None,
            &sys_ts,
            iroh_status,
        );

        Ok(DesktopTsnetHostStatus {
            sidecar_available: binary_opt.is_some(),
            sidecar_path: binary_opt.map(|p| p.to_string_lossy().to_string()),
            running: false,
            backend_state: "Stopped".to_string(),
            needs_login: false,
            auth_url: None,
            hostname: persisted.hostname.unwrap_or_else(|| {
                current_hostname()
                    .map(|h| format!("portrait-{}", h.to_ascii_lowercase()))
                    .unwrap_or_else(|| "portrait-craft-pc".to_string())
            }),
            dns_name: None,
            tailscale_ips: Vec::new(),
            listen_port: persisted.listen_port.unwrap_or(DEFAULT_TSNET_LISTEN_PORT),
            control_url: persisted.control_url,
            backend_addr: backend_addr.to_string(),
            backend_reachable: check_backend_reachable(backend_addr),
            auto_start: persisted.auto_start,
            using_env_token,
            active_streams: 0,
            authenticated_requests: 0,
            rejected_attempts: 0,
            peers: Vec::new(),
            lan_urls,
            system_tailscale: sys_ts,
            unified_pairing_code: unified_code,
            unified_qr_svg_data_url: unified_qr,
            last_error: None,
        })
    }

    async fn status_locked(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let p2p_cfg = load_or_create_config(p2p_config_path)?;
        let (shared_token, _) = effective_token_for(&p2p_cfg);
        let upstream_admin_token = crate::p2p_host::get_managed_session_token();

        let drifted_ctrl = {
            let mut guard = self.inner.lock().await;
            if let Some(proc_ref) = guard.as_mut() {
                let still_alive = proc_ref.child.try_wait().ok().flatten().is_none();
                let token_matches = proc_ref.access_token == shared_token;
                let backend_matches = proc_ref.backend_addr == backend_addr
                    && proc_ref.upstream_admin_token == upstream_admin_token;
                if still_alive && (!token_matches || !backend_matches) {
                    Some((
                        proc_ref.control_addr,
                        proc_ref.control_secret.clone(),
                        token_matches,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some((ctrl_addr, ctrl_secret, token_matches)) = drifted_ctrl {
            let updated_in_place = token_matches
                && self
                    .try_update_sidecar_backend_in_place(
                        ctrl_addr,
                        &ctrl_secret,
                        backend_addr,
                        upstream_admin_token.as_deref(),
                    )
                    .await;
            if !updated_in_place {
                let was_running = local_control_request(
                    ctrl_addr,
                    &ctrl_secret,
                    "GET",
                    "/control/status",
                    None,
                )
                .await
                .ok()
                .and_then(|(code, body)| {
                    if code == 200 {
                        serde_json::from_str::<SidecarHostStatus>(&body).ok()
                    } else {
                        None
                    }
                })
                .map(|st| st.running)
                .unwrap_or(false);

                self.shutdown_locked().await;
                if was_running && discover_tsnet_sidecar_binary(resource_dir, triple).is_some() {
                    if let Ok(rebound) = self
                        .start_locked(
                            resource_dir,
                            triple,
                            state_dir,
                            p2p_config_path,
                            backend_addr,
                            None,
                            iroh_status,
                        )
                        .await
                    {
                        return Ok(rebound);
                    }
                }
            }
        }

        self.read_status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            iroh_status,
        )
        .await
    }

    pub async fn status(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let _lifecycle = self.lifecycle.lock().await;
        self.status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            iroh_status,
        )
        .await
    }

    async fn start_locked(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        options: Option<DesktopTsnetStartOptions>,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let binary_path = discover_tsnet_sidecar_binary(resource_dir, triple).ok_or_else(|| {
            "未找到内嵌 Tailscale 侧车程序 portrait-craft-tsnet，请先编译或安装完整版桌面客户端。".to_string()
        })?;
        let p2p_cfg = load_or_create_config(p2p_config_path)?;
        let (shared_token, _) = effective_token_for(&p2p_cfg);
        let upstream_admin_token = crate::p2p_host::get_managed_session_token();
        let tsnet_cfg_path = state_dir.join("portrait-tsnet-host.json");
        sync_shared_token_to_tsnet_config(&tsnet_cfg_path, &shared_token);

        let (ctrl_addr, ctrl_secret) = self
            .ensure_sidecar_spawned(
                &binary_path,
                state_dir,
                &tsnet_cfg_path,
                backend_addr,
                &shared_token,
                upstream_admin_token.as_deref(),
            )
            .await?;

        let persisted = load_persisted_tsnet_config(&tsnet_cfg_path);
        let listen_port = persisted.listen_port.unwrap_or(DEFAULT_TSNET_LISTEN_PORT);
        let (hostname, control_url, auth_key, auto_start) = match options {
            Some(opts) => (
                opts.hostname
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .or(persisted.hostname)
                    .unwrap_or_default(),
                opts.control_url
                    .map(|s| s.trim().to_string())
                    .or(persisted.control_url)
                    .unwrap_or_default(),
                opts.auth_key.unwrap_or_default(),
                opts.auto_start,
            ),
            None => (
                persisted.hostname.unwrap_or_default(),
                persisted.control_url.unwrap_or_default(),
                String::new(),
                Some(persisted.auto_start),
            ),
        };
        let req_json = serde_json::json!({
            "hostname": hostname,
            "controlUrl": control_url,
            "authKey": auth_key,
            "listenPort": listen_port,
            "autoStart": auto_start,
        })
        .to_string();

        let (code, body) = local_control_request(
            ctrl_addr,
            &ctrl_secret,
            "POST",
            "/control/start",
            Some(&req_json),
        )
        .await?;
        if code != 200 {
            let detail = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get("detail").and_then(|d| d.as_str()).map(ToOwned::to_owned))
                .unwrap_or_else(|| format!("启动内嵌 Tailscale 失败 (HTTP {code})"));
            return Err(detail);
        }

        self.read_status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            iroh_status,
        )
        .await
    }

    pub async fn start(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        options: Option<DesktopTsnetStartOptions>,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let _lifecycle = self.lifecycle.lock().await;
        self.start_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            options,
            iroh_status,
        )
        .await
    }

    pub async fn stop(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        disable_auto_start: Option<bool>,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let _lifecycle = self.lifecycle.lock().await;
        let active_ctrl = {
            let guard = self.inner.lock().await;
            guard
                .as_ref()
                .map(|p| (p.control_addr, p.control_secret.clone()))
        };
        let mut stopped_via_control = false;
        if let Some((ctrl_addr, ctrl_secret)) = active_ctrl {
            let body = serde_json::json!({
                "disableAutoStart": disable_auto_start.unwrap_or(false),
            })
            .to_string();
            if let Ok((status_code, _)) = local_control_request(
                ctrl_addr,
                &ctrl_secret,
                "POST",
                "/control/stop",
                Some(&body),
            )
            .await
            {
                stopped_via_control = (200..300).contains(&status_code);
            }
            if !stopped_via_control {
                self.shutdown_locked().await;
            }
        }
        if disable_auto_start == Some(true) && !stopped_via_control {
            let tsnet_cfg_path = state_dir.join("portrait-tsnet-host.json");
            if tsnet_cfg_path.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&tsnet_cfg_path) {
                    if let Ok(mut parsed) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(obj) = parsed.as_object_mut() {
                            obj.insert("autoStart".to_string(), serde_json::Value::Bool(false));
                            if let Ok(serialized) = serde_json::to_string_pretty(&parsed) {
                                let _ = std::fs::write(&tsnet_cfg_path, serialized);
                            }
                        }
                    }
                }
            }
        }
        self.status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            iroh_status,
        )
        .await
    }

    pub async fn logout(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        iroh_status: Option<&DesktopP2pHostStatus>,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let _lifecycle = self.lifecycle.lock().await;
        let active_ctrl = {
            let mut guard = self.inner.lock().await;
            if let Some(proc_ref) = guard.as_mut() {
                if proc_ref.child.try_wait().ok().flatten().is_none() {
                    Some((proc_ref.control_addr, proc_ref.control_secret.clone()))
                } else {
                    *guard = None;
                    None
                }
            } else {
                None
            }
        };
        let mut logged_out_via_control = false;
        if let Some((ctrl_addr, ctrl_secret)) = active_ctrl {
            if let Ok((status_code, _)) = local_control_request(
                ctrl_addr,
                &ctrl_secret,
                "POST",
                "/control/logout",
                Some("{}"),
            )
            .await
            {
                logged_out_via_control = (200..300).contains(&status_code);
            }
        }
        if !logged_out_via_control {
            self.shutdown_locked().await;
            let ts_state_dir = state_dir.join("tailscale-state");
            if let Err(err) = std::fs::remove_dir_all(&ts_state_dir) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    return Err(format!("清理本地 Tailscale 登录凭证失败：{err}"));
                }
            }
        }
        self.status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            iroh_status,
        )
        .await
    }

    /// Rotate the shared 48-char access token across BOTH embedded Tailscale and backup iroh
    /// so every channel in the `PCM3:` ticket stays synchronized and old devices are revoked.
    pub async fn rotate_shared_token(
        &self,
        resource_dir: Option<&Path>,
        triple: &str,
        state_dir: &Path,
        p2p_config_path: &Path,
        backend_addr: SocketAddr,
        p2p_manager: &p2p_host::DesktopP2pHostManager,
    ) -> Result<DesktopTsnetHostStatus, String> {
        let _lifecycle = self.lifecycle.lock().await;
        // Observe live running state BEFORE rotating the on-disk token.
        let active_ctrl = {
            let mut guard = self.inner.lock().await;
            if let Some(proc_ref) = guard.as_mut() {
                if proc_ref.child.try_wait().ok().flatten().is_none() {
                    Some((proc_ref.control_addr, proc_ref.control_secret.clone()))
                } else {
                    *guard = None;
                    None
                }
            } else {
                None
            }
        };
        let was_running_tsnet = if let Some((ctrl_addr, ctrl_secret)) = active_ctrl {
            local_control_request(ctrl_addr, &ctrl_secret, "GET", "/control/status", None)
                .await
                .ok()
                .and_then(|(code, body)| {
                    if (200..300).contains(&code) {
                        serde_json::from_str::<SidecarHostStatus>(&body).ok()
                    } else {
                        None
                    }
                })
                .map(|st| st.running)
                .unwrap_or(false)
        } else {
            false
        };

        // Rotate iroh's persisted config & live host if running.
        let iroh_after = p2p_manager.rotate_token(p2p_config_path, backend_addr).await?;
        let mut p2p_cfg = load_or_create_config(p2p_config_path)?;
        if p2p_cfg.access_token.trim().len() < 8 {
            p2p_cfg.access_token = generate_random_token(48);
            save_config(p2p_config_path, &p2p_cfg)?;
        }
        let (shared_token, _) = effective_token_for(&p2p_cfg);
        let tsnet_cfg_path = state_dir.join("portrait-tsnet-host.json");
        sync_shared_token_to_tsnet_config(&tsnet_cfg_path, &shared_token);

        self.shutdown_locked().await;
        if was_running_tsnet {
            return self
                .start_locked(
                    resource_dir,
                    triple,
                    state_dir,
                    p2p_config_path,
                    backend_addr,
                    None,
                    Some(&iroh_after),
                )
                .await;
        }

        self.status_locked(
            resource_dir,
            triple,
            state_dir,
            p2p_config_path,
            backend_addr,
            Some(&iroh_after),
        )
        .await
    }

    async fn shutdown_locked(&self) {
        let prev = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(mut proc_ref) = prev {
            let _ = local_control_request(
                proc_ref.control_addr,
                &proc_ref.control_secret,
                "POST",
                "/control/shutdown",
                Some("{}"),
            )
            .await;
            drop(proc_ref._stdin_keepalive);
            let _ = proc_ref.child.kill();
            let _ = proc_ref.child.wait();
        }
    }

    pub async fn shutdown(&self) {
        let _lifecycle = self.lifecycle.lock().await;
        self.shutdown_locked().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_pcm3_unified_ticket_roundtrip() {
        let ticket = UnifiedPairingTicketV3 {
            v: 3,
            host: Some("Studio-RTX4090".to_string()),
            token: "shared_48_char_session_token_0123456789abcdef012".to_string(),
            lan_urls: vec!["http://192.168.1.88:8765".to_string()],
            tailscale: Some(UnifiedTailscaleTicket {
                hostname: "portrait-craft-pc".to_string(),
                dns_name: Some("portrait-craft-pc.tail12345.ts.net".to_string()),
                ips: vec!["100.88.12.34".to_string()],
                port: 8765,
                control_url: Some("https://hs.studio.cn".to_string()),
                embedded_tsnet: true,
            }),
            iroh: Some(UnifiedIrohTicket {
                endpoint_id: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .to_string(),
                relay_url: Some("https://relay.example.com/".to_string()),
                direct_addrs: Some(vec!["192.168.1.88:51234".to_string()]),
            }),
        };

        let code = encode_pcm3_pairing_code(&ticket).expect("encode PCM3");
        assert!(code.starts_with(PCM3_PAIRING_PREFIX));

        let decoded = decode_pcm3_pairing_code(&code).expect("decode PCM3");
        assert_eq!(decoded, ticket);

        let qr = render_qr_svg_data_url(&code).expect("render PCM3 QR");
        assert!(qr.starts_with("data:image/svg+xml;base64,"));
    }

    #[test]
    fn classifies_tailscale_cgnat_range_accurately() {
        assert!(is_tailscale_cgnat_v4(Ipv4Addr::new(100, 64, 0, 1)));
        assert!(is_tailscale_cgnat_v4(Ipv4Addr::new(100, 127, 255, 254)));
        assert!(!is_tailscale_cgnat_v4(Ipv4Addr::new(100, 63, 255, 255)));
        assert!(!is_tailscale_cgnat_v4(Ipv4Addr::new(100, 128, 0, 1)));
        assert!(!is_tailscale_cgnat_v4(Ipv4Addr::new(192, 168, 1, 10)));
    }

    #[test]
    fn resolves_tsnet_sidecar_candidates_for_windows_and_macos() {
        assert_eq!(
            tsnet_sidecar_candidate_filenames("x86_64-pc-windows-msvc", true),
            vec![
                "portrait-craft-tsnet.exe".to_string(),
                "portrait-craft-tsnet-x86_64-pc-windows-msvc.exe".to_string(),
            ]
        );
        assert_eq!(
            tsnet_sidecar_candidate_filenames("aarch64-apple-darwin", false),
            vec![
                "portrait-craft-tsnet".to_string(),
                "portrait-craft-tsnet-aarch64-apple-darwin".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn local_control_client_refuses_non_loopback_target() {
        let remote: SocketAddr = "8.8.8.8:8765".parse().unwrap();
        let err = local_control_request(remote, "secret", "GET", "/control/status", None)
            .await
            .expect_err("must reject non-loopback");
        assert!(err.contains("非回环"));
    }

    #[tokio::test]
    async fn spawns_and_supervises_real_tsnet_sidecar_when_present() {
        let triple = if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            "x86_64-pc-windows-msvc"
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            "aarch64-apple-darwin"
        } else {
            "x86_64-unknown-linux-gnu"
        };
        let Some(bin) = discover_tsnet_sidecar_binary(None, triple) else {
            // Sidecar binary not built in this environment; skip live spawn check.
            return;
        };

        let suffix = generate_random_token(10);
        let temp_dir = std::env::temp_dir().join(format!("pc-tsnet-host-test-{suffix}"));
        let p2p_cfg = temp_dir.join("p2p.json");
        let tsnet_cfg = temp_dir.join("portrait-tsnet-host.json");
        let backend_addr: SocketAddr = "127.0.0.1:8765".parse().unwrap();
        let p2p_state = load_or_create_config(&p2p_cfg).expect("create test p2p config");
        let (shared_token, _) = effective_token_for(&p2p_state);
        sync_shared_token_to_tsnet_config(&tsnet_cfg, &shared_token);

        let mgr = DesktopTsnetHostManager::default();
        let (ctrl_addr, ctrl_secret) = mgr
            .ensure_sidecar_spawned(
                &bin,
                &temp_dir,
                &tsnet_cfg,
                backend_addr,
                &shared_token,
                None,
            )
            .await
            .expect("spawn real tsnet sidecar");
        assert!(ctrl_addr.ip().is_loopback());

        // Missing/wrong secret must be rejected with 403.
        let (bad_code, _) =
            local_control_request(ctrl_addr, "wrong_secret", "GET", "/control/status", None)
                .await
                .expect("request with wrong secret");
        assert_eq!(bad_code, 403);

        // Status via manager should return structured status with valid PCM3 or idle metadata.
        let st = mgr
            .status(None, triple, &temp_dir, &p2p_cfg, backend_addr, None)
            .await
            .expect("query status from live sidecar");
        assert!(st.sidecar_available);
        assert_eq!(st.backend_state, "Stopped");
        assert!(!ctrl_secret.is_empty());

        mgr.shutdown().await;
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn decodes_http_chunked_control_response_body() {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked";
        assert!(is_chunked_transfer_encoding(head));
        let body = b"b\r\n{\"running\":\r\n5\r\ntrue}\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(body).unwrap(), "{\"running\":true}");

        // Split 3-byte UTF-8 Chinese character ("影" = E5 BD B1) across two chunk boundaries.
        let mut split_utf8 = Vec::new();
        split_utf8.extend_from_slice(b"b\r\n{\"host\":\"\xE5\xBD\r\n");
        split_utf8.extend_from_slice(b"3\r\n\xB1\"}\r\n0\r\n\r\n");
        assert_eq!(decode_chunked_body(&split_utf8).unwrap(), "{\"host\":\"影\"}");

        // Huge hex chunk length must fail cleanly without arithmetic overflow.
        let overflow = b"ffffffffffffffff\r\nabc\r\n0\r\n\r\n";
        assert!(decode_chunked_body(overflow).is_err());
    }

    #[test]
    fn omits_fake_lan_and_system_tailscale_for_loopback_managed_backend() {
        let token = "shared_48_char_session_token_0123456789abcdef012";
        let loopback_backend: SocketAddr = "127.0.0.1:18765".parse().unwrap();
        let fake_lan = vec!["http://192.168.1.88:18765".to_string()];
        let sys_ts = SystemTailscaleInfo {
            installed: true,
            running: true,
            hostname: Some("studio-pc".to_string()),
            dns_name: Some("studio-pc.tail99.ts.net".to_string()),
            ips: vec!["100.88.12.34".to_string()],
        };

        // 1. Loopback managed backend with neither embedded tsnet nor iroh running -> no fake PCM3 code.
        let (code_none, qr_none) = build_unified_pairing(
            token,
            loopback_backend,
            true,
            &fake_lan,
            None,
            &sys_ts,
            None,
        );
        assert!(code_none.is_none());
        assert!(qr_none.is_none());

        // 2. Loopback managed backend with embedded tsnet Running -> only real embedded tsnet coordinate, empty lanUrls.
        let sidecar = SidecarHostStatus {
            running: true,
            backend_state: "Running".to_string(),
            needs_login: false,
            auth_url: None,
            hostname: "portrait-studio".to_string(),
            dns_name: Some("portrait-studio.tail99.ts.net".to_string()),
            tailscale_ips: vec!["100.90.10.22".to_string()],
            listen_port: 8765,
            control_url: None,
            backend_addr: loopback_backend.to_string(),
            backend_reachable: true,
            auto_start: true,
            using_env_token: false,
            access_token: Some(token.to_string()),
            active_streams: 0,
            authenticated_requests: 0,
            rejected_attempts: 0,
            peers: Vec::new(),
            last_error: None,
        };
        let (code_ts, _) = build_unified_pairing(
            token,
            loopback_backend,
            true,
            &fake_lan,
            Some(&sidecar),
            &sys_ts,
            None,
        );
        let decoded = decode_pcm3_pairing_code(code_ts.as_deref().expect("embedded tsnet PCM3"))
            .expect("decode embedded tsnet PCM3");
        assert!(decoded.lan_urls.is_empty());
        let ts_ticket = decoded.tailscale.expect("tailscale ticket");
        assert!(ts_ticket.embedded_tsnet);
        assert_eq!(ts_ticket.ips, vec!["100.90.10.22".to_string()]);
        assert_eq!(ts_ticket.port, 8765);

        // 3. Explicitly non-loopback unmanaged backend -> direct LAN & system Tailscale fallback allowed.
        let external_lan_backend: SocketAddr = "192.168.1.88:8765".parse().unwrap();
        let (code_ext, _) = build_unified_pairing(
            token,
            external_lan_backend,
            false,
            &["http://192.168.1.88:8765".to_string()],
            None,
            &sys_ts,
            None,
        );
        let decoded_ext = decode_pcm3_pairing_code(code_ext.as_deref().expect("external PCM3"))
            .expect("decode external PCM3");
        assert_eq!(decoded_ext.lan_urls, vec!["http://192.168.1.88:8765".to_string()]);
        let ext_ts = decoded_ext.tailscale.expect("system tailscale fallback");
        assert!(!ext_ts.embedded_tsnet);
        assert_eq!(ext_ts.port, 8765);
    }
}
