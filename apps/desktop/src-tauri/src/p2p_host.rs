//! Built-in QUIC P2P NAT hole-punching host for Portrait Craft Desktop.
//!
//! Protocol-compatible with `apps/mobile/src-tauri/src/p2p_tunnel.rs`:
//! - ALPN: `portrait-craft/p2p-http/1`
//! - Stream preamble: `PCM2` (4B) + token_len (2B BE, 8..=512) + UTF-8 token verified in
//!   constant time BEFORE touching local `127.0.0.1:8765`.
//! - Pairing code: `PCM2:<base64url(json)>` + high-contrast SVG QR code rendered in pure Rust.

use iroh::endpoint::{presets, Connection};
use iroh::{Endpoint, RelayMode, RelayUrl, SecretKey, Watcher};
use qrcodegen::{QrCode, QrCodeEcc};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

pub const P2P_HTTP_TUNNEL_ALPN: &[u8] = b"portrait-craft/p2p-http/1";
pub const PCM2_PAIRING_PREFIX: &str = "PCM2:";
const STREAM_AUTH_MAGIC: &[u8; 4] = b"PCM2";
const MIN_TOKEN_LEN: usize = 8;
const MAX_TOKEN_LEN: usize = 512;
const FORBIDDEN_HTTP_RESPONSE: &[u8] = b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 45\r\nConnection: close\r\n\r\n{\"detail\":\"P2P tunnel authentication failed\"}";
const BAD_GATEWAY_HTTP_RESPONSE: &[u8] = b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: 47\r\nConnection: close\r\n\r\n{\"detail\":\"P2P tunnel upstream is unreachable\"}";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct P2pPairingTicket {
    pub v: u8,
    pub endpoint_id: String,
    pub token: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relay_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direct_addrs: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedDesktopP2pConfig {
    pub secret_key_hex: String,
    pub access_token: String,
    #[serde(default)]
    pub auto_start: bool,
    #[serde(default)]
    pub custom_relay_url: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopP2pStartOptions {
    #[serde(default)]
    pub custom_relay_url: Option<String>,
    #[serde(default)]
    pub auto_start: Option<bool>,
    #[serde(default)]
    pub disable_relay: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopP2pHostStatus {
    pub running: bool,
    pub endpoint_id: String,
    pub pairing_code: Option<String>,
    pub qr_svg_data_url: Option<String>,
    pub relay_url: Option<String>,
    pub custom_relay_url: Option<String>,
    pub direct_addrs: Vec<String>,
    pub backend_addr: String,
    pub backend_reachable: bool,
    pub auto_start: bool,
    pub using_env_token: bool,
    pub active_streams: usize,
    pub authenticated_requests: u64,
    pub rejected_attempts: u64,
}

#[derive(Default)]
struct HostMetrics {
    active_streams: AtomicUsize,
    authenticated_requests: AtomicU64,
    rejected_attempts: AtomicU64,
}

struct ActiveStreamGuard {
    metrics: Arc<HostMetrics>,
}

impl ActiveStreamGuard {
    fn enter(metrics: Arc<HostMetrics>) -> Self {
        metrics.active_streams.fetch_add(1, Ordering::Relaxed);
        Self { metrics }
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        self.metrics.active_streams.fetch_sub(1, Ordering::Relaxed);
    }
}

struct ActiveDesktopHost {
    endpoint: Endpoint,
    ticket: P2pPairingTicket,
    pairing_code: String,
    qr_svg_data_url: String,
    custom_relay_url: Option<String>,
    accept_task: JoinHandle<()>,
    metrics: Arc<HostMetrics>,
}

/// Thread-safe Tauri managed state controlling the desktop P2P hole-punching host.
#[derive(Default)]
pub struct DesktopP2pHostManager {
    inner: Mutex<Option<ActiveDesktopHost>>,
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err("持久化私钥长度异常（应为 64 位十六进制）".to_string());
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in trimmed.as_bytes().chunks(2).enumerate() {
        let hi = (chunk[0] as char)
            .to_digit(16)
            .ok_or_else(|| "私钥包含非法字符".to_string())?;
        let lo = (chunk[1] as char)
            .to_digit(16)
            .ok_or_else(|| "私钥包含非法字符".to_string())?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

fn generate_random_token(len: usize) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut rng = rand::rng();
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        let idx = rng.random_range(0..ALPHABET.len());
        out.push(ALPHABET[idx] as char);
    }
    out
}

fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        }
    }
    out
}

fn base64_standard_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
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

pub fn encode_pcm2_pairing_code(ticket: &P2pPairingTicket) -> Result<String, String> {
    let json = serde_json::to_vec(ticket).map_err(|e| format!("序列化 PCM2 配对码失败：{e}"))?;
    Ok(format!("{PCM2_PAIRING_PREFIX}{}", base64url_encode(&json)))
}

/// Render a crisp high-contrast SVG QR code as a safe `data:image/svg+xml;base64,...` URL.
pub fn render_qr_svg_data_url(text: &str) -> Result<String, String> {
    let qr = QrCode::encode_text(text, QrCodeEcc::Medium)
        .map_err(|e| format!("生成配对二维码失败：{e:?}"))?;
    let size = qr.size();
    let border: i32 = 3;
    let total = size + border * 2;
    let mut path = String::with_capacity((size * size) as usize * 6);
    for y in 0..size {
        for x in 0..size {
            if qr.get_module(x, y) {
                let _ = write!(path, "M{},{}h1v1h-1z", x + border, y + border);
            }
        }
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total} {total}\" shape-rendering=\"crispEdges\"><rect width=\"100%\" height=\"100%\" fill=\"#FFFFFF\"/><path d=\"{path}\" fill=\"#0E0F11\"/></svg>"
    );
    Ok(format!(
        "data:image/svg+xml;base64,{}",
        base64_standard_encode(svg.as_bytes())
    ))
}

fn parse_optional_relay_url(raw: Option<&str>) -> Result<Option<RelayUrl>, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(url) => RelayUrl::from_str(url)
            .map(Some)
            .map_err(|e| format!("无效的自定义中继 URL ({url})：{e}")),
        None => Ok(None),
    }
}

fn check_backend_reachable(addr: SocketAddr) -> bool {
    StdTcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

pub fn resolve_local_backend_addr() -> SocketAddr {
    if let Ok(raw) = env::var("PORTRAIT_CRAFT_API_URL") {
        let trimmed = raw
            .trim()
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let host_port = trimmed.split('/').next().unwrap_or("");
        if let Ok(sock) = host_port.parse::<SocketAddr>() {
            return sock;
        }
        if let Some(port_str) = host_port.strip_prefix("localhost:") {
            if let Ok(port) = port_str.parse::<u16>() {
                return SocketAddr::from(([127, 0, 0, 1], port));
            }
        }
    }
    SocketAddr::from(([127, 0, 0, 1], 8765))
}

pub fn load_or_create_config(path: &Path) -> Result<PersistedDesktopP2pConfig, String> {
    if path.is_file() {
        let raw = fs::read_to_string(path).map_err(|e| format!("读取 P2P 配置失败：{e}"))?;
        let parsed: PersistedDesktopP2pConfig =
            serde_json::from_str(&raw).map_err(|e| format!("解析 P2P 配置失败：{e}"))?;
        let _ = decode_hex_32(&parsed.secret_key_hex)?;
        if parsed.access_token.trim().len() >= MIN_TOKEN_LEN {
            return Ok(parsed);
        }
    }

    let mut rng = rand::rng();
    let secret_bytes: [u8; 32] = rng.random();
    let cfg = PersistedDesktopP2pConfig {
        secret_key_hex: encode_hex(&secret_bytes),
        access_token: generate_random_token(48),
        auto_start: false,
        custom_relay_url: None,
    };
    save_config(path, &cfg)?;
    Ok(cfg)
}

pub fn save_config(path: &Path, cfg: &PersistedDesktopP2pConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("创建 P2P 配置目录失败：{e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| format!("序列化配置失败：{e}"))?;
    fs::write(path, json).map_err(|e| format!("写入 P2P 配置失败：{e}"))
}

pub fn should_autostart_from_disk(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<PersistedDesktopP2pConfig>(&raw).ok())
        .map(|cfg| cfg.auto_start)
        .unwrap_or(false)
}

fn effective_token_for(cfg: &PersistedDesktopP2pConfig) -> (String, bool) {
    if let Ok(env_tok) = env::var("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN") {
        let trimmed = env_tok.trim();
        if (MIN_TOKEN_LEN..=MAX_TOKEN_LEN).contains(&trimmed.len()) {
            return (trimmed.to_string(), true);
        }
    }
    (cfg.access_token.trim().to_string(), false)
}

fn endpoint_id_from_config(cfg: &PersistedDesktopP2pConfig) -> Result<String, String> {
    let bytes = decode_hex_32(&cfg.secret_key_hex)?;
    Ok(SecretKey::from_bytes(&bytes).public().to_string())
}

fn current_hostname() -> Option<String> {
    env::var("COMPUTERNAME")
        .or_else(|_| env::var("HOSTNAME"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

impl DesktopP2pHostManager {
    pub async fn status(
        &self,
        config_path: &Path,
        backend_addr: SocketAddr,
    ) -> Result<DesktopP2pHostStatus, String> {
        let cfg = load_or_create_config(config_path)?;
        let (_, using_env_token) = effective_token_for(&cfg);
        let backend_reachable = check_backend_reachable(backend_addr);

        let guard = self.inner.lock().await;
        if let Some(active) = guard.as_ref() {
            return Ok(DesktopP2pHostStatus {
                running: true,
                endpoint_id: active.ticket.endpoint_id.clone(),
                pairing_code: Some(active.pairing_code.clone()),
                qr_svg_data_url: Some(active.qr_svg_data_url.clone()),
                relay_url: active.ticket.relay_url.clone(),
                custom_relay_url: active.custom_relay_url.clone(),
                direct_addrs: active.ticket.direct_addrs.clone().unwrap_or_default(),
                backend_addr: backend_addr.to_string(),
                backend_reachable,
                auto_start: cfg.auto_start,
                using_env_token,
                active_streams: active.metrics.active_streams.load(Ordering::Relaxed),
                authenticated_requests: active
                    .metrics
                    .authenticated_requests
                    .load(Ordering::Relaxed),
                rejected_attempts: active.metrics.rejected_attempts.load(Ordering::Relaxed),
            });
        }

        Ok(DesktopP2pHostStatus {
            running: false,
            endpoint_id: endpoint_id_from_config(&cfg)?,
            pairing_code: None,
            qr_svg_data_url: None,
            relay_url: None,
            custom_relay_url: cfg.custom_relay_url,
            direct_addrs: Vec::new(),
            backend_addr: backend_addr.to_string(),
            backend_reachable,
            auto_start: cfg.auto_start,
            using_env_token,
            active_streams: 0,
            authenticated_requests: 0,
            rejected_attempts: 0,
        })
    }

    pub async fn start(
        &self,
        config_path: &Path,
        backend_addr: SocketAddr,
        options: Option<DesktopP2pStartOptions>,
    ) -> Result<DesktopP2pHostStatus, String> {
        let mut cfg = load_or_create_config(config_path)?;
        let opts = options.unwrap_or_default();

        if let Some(auto) = opts.auto_start {
            cfg.auto_start = auto;
        }
        if let Some(raw_relay) = opts.custom_relay_url {
            let trimmed = raw_relay.trim();
            if trimmed.is_empty() {
                cfg.custom_relay_url = None;
            } else {
                let parsed = parse_optional_relay_url(Some(trimmed))?;
                cfg.custom_relay_url = parsed.map(|u| u.to_string());
            }
        }
        save_config(config_path, &cfg)?;

        let disable_relay = opts.disable_relay.unwrap_or(false);
        let custom_relay = parse_optional_relay_url(cfg.custom_relay_url.as_deref())?;
        let secret_bytes = decode_hex_32(&cfg.secret_key_hex)?;
        let (access_token, using_env_token) = effective_token_for(&cfg);

        // Cleanly stop any previous host instance before binding a fresh endpoint.
        self.shutdown().await;

        let secret_key = SecretKey::from_bytes(&secret_bytes);
        let endpoint = if disable_relay {
            Endpoint::builder(presets::Minimal)
                .secret_key(secret_key)
                .relay_mode(RelayMode::Disabled)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("启动本地 P2P 测试宿主失败：{e}"))?
        } else if let Some(ref relay) = custom_relay {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .relay_mode(RelayMode::custom([relay.clone()]))
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("启动自定义中继 P2P 宿主失败：{e}"))?
        } else {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("启动桌面端 P2P 打洞宿主失败：{e}"))?
        };

        if !disable_relay {
            let _ = tokio::time::timeout(Duration::from_secs(4), endpoint.online()).await;
        }

        let current_addr = endpoint.watch_addr().get();
        let relay_url = custom_relay
            .map(|r| r.to_string())
            .or_else(|| current_addr.relay_urls().next().map(|r| r.to_string()));
        let mut direct_addrs: Vec<String> = current_addr
            .ip_addrs()
            .map(|addr| addr.to_string())
            .collect();
        direct_addrs.sort();
        direct_addrs.dedup();

        let ticket = P2pPairingTicket {
            v: 2,
            endpoint_id: endpoint.id().to_string(),
            token: access_token.clone(),
            relay_url: relay_url.clone(),
            direct_addrs: if direct_addrs.is_empty() {
                None
            } else {
                Some(direct_addrs.clone())
            },
            host: current_hostname(),
        };
        let pairing_code = encode_pcm2_pairing_code(&ticket)?;
        let qr_svg_data_url = render_qr_svg_data_url(&pairing_code)?;

        let metrics = Arc::new(HostMetrics::default());
        let accept_ep = endpoint.clone();
        let expected_token = Arc::new(access_token);
        let loop_metrics = metrics.clone();
        let accept_task = tokio::spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let tok = expected_token.clone();
                let m = loop_metrics.clone();
                tokio::spawn(async move {
                    if let Ok(conn) = incoming.await {
                        handle_host_connection(conn, backend_addr, tok, m).await;
                    }
                });
            }
        });

        let active = ActiveDesktopHost {
            endpoint,
            ticket,
            pairing_code: pairing_code.clone(),
            qr_svg_data_url: qr_svg_data_url.clone(),
            custom_relay_url: cfg.custom_relay_url.clone(),
            accept_task,
            metrics,
        };
        {
            let mut guard = self.inner.lock().await;
            *guard = Some(active);
        }

        Ok(DesktopP2pHostStatus {
            running: true,
            endpoint_id: endpoint_id_from_config(&cfg)?,
            pairing_code: Some(pairing_code),
            qr_svg_data_url: Some(qr_svg_data_url),
            relay_url,
            custom_relay_url: cfg.custom_relay_url,
            direct_addrs,
            backend_addr: backend_addr.to_string(),
            backend_reachable: check_backend_reachable(backend_addr),
            auto_start: cfg.auto_start,
            using_env_token,
            active_streams: 0,
            authenticated_requests: 0,
            rejected_attempts: 0,
        })
    }

    pub async fn stop(
        &self,
        config_path: &Path,
        backend_addr: SocketAddr,
        disable_auto_start: Option<bool>,
    ) -> Result<DesktopP2pHostStatus, String> {
        self.shutdown().await;
        if disable_auto_start == Some(true) {
            let mut cfg = load_or_create_config(config_path)?;
            cfg.auto_start = false;
            save_config(config_path, &cfg)?;
        }
        self.status(config_path, backend_addr).await
    }

    pub async fn rotate_token(
        &self,
        config_path: &Path,
        backend_addr: SocketAddr,
    ) -> Result<DesktopP2pHostStatus, String> {
        let mut cfg = load_or_create_config(config_path)?;
        cfg.access_token = generate_random_token(48);
        save_config(config_path, &cfg)?;

        let was_running = self.inner.lock().await.is_some();
        if was_running {
            return self.start(config_path, backend_addr, None).await;
        }
        self.status(config_path, backend_addr).await
    }

    pub async fn shutdown(&self) {
        let previous = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(active) = previous {
            active.accept_task.abort();
            active.endpoint.close().await;
        }
    }
}

async fn handle_host_connection(
    conn: Connection,
    backend_addr: SocketAddr,
    expected_token: Arc<String>,
    metrics: Arc<HostMetrics>,
) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        let tok = expected_token.clone();
        let m = metrics.clone();
        tokio::spawn(async move {
            handle_host_bi_stream(send, recv, backend_addr, &tok, m).await;
        });
    }
}

async fn handle_host_bi_stream(
    mut quic_send: iroh::endpoint::SendStream,
    mut quic_recv: iroh::endpoint::RecvStream,
    backend_addr: SocketAddr,
    expected_token: &str,
    metrics: Arc<HostMetrics>,
) {
    let auth_ok = tokio::time::timeout(Duration::from_secs(5), async {
        let mut header = [0u8; 6];
        if quic_recv.read_exact(&mut header).await.is_err() {
            return false;
        }
        if &header[0..4] != STREAM_AUTH_MAGIC {
            return false;
        }
        let len = u16::from_be_bytes([header[4], header[5]]) as usize;
        if !(MIN_TOKEN_LEN..=MAX_TOKEN_LEN).contains(&len) {
            return false;
        }
        let mut supplied = vec![0u8; len];
        if quic_recv.read_exact(&mut supplied).await.is_err() {
            return false;
        }
        constant_time_eq(&supplied, expected_token.as_bytes())
    })
    .await
    .unwrap_or(false);

    if !auth_ok {
        metrics.rejected_attempts.fetch_add(1, Ordering::Relaxed);
        let _ = quic_send.write_all(FORBIDDEN_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

    metrics
        .authenticated_requests
        .fetch_add(1, Ordering::Relaxed);
    let _guard = ActiveStreamGuard::enter(metrics);

    let backend_stream = match TcpStream::connect(backend_addr).await {
        Ok(s) => s,
        Err(_) => {
            let _ = quic_send.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
            let _ = quic_send.finish();
            return;
        }
    };
    let _ = backend_stream.set_nodelay(true);
    let (mut backend_read, mut backend_write) = backend_stream.into_split();

    let from_client = async move {
        let res = tokio::io::copy(&mut quic_recv, &mut backend_write).await;
        let _ = backend_write.shutdown().await;
        res
    };
    let to_client = async move {
        let res = tokio::io::copy(&mut backend_read, &mut quic_send).await;
        let _ = quic_send.finish();
        res
    };
    let _ = tokio::join!(from_client, to_client);
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{EndpointAddr, EndpointId, TransportAddr};
    use std::path::PathBuf;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    fn temp_config_path(tag: &str) -> PathBuf {
        let suffix: u64 = rand::rng().random();
        env::temp_dir().join(format!("portrait-craft-p2p-test-{tag}-{suffix}.json"))
    }

    #[test]
    fn encodes_pcm2_and_renders_valid_svg_qr_data_url() {
        let secret = SecretKey::from_bytes(&rand::rng().random());
        let ticket = P2pPairingTicket {
            v: 2,
            endpoint_id: secret.public().to_string(),
            token: "desktop_host_secret_token_0123456789".to_string(),
            relay_url: Some("https://relay.example.com/".to_string()),
            direct_addrs: Some(vec!["127.0.0.1:4433".to_string()]),
            host: Some("Studio-PC".to_string()),
        };
        let code = encode_pcm2_pairing_code(&ticket).expect("encode PCM2");
        assert!(code.starts_with(PCM2_PAIRING_PREFIX));

        let data_url = render_qr_svg_data_url(&code).expect("render QR SVG");
        assert!(data_url.starts_with("data:image/svg+xml;base64,"));
        assert!(data_url.len() > 200);
    }

    #[tokio::test]
    async fn persists_stable_endpoint_id_and_rotates_token() {
        let path = temp_config_path("persist");
        let manager = DesktopP2pHostManager::default();
        let backend_addr = SocketAddr::from(([127, 0, 0, 1], 8765));

        let first = manager
            .status(&path, backend_addr)
            .await
            .expect("first status");
        let second = manager
            .status(&path, backend_addr)
            .await
            .expect("second status");
        assert_eq!(first.endpoint_id, second.endpoint_id);
        assert!(!first.running);

        let before_cfg = load_or_create_config(&path).expect("read before");
        let _ = manager
            .rotate_token(&path, backend_addr)
            .await
            .expect("rotate token");
        let after_cfg = load_or_create_config(&path).expect("read after");
        assert_eq!(before_cfg.secret_key_hex, after_cfg.secret_key_hex);
        assert_ne!(before_cfg.access_token, after_cfg.access_token);

        let _ = fs::remove_file(&path);
    }

    #[tokio::test]
    async fn forwards_authenticated_quic_http_and_rejects_bad_token() {
        let path = temp_config_path("e2e");
        let mock_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock backend");
        let mock_addr = mock_listener.local_addr().expect("mock addr");
        let mock_task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = mock_listener.accept().await {
                tokio::spawn(async move {
                    let mut req_buf = vec![0u8; 1024];
                    let _ = stream.read(&mut req_buf).await;
                    let body = r#"{"ok":true,"host":"desktop"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        let manager = DesktopP2pHostManager::default();
        let started = manager
            .start(
                &path,
                mock_addr,
                Some(DesktopP2pStartOptions {
                    custom_relay_url: None,
                    auto_start: Some(false),
                    disable_relay: Some(true),
                }),
            )
            .await
            .expect("start desktop P2P host");

        assert!(started.running);
        assert!(started.pairing_code.as_deref().unwrap_or("").starts_with("PCM2:"));
        assert!(started
            .qr_svg_data_url
            .as_deref()
            .unwrap_or("")
            .starts_with("data:image/svg+xml;base64,"));

        let cfg = load_or_create_config(&path).expect("load cfg");
        let (expected_token, _) = effective_token_for(&cfg);

        // Dial from a client iroh Endpoint directly using the host's direct_addrs.
        let client_ep = Endpoint::builder(presets::Minimal)
            .relay_mode(RelayMode::Disabled)
            .bind()
            .await
            .expect("bind client endpoint");
        let target_id = EndpointId::from_str(&started.endpoint_id).expect("valid endpoint id");
        let addrs: Vec<TransportAddr> = started
            .direct_addrs
            .iter()
            .filter_map(|s| s.parse::<SocketAddr>().ok().map(TransportAddr::Ip))
            .collect();
        let conn = client_ep
            .connect(EndpointAddr::from_parts(target_id, addrs), P2P_HTTP_TUNNEL_ALPN)
            .await
            .expect("client connect to desktop host");

        // 1. Valid token stream -> 200 OK
        let (mut send, mut recv) = conn.open_bi().await.expect("open valid bi");
        let mut header = [0u8; 6];
        header[0..4].copy_from_slice(STREAM_AUTH_MAGIC);
        header[4..6].copy_from_slice(&(expected_token.len() as u16).to_be_bytes());
        send.write_all(&header).await.expect("write header");
        send.write_all(expected_token.as_bytes())
            .await
            .expect("write token");
        send.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .expect("write http");
        let _ = send.finish();
        let ok_bytes = recv.read_to_end(8192).await.expect("read 200");
        let ok_text = String::from_utf8_lossy(&ok_bytes);
        assert!(ok_text.starts_with("HTTP/1.1 200 OK"), "got: {ok_text}");
        assert!(ok_text.contains(r#""host":"desktop""#));

        // 2. Wrong token stream -> 403 Forbidden
        let (mut bad_send, mut bad_recv) = conn.open_bi().await.expect("open bad bi");
        let wrong = "invalid_token_000000000000000000";
        let mut bad_header = [0u8; 6];
        bad_header[0..4].copy_from_slice(STREAM_AUTH_MAGIC);
        bad_header[4..6].copy_from_slice(&(wrong.len() as u16).to_be_bytes());
        bad_send.write_all(&bad_header).await.expect("write bad header");
        bad_send
            .write_all(wrong.as_bytes())
            .await
            .expect("write bad token");
        let _ = bad_send.finish();
        let err_bytes = bad_recv.read_to_end(4096).await.expect("read 403");
        let err_text = String::from_utf8_lossy(&err_bytes);
        assert!(
            err_text.starts_with("HTTP/1.1 403 Forbidden"),
            "expected 403, got: {err_text}"
        );

        let after = manager
            .status(&path, mock_addr)
            .await
            .expect("status after calls");
        assert_eq!(after.authenticated_requests, 1);
        assert_eq!(after.rejected_attempts, 1);

        client_ep.close().await;
        manager.shutdown().await;
        mock_task.abort();
        let _ = fs::remove_file(&path);
    }
}
