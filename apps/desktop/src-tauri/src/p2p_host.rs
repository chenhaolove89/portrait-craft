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
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Duration;

static ACTIVE_BACKEND_PORT: AtomicU16 = AtomicU16::new(super::LOCAL_BACKEND_PORT);
static LOCAL_SESSION_TOKEN: OnceLock<StdMutex<Option<String>>> = OnceLock::new();

pub fn set_managed_backend_binding(port: u16, session_token: Option<String>) {
    ACTIVE_BACKEND_PORT.store(port, Ordering::SeqCst);
    let slot = LOCAL_SESSION_TOKEN.get_or_init(|| StdMutex::new(None));
    if let Ok(mut guard) = slot.lock() {
        *guard = session_token;
    }
}

pub fn get_managed_session_token() -> Option<String> {
    let slot = LOCAL_SESSION_TOKEN.get_or_init(|| StdMutex::new(None));
    slot.lock().ok().and_then(|g| g.clone())
}
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

pub const P2P_HTTP_TUNNEL_ALPN: &[u8] = b"portrait-craft/p2p-http/1";
pub const PCM2_PAIRING_PREFIX: &str = "PCM2:";
const STREAM_AUTH_MAGIC: &[u8; 4] = b"PCM2";
const MIN_TOKEN_LEN: usize = 8;
const MAX_TOKEN_LEN: usize = 512;
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const FORBIDDEN_HTTP_RESPONSE: &[u8] = b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 45\r\nConnection: close\r\n\r\n{\"detail\":\"P2P tunnel authentication failed\"}";
const FORBIDDEN_ROUTE_HTTP_RESPONSE: &[u8] = b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 73\r\nConnection: close\r\n\r\n{\"detail\":\"Route is outside mobile P2P scope; desktop management denied\"}";
const BAD_REQUEST_HTTP_RESPONSE: &[u8] = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{\"detail\":\"Malformed P2P tunneled request\"}";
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
    lifecycle: Mutex<()>,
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
        return Err("native.keyLength".to_string());
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in trimmed.as_bytes().chunks(2).enumerate() {
        let hi = (chunk[0] as char)
            .to_digit(16)
            .ok_or_else(|| "native.keyCharacters".to_string())?;
        let lo = (chunk[1] as char)
            .to_digit(16)
            .ok_or_else(|| "native.keyCharacters".to_string())?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

pub(crate) fn generate_random_token(len: usize) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut rng = rand::rng();
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        let idx = rng.random_range(0..ALPHABET.len());
        out.push(ALPHABET[idx] as char);
    }
    out
}

pub(crate) fn base64url_encode(input: &[u8]) -> String {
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

pub fn encode_pcm2_pairing_code(ticket: &P2pPairingTicket) -> Result<String, String> {
    let json = serde_json::to_vec(ticket).map_err(|e| format!("native.pcm2: {e}"))?;
    Ok(format!("{PCM2_PAIRING_PREFIX}{}", base64url_encode(&json)))
}

/// Render a crisp high-contrast SVG QR code as a safe `data:image/svg+xml;base64,...` URL.
pub fn render_qr_svg_data_url(text: &str) -> Result<String, String> {
    let qr = QrCode::encode_text(text, QrCodeEcc::Medium)
        .map_err(|e| format!("native.qr: {e:?}"))?;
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
            .map_err(|e| format!("native.relayUrl: {url} · {e}")),
        None => Ok(None),
    }
}

fn check_backend_reachable(addr: SocketAddr) -> bool {
    StdTcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

pub fn resolve_local_backend_addr() -> SocketAddr {
    if let Some(raw) = super::developer_override("PORTRAIT_CRAFT_API_URL") {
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
    SocketAddr::from(([127, 0, 0, 1], ACTIVE_BACKEND_PORT.load(Ordering::SeqCst)))
}

pub fn load_or_create_config(path: &Path) -> Result<PersistedDesktopP2pConfig, String> {
    if path.is_file() {
        let raw = fs::read_to_string(path).map_err(|e| format!("native.readP2p: {e}"))?;
        let parsed: PersistedDesktopP2pConfig =
            serde_json::from_str(&raw).map_err(|e| format!("native.parseP2p: {e}"))?;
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
            fs::create_dir_all(parent).map_err(|e| format!("native.createP2p: {e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| format!("native.serializeP2p: {e}"))?;
    fs::write(path, json).map_err(|e| format!("native.writeP2p: {e}"))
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

pub(crate) fn effective_token_for(cfg: &PersistedDesktopP2pConfig) -> (String, bool) {
    if let Some(env_tok) = super::developer_override("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN") {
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

pub(crate) fn current_hostname() -> Option<String> {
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
        let _lifecycle_guard = self.lifecycle.lock().await;
        self.start_locked(config_path, backend_addr, options).await
    }

    async fn start_locked(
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
        self.shutdown_locked().await;

        let secret_key = SecretKey::from_bytes(&secret_bytes);
        let endpoint = if disable_relay {
            Endpoint::builder(presets::Minimal)
                .secret_key(secret_key)
                .relay_mode(RelayMode::Disabled)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("native.testHost: {e}"))?
        } else if let Some(ref relay) = custom_relay {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .relay_mode(RelayMode::custom([relay.clone()]))
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("native.relayHost: {e}"))?
        } else {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("native.desktopHost: {e}"))?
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
        let follow_managed_backend = backend_addr == resolve_local_backend_addr();
        let accept_task = tokio::spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let tok = expected_token.clone();
                let m = loop_metrics.clone();
                tokio::spawn(async move {
                    if let Ok(conn) = incoming.await {
                        handle_host_connection(
                            conn,
                            backend_addr,
                            follow_managed_backend,
                            tok,
                            m,
                        )
                        .await;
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
        let replaced = {
            let mut guard = self.inner.lock().await;
            guard.replace(active)
        };
        if let Some(prev) = replaced {
            prev.accept_task.abort();
            prev.endpoint.close().await;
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
        {
            let _lifecycle_guard = self.lifecycle.lock().await;
            self.shutdown_locked().await;
            if disable_auto_start == Some(true) {
                let mut cfg = load_or_create_config(config_path)?;
                cfg.auto_start = false;
                save_config(config_path, &cfg)?;
            }
        }
        self.status(config_path, backend_addr).await
    }

    pub async fn rotate_token(
        &self,
        config_path: &Path,
        backend_addr: SocketAddr,
    ) -> Result<DesktopP2pHostStatus, String> {
        {
            let _lifecycle_guard = self.lifecycle.lock().await;
            let mut cfg = load_or_create_config(config_path)?;
            cfg.access_token = generate_random_token(48);
            save_config(config_path, &cfg)?;

            let was_running = self.inner.lock().await.is_some();
            if was_running {
                return self.start_locked(config_path, backend_addr, None).await;
            }
        }
        self.status(config_path, backend_addr).await
    }

    pub async fn shutdown(&self) {
        let _lifecycle_guard = self.lifecycle.lock().await;
        self.shutdown_locked().await;
    }

    async fn shutdown_locked(&self) {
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
    follow_managed_backend: bool,
    expected_token: Arc<String>,
    metrics: Arc<HostMetrics>,
) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        let tok = expected_token.clone();
        let m = metrics.clone();
        tokio::spawn(async move {
            handle_host_bi_stream(
                send,
                recv,
                backend_addr,
                follow_managed_backend,
                &tok,
                m,
            )
            .await;
        });
    }
}

fn is_safe_session_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 64
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn is_allowed_upload_chunk_path(path: &str) -> bool {
    path.strip_prefix("/api/remote/upload/")
        .and_then(|rest| rest.strip_suffix("/chunk"))
        .is_some_and(is_safe_session_segment)
}

fn is_allowed_upload_complete_path(path: &str) -> bool {
    path.strip_prefix("/api/remote/upload/")
        .and_then(|rest| rest.strip_suffix("/complete"))
        .is_some_and(is_safe_session_segment)
}

fn is_allowed_mobile_project_ingest_path(path: &str) -> bool {
    path.strip_prefix("/api/remote/projects/")
        .and_then(|rest| rest.strip_suffix("/ingest"))
        .is_some_and(is_safe_session_segment)
}

fn is_allowed_mobile_p2p_route(method: &str, path: &str, is_ws_upgrade: bool) -> bool {
    if !path.starts_with('/') {
        return false;
    }
    let lowered = path.to_ascii_lowercase();
    if lowered.contains("..")
        || lowered.contains('\\')
        || lowered.contains("%2e")
        || lowered.contains("%2f")
        || lowered.contains("%5c")
        || path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }

    if method == "OPTIONS" {
        return matches!(
            path,
            "/health"
                | "/inspect"
                | "/api/remote/node-info"
                | "/api/remote/presets/v2"
                | "/api/remote/upload"
                | "/api/remote/upload/init"
                | "/api/remote/preview-webp"
                | "/api/remote/render-download"
                | "/api/remote/tether/start"
                | "/api/remote/projects/sync"
        ) || path
            .strip_prefix("/api/remote/tether/sessions/")
            .is_some_and(is_safe_session_segment)
            || is_allowed_upload_chunk_path(path)
            || is_allowed_upload_complete_path(path)
            || is_allowed_mobile_project_ingest_path(path);
    }

    if is_ws_upgrade {
        return method == "GET"
            && path
                .strip_prefix("/ws/tether/")
                .is_some_and(is_safe_session_segment);
    }

    match (method, path) {
        ("GET", "/health")
        | ("GET", "/api/remote/node-info")
        | ("GET", "/api/remote/presets/v2")
        | ("POST", "/api/remote/upload")
        | ("POST", "/api/remote/upload/init")
        | ("POST", "/api/remote/preview-webp")
        | ("POST", "/api/remote/render-download")
        | ("POST", "/api/remote/tether/start")
        | ("POST", "/api/remote/projects/sync")
        | ("POST", "/inspect") => true,
        ("PUT", p) => is_allowed_upload_chunk_path(p),
        ("POST", p) => {
            is_allowed_upload_complete_path(p) || is_allowed_mobile_project_ingest_path(p)
        }
        ("DELETE", p) => p
            .strip_prefix("/api/remote/tether/sessions/")
            .is_some_and(is_safe_session_segment),
        _ => false,
    }
}

/// Parse & authorize the initial HTTP/1.1 request head on a P2P stream.
/// Rewrites non-WebSocket connections to `Connection: close` so a single authenticated
/// stream cannot smuggle a second out-of-scope management request over keep-alive, and
/// stamps `X-Portrait-Craft-Client: mobile-p2p` for defense-in-depth on the backend.
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

fn sanitize_and_authorize_p2p_http_head(
    head_bytes: &[u8],
) -> Result<(Vec<u8>, bool), &'static [u8]> {
    let head_str = std::str::from_utf8(head_bytes).map_err(|_| BAD_REQUEST_HTTP_RESPONSE)?;
    let trimmed_head = head_str
        .strip_suffix("\r\n\r\n")
        .ok_or(BAD_REQUEST_HTTP_RESPONSE)?;
    let mut lines = trimmed_head.split("\r\n");
    let request_line = lines.next().ok_or(BAD_REQUEST_HTTP_RESPONSE)?;
    if request_line.is_empty()
        || request_line
            .bytes()
            .any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(BAD_REQUEST_HTTP_RESPONSE);
    }
    let mut parts = request_line.split(' ');
    let method = parts.next().ok_or(BAD_REQUEST_HTTP_RESPONSE)?;
    let target = parts.next().ok_or(BAD_REQUEST_HTTP_RESPONSE)?;
    let version = parts.next().ok_or(BAD_REQUEST_HTTP_RESPONSE)?;
    if parts.next().is_some()
        || method.is_empty()
        || !method.bytes().all(is_http_tchar)
        || target.is_empty()
        || !matches!(version, "HTTP/1.1" | "HTTP/1.0")
    {
        return Err(BAD_REQUEST_HTTP_RESPONSE);
    }

    let path = target.split('?').next().unwrap_or(target);
    let mut header_lines: Vec<&str> = Vec::new();
    let mut upgrade_count: usize = 0;
    let mut upgrade_is_websocket = false;
    let mut connection_has_upgrade = false;
    let mut ws_key_count: usize = 0;
    let mut has_ws_key = false;
    let mut ws_version_count: usize = 0;
    let mut ws_version_13 = false;
    let mut has_body_framing = false;

    for line in lines {
        if line.is_empty() {
            return Err(BAD_REQUEST_HTTP_RESPONSE);
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(BAD_REQUEST_HTTP_RESPONSE);
        };
        if name.is_empty() || !name.bytes().all(is_http_tchar) {
            return Err(BAD_REQUEST_HTTP_RESPONSE);
        }
        if value
            .bytes()
            .any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(BAD_REQUEST_HTTP_RESPONSE);
        }
        let name_lower = name.to_ascii_lowercase();
        let value_trim = value.trim();
        match name_lower.as_str() {
            "upgrade" => {
                upgrade_count += 1;
                if upgrade_count > 1 || !value_trim.eq_ignore_ascii_case("websocket") {
                    return Err(BAD_REQUEST_HTTP_RESPONSE);
                }
                upgrade_is_websocket = true;
                // Strip client Upgrade lines and emit a single canonical Upgrade header below.
                continue;
            }
            "connection" => {
                if value_trim
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
                {
                    connection_has_upgrade = true;
                }
                // Always strip client Connection headers so keep-alive can never be smuggled.
                continue;
            }
            "sec-websocket-key" => {
                ws_key_count += 1;
                if ws_key_count > 1 || value_trim.is_empty() {
                    return Err(BAD_REQUEST_HTTP_RESPONSE);
                }
                has_ws_key = true;
            }
            "sec-websocket-version" => {
                ws_version_count += 1;
                if ws_version_count > 1 || value_trim != "13" {
                    return Err(BAD_REQUEST_HTTP_RESPONSE);
                }
                ws_version_13 = true;
            }
            "content-length" | "transfer-encoding" => {
                has_body_framing = true;
            }
            "x-portrait-craft-client" => {
                // Strip any client-spoofed scope header before injecting our trusted marker.
                continue;
            }
            "x-review-admin-token" if get_managed_session_token().is_some() => {
                continue;
            }
            _ => {}
        }
        header_lines.push(line);
    }

    let is_ws_upgrade = if upgrade_count > 0 {
        if version != "HTTP/1.1"
            || method != "GET"
            || !upgrade_is_websocket
            || !connection_has_upgrade
            || !has_ws_key
            || !ws_version_13
            || has_body_framing
        {
            return Err(BAD_REQUEST_HTTP_RESPONSE);
        }
        true
    } else {
        false
    };

    if !is_allowed_mobile_p2p_route(method, path, is_ws_upgrade) {
        return Err(FORBIDDEN_ROUTE_HTTP_RESPONSE);
    }

    let mut out = Vec::with_capacity(head_bytes.len() + 64);
    out.extend_from_slice(request_line.as_bytes());
    out.extend_from_slice(b"\r\n");
    for line in header_lines {
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if is_ws_upgrade {
        out.extend_from_slice(b"Upgrade: websocket\r\n");
        out.extend_from_slice(b"Connection: Upgrade\r\n");
    } else {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    if let Some(tok) = get_managed_session_token() {
        out.extend_from_slice(b"X-Review-Admin-Token: ");
        out.extend_from_slice(tok.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"X-Portrait-Craft-Client: mobile-p2p\r\n\r\n");
    Ok((out, is_ws_upgrade))
}

fn is_http_101_response_head(head_bytes: &[u8]) -> bool {
    let Ok(head_str) = std::str::from_utf8(head_bytes) else {
        return false;
    };
    let Some(status_line) = head_str.split("\r\n").next() else {
        return false;
    };
    let mut parts = status_line.split(' ');
    let version = parts.next().unwrap_or("");
    let code = parts.next().unwrap_or("");
    version.eq_ignore_ascii_case("HTTP/1.1") && code == "101"
}

async fn read_http_head_from_tcp(
    tcp_read: &mut tokio::net::tcp::OwnedReadHalf,
) -> Result<(Vec<u8>, Vec<u8>), ()> {
    let mut buf: Vec<u8> = Vec::with_capacity(512);
    let mut chunk = [0u8; 2048];
    let header_end = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                return Ok(pos + 4);
            }
            if buf.len() >= MAX_HTTP_HEADER_BYTES {
                return Err(());
            }
            match tcp_read.read(&mut chunk).await {
                Ok(n) if n > 0 => buf.extend_from_slice(&chunk[..n]),
                _ => return Err(()),
            }
        }
    })
    .await
    .map_err(|_| ())??;
    let trailing = buf.split_off(header_end);
    Ok((buf, trailing))
}

async fn read_http_head_from_quic(
    quic_recv: &mut iroh::endpoint::RecvStream,
) -> Result<(Vec<u8>, Vec<u8>), &'static [u8]> {
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    let header_end = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                return Ok(pos + 4);
            }
            if buf.len() >= MAX_HTTP_HEADER_BYTES {
                return Err(BAD_REQUEST_HTTP_RESPONSE);
            }
            match quic_recv.read(&mut chunk).await {
                Ok(Some(n)) if n > 0 => {
                    buf.extend_from_slice(&chunk[..n]);
                }
                _ => return Err(BAD_REQUEST_HTTP_RESPONSE),
            }
        }
    })
    .await
    .map_err(|_| BAD_REQUEST_HTTP_RESPONSE)??;

    let trailing = buf.split_off(header_end);
    Ok((buf, trailing))
}

async fn handle_host_bi_stream(
    mut quic_send: iroh::endpoint::SendStream,
    mut quic_recv: iroh::endpoint::RecvStream,
    backend_addr: SocketAddr,
    follow_managed_backend: bool,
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

    let (raw_head, trailing_body) = match read_http_head_from_quic(&mut quic_recv).await {
        Ok(parts) => parts,
        Err(err_resp) => {
            metrics.rejected_attempts.fetch_add(1, Ordering::Relaxed);
            let _ = quic_send.write_all(err_resp).await;
            let _ = quic_send.finish();
            return;
        }
    };

    let (sanitized_head, is_ws_upgrade) = match sanitize_and_authorize_p2p_http_head(&raw_head) {
        Ok(parsed) => parsed,
        Err(err_resp) => {
            metrics.rejected_attempts.fetch_add(1, Ordering::Relaxed);
            let _ = quic_send.write_all(err_resp).await;
            let _ = quic_send.finish();
            return;
        }
    };

    if is_ws_upgrade && !trailing_body.is_empty() {
        metrics.rejected_attempts.fetch_add(1, Ordering::Relaxed);
        let _ = quic_send.write_all(BAD_REQUEST_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

    metrics
        .authenticated_requests
        .fetch_add(1, Ordering::Relaxed);
    let _guard = ActiveStreamGuard::enter(metrics);

    let live_addr = if follow_managed_backend {
        resolve_local_backend_addr()
    } else {
        backend_addr
    };
    let backend_stream = match TcpStream::connect(live_addr).await {
        Ok(s) => s,
        Err(_) => {
            let _ = quic_send.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
            let _ = quic_send.finish();
            return;
        }
    };
    let _ = backend_stream.set_nodelay(true);
    let (mut backend_read, mut backend_write) = backend_stream.into_split();

    if backend_write.write_all(&sanitized_head).await.is_err() {
        let _ = quic_send.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

    if is_ws_upgrade {
        let (resp_head, resp_trailing) = match read_http_head_from_tcp(&mut backend_read).await {
            Ok(parts) => parts,
            Err(_) => {
                let _ = quic_send.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
                let _ = quic_send.finish();
                return;
            }
        };
        if quic_send.write_all(&resp_head).await.is_err() {
            let _ = quic_send.finish();
            return;
        }
        if !resp_trailing.is_empty() && quic_send.write_all(&resp_trailing).await.is_err() {
            let _ = quic_send.finish();
            return;
        }
        if !is_http_101_response_head(&resp_head) {
            // Upgrade was refused by backend: never forward any client bytes on this connection.
            let _ = backend_write.shutdown().await;
            let _ = tokio::io::copy(&mut backend_read, &mut quic_send).await;
            let _ = quic_send.finish();
            return;
        }
    } else if !trailing_body.is_empty() && backend_write.write_all(&trailing_body).await.is_err() {
        let _ = quic_send.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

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

        // 3. Valid token but out-of-scope desktop management route -> 403 Forbidden (never hits backend)
        let (mut deny_send, mut deny_recv) = conn.open_bi().await.expect("open deny bi");
        deny_send.write_all(&header).await.expect("write header");
        deny_send
            .write_all(expected_token.as_bytes())
            .await
            .expect("write token");
        deny_send
            .write_all(b"POST /editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .expect("write denied route");
        let _ = deny_send.finish();
        let deny_bytes = deny_recv.read_to_end(4096).await.expect("read route 403");
        let deny_text = String::from_utf8_lossy(&deny_bytes);
        assert!(
            deny_text.starts_with("HTTP/1.1 403 Forbidden"),
            "expected route 403, got: {deny_text}"
        );

        let after = manager
            .status(&path, mock_addr)
            .await
            .expect("status after calls");
        assert_eq!(after.authenticated_requests, 1);
        assert_eq!(after.rejected_attempts, 2);

        client_ep.close().await;
        manager.shutdown().await;
        mock_task.abort();
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn enforces_mobile_p2p_route_allowlist_and_forces_connection_close() {
        let (allowed, allowed_ws) = sanitize_and_authorize_p2p_http_head(
            b"POST /api/remote/preview-webp HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )
        .expect("mobile preview route allowed");
        assert!(!allowed_ws);
        let allowed_str = String::from_utf8_lossy(&allowed);
        assert!(allowed_str.contains("Connection: close\r\n"));
        assert!(!allowed_str.to_ascii_lowercase().contains("keep-alive"));
        assert!(allowed_str.contains("X-Portrait-Craft-Client: mobile-p2p\r\n"));

        let (ws_ok, is_ws) = sanitize_and_authorize_p2p_http_head(
            b"GET /ws/tether/sess_01?admin_token=abc HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        )
        .expect("mobile tether websocket allowed");
        assert!(is_ws);
        let ws_ok_str = String::from_utf8_lossy(&ws_ok);
        assert!(ws_ok_str.contains("Upgrade: websocket\r\n"));
        assert!(ws_ok_str.contains("Connection: Upgrade\r\n"));
        assert!(!ws_ok_str.to_ascii_lowercase().contains("keep-alive"));

        assert!(is_http_101_response_head(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
        ));
        assert!(!is_http_101_response_head(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        ));
        assert!(!is_http_101_response_head(
            b"HTTP/1.0 101 Switching Protocols\r\n\r\n"
        ));

        // Out-of-scope management endpoints, agent WS, pairing-info, traversal, and WS/HTTP keep-alive smuggling must be rejected.
        for bad in [
            &b"POST /editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
            &b"GET /api/remote/pairing-info HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
            &b"GET /ws/agent HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: keep-alive\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nContent-Length: 2\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nUpgrade: h2c\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.0\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /api/remote/../editor/open HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
            &b"DELETE /api/remote/tether/sessions/../../etc HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
            &b"POST /batch HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: 1\n\nDELETE /projects/p1 HTTP/1.1\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Foo\nConnection: keep-alive\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: 1\rConnection: keep-alive\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection : keep-alive\r\n\r\n"[..],
            &b"GET\t/health\tHTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"[..],
        ] {
            assert!(
                sanitize_and_authorize_p2p_http_head(bad).is_err(),
                "expected rejection for {}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[tokio::test]
    async fn follows_managed_backend_port_across_dynamic_restart() {
        struct BindingGuard(u16, Option<String>);
        impl Drop for BindingGuard {
            fn drop(&mut self) {
                set_managed_backend_binding(self.0, self.1.clone());
            }
        }
        let _restore = BindingGuard(
            ACTIVE_BACKEND_PORT.load(Ordering::SeqCst),
            get_managed_session_token(),
        );

        // Bind a mock backend #1 and register it as the active managed backend on a dynamic port != 8765.
        let listener1 = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock1");
        let port1 = listener1.local_addr().expect("addr1").port();
        let mock1 = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener1.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nold1")
                    .await;
                let _ = sock.shutdown().await;
            }
        });

        // Bind a mock backend #2 simulating a sidecar restart onto a brand-new dynamic port.
        let listener2 = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock2");
        let port2 = listener2.local_addr().expect("addr2").port();
        let mock2 = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener2.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnew2")
                    .await;
                let _ = sock.shutdown().await;
            }
        });

        set_managed_backend_binding(port1, None);
        let initial_addr = resolve_local_backend_addr();
        assert_eq!(initial_addr.port(), port1);

        let path = temp_config_path("dynamic-port");
        let manager = DesktopP2pHostManager::default();
        let started = manager
            .start(
                &path,
                initial_addr,
                Some(DesktopP2pStartOptions {
                    custom_relay_url: None,
                    auto_start: Some(false),
                    disable_relay: Some(true),
                }),
            )
            .await
            .expect("start p2p host");

        // Switch managed backend binding to port2 (simulating sidecar restart on a new dynamic port).
        set_managed_backend_binding(port2, None);

        let target_id = EndpointId::from_str(&started.endpoint_id).expect("valid endpoint id");
        let addrs: Vec<TransportAddr> = started
            .direct_addrs
            .iter()
            .filter_map(|s| s.parse::<SocketAddr>().ok().map(TransportAddr::Ip))
            .collect();

        let client_ep = Endpoint::builder(presets::Minimal)
            .relay_mode(RelayMode::Disabled)
            .bind()
            .await
            .expect("bind client");
        let conn = client_ep
            .connect(EndpointAddr::from_parts(target_id, addrs), P2P_HTTP_TUNNEL_ALPN)
            .await
            .expect("connect");

        let cfg = load_or_create_config(&path).expect("cfg");
        let (expected_token, _) = effective_token_for(&cfg);
        let (mut send, mut recv) = conn.open_bi().await.expect("open bi");
        let mut header = [0u8; 6];
        header[0..4].copy_from_slice(STREAM_AUTH_MAGIC);
        header[4..6].copy_from_slice(&(expected_token.len() as u16).to_be_bytes());
        send.write_all(&header).await.expect("write header");
        send.write_all(expected_token.as_bytes()).await.expect("write token");
        send.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .expect("write http");
        let _ = send.finish();
        let resp_bytes = recv.read_to_end(4096).await.expect("read response");
        let resp_text = String::from_utf8_lossy(&resp_bytes);

        client_ep.close().await;
        manager.shutdown().await;
        mock1.abort();
        mock2.abort();
        let _ = fs::remove_file(&path);

        assert!(
            resp_text.contains("new2"),
            "expected stream to follow restarted dynamic port {port2}, got: {resp_text}"
        );
    }
}
