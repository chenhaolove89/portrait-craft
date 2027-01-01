//! Native QUIC P2P NAT hole-punching tunnel built on `iroh` 1.6.
//!
//! Architecture:
//! - Home workstation runs `P2pHostBridge` bound to its local `127.0.0.1:8765` backend
//!   (no router port-forwarding, no public IP, and no LAN exposure required).
//! - Mobile client runs `P2pTunnelManager`, dials the workstation's Ed25519 `EndpointId`
//!   over QUIC (with STUN/UDP hole punching + end-to-end TLS encrypted relay fallback),
//!   and exposes a loopback-only HTTP/WebSocket proxy at `http://127.0.0.1:<ephemeral_port>`.
//! - Every QUIC bidirectional stream begins with a mandatory `PCM2` token authentication
//!   preamble verified in constant time BEFORE the host touches `127.0.0.1:8765`.

use iroh::endpoint::{presets, Connection};
use iroh::{
    Endpoint, EndpointAddr, EndpointId, RelayMode, RelayUrl, SecretKey, TransportAddr, Watcher,
};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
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
pub struct P2pConnectConfig {
    pub endpoint_id: String,
    pub token: String,
    #[serde(default)]
    pub relay_url: Option<String>,
    #[serde(default)]
    pub custom_relay_url: Option<String>,
    #[serde(default)]
    pub direct_addrs: Option<Vec<String>>,
    #[serde(default)]
    pub disable_relay: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct P2pTunnelStatus {
    pub active: bool,
    pub local_proxy_url: Option<String>,
    pub target_endpoint_id: Option<String>,
    pub client_endpoint_id: Option<String>,
    pub route_mode: String,
    pub selected_remote_addr: Option<String>,
    pub rtt_ms: Option<u64>,
    pub relay_url: Option<String>,
}

impl P2pTunnelStatus {
    pub fn disconnected() -> Self {
        Self {
            active: false,
            local_proxy_url: None,
            target_endpoint_id: None,
            client_endpoint_id: None,
            route_mode: "disconnected".to_string(),
            selected_remote_addr: None,
            rtt_ms: None,
            relay_url: None,
        }
    }
}

/// Branchless constant-time byte slice equality for token verification.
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

/// Encode bytes into RFC 4648 URL-safe Base64 without padding.
pub fn base64url_encode(input: &[u8]) -> String {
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

/// Decode RFC 4648 URL-safe (or standard) Base64 with or without padding.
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
            _ => return Err("Invalid Base64URL character".to_string()),
        };
        vals.push(v);
    }
    if vals.len() % 4 == 1 {
        return Err("Invalid Base64URL length".to_string());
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

pub fn encode_pcm2_pairing_code(ticket: &P2pPairingTicket) -> Result<String, String> {
    if ticket.v != 2 {
        return Err("PCM2 pairing requires version 2".to_string());
    }
    let trimmed_id = ticket.endpoint_id.trim();
    EndpointId::from_str(trimmed_id).map_err(|e| format!("Invalid computer EndpointId: {e}"))?;
    let trimmed_token = ticket.token.trim();
    if trimmed_token.len() < MIN_TOKEN_LEN || trimmed_token.len() > MAX_TOKEN_LEN {
        return Err("Access token must contain 8 to 512 characters".to_string());
    }
    let clean = P2pPairingTicket {
        v: 2,
        endpoint_id: trimmed_id.to_string(),
        token: trimmed_token.to_string(),
        relay_url: ticket
            .relay_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        direct_addrs: ticket.direct_addrs.as_ref().and_then(|list| {
            let cleaned: Vec<String> = list
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            }
        }),
        host: ticket
            .host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    };
    let json = serde_json::to_vec(&clean).map_err(|e| format!("Failed to serialize PCM2 ticket: {e}"))?;
    Ok(format!("{PCM2_PAIRING_PREFIX}{}", base64url_encode(&json)))
}

pub fn decode_pcm2_pairing_code(raw: &str) -> Result<P2pPairingTicket, String> {
    let text = raw.trim();
    let encoded = text
        .strip_prefix(PCM2_PAIRING_PREFIX)
        .ok_or_else(|| "A pairing code must start with PCM2:".to_string())?;
    let bytes = base64url_decode(encoded)?;
    let ticket: P2pPairingTicket =
        serde_json::from_slice(&bytes).map_err(|e| format!("Failed to parse PCM2 code: {e}"))?;
    if ticket.v != 2 {
        return Err(format!("Unsupported PCM2 version: {}", ticket.v));
    }
    EndpointId::from_str(ticket.endpoint_id.trim())
        .map_err(|e| format!("Invalid public key in pairing code: {e}"))?;
    let token_len = ticket.token.trim().len();
    if !(MIN_TOKEN_LEN..=MAX_TOKEN_LEN).contains(&token_len) {
        return Err("Missing or invalid pairing token".to_string());
    }
    Ok(ticket)
}

fn parse_optional_relay_url(raw: Option<&str>) -> Result<Option<RelayUrl>, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(url) => RelayUrl::from_str(url)
            .map(Some)
            .map_err(|e| format!("Invalid relay address: {e}")),
        None => Ok(None),
    }
}

fn build_target_endpoint_addr(
    target_id: EndpointId,
    relay_hint: Option<RelayUrl>,
    custom_relay: Option<RelayUrl>,
    direct_addrs: Option<&[String]>,
) -> EndpointAddr {
    let mut addrs: Vec<TransportAddr> = Vec::new();
    if let Some(relay) = custom_relay {
        addrs.push(TransportAddr::Relay(relay));
    } else if let Some(relay) = relay_hint {
        addrs.push(TransportAddr::Relay(relay));
    }
    if let Some(list) = direct_addrs {
        for raw in list {
            if let Ok(sock) = raw.trim().parse::<SocketAddr>() {
                addrs.push(TransportAddr::Ip(sock));
            }
        }
    }
    EndpointAddr::from_parts(target_id, addrs)
}

fn inspect_connection_route(conn: &Connection) -> (String, Option<String>, Option<u64>) {
    let paths = conn.paths();
    let chosen = paths
        .iter()
        .find(|p| p.is_selected())
        .or_else(|| paths.iter().next());
    match chosen {
        Some(path) => {
            let mode = if path.is_ip() {
                "p2p_direct"
            } else if path.is_relay() {
                "encrypted_relay"
            } else {
                "negotiating"
            };
            let remote = format!("{:?}", path.remote_addr());
            let rtt_ms = (path.rtt().as_millis() as u64).max(1);
            (mode.to_string(), Some(remote), Some(rtt_ms))
        }
        None => ("negotiating".to_string(), None, None),
    }
}

async fn write_stream_auth_preamble(
    send: &mut iroh::endpoint::SendStream,
    token: &str,
) -> Result<(), String> {
    let token_bytes = token.as_bytes();
    if token_bytes.len() < MIN_TOKEN_LEN || token_bytes.len() > MAX_TOKEN_LEN {
        return Err("Invalid tunnel access token length".to_string());
    }
    let mut header = [0u8; 6];
    header[0..4].copy_from_slice(STREAM_AUTH_MAGIC);
    header[4..6].copy_from_slice(&(token_bytes.len() as u16).to_be_bytes());
    send.write_all(&header)
        .await
        .map_err(|e| format!("Failed to write P2P authentication header: {e}"))?;
    send.write_all(token_bytes)
        .await
        .map_err(|e| format!("Failed to write P2P credentials: {e}"))?;
    Ok(())
}

async fn dial_remote_connection(
    endpoint: &Endpoint,
    target_addr: &EndpointAddr,
) -> Result<Connection, String> {
    tokio::time::timeout(
        Duration::from_secs(12),
        endpoint.connect(target_addr.clone(), P2P_HTTP_TUNNEL_ALPN),
    )
    .await
    .map_err(|_| "P2P timed out after 12 seconds. Check that the computer and bridge are running.".to_string())?
    .map_err(|e| format!("P2P QUIC connection failed: {e}"))
}

#[derive(Default)]
struct CachedConnection {
    generation: u64,
    conn: Option<Connection>,
}

async fn open_authenticated_stream(
    endpoint: &Endpoint,
    target_addr: &EndpointAddr,
    shared_conn: &Arc<Mutex<CachedConnection>>,
    reconnect_lock: &Arc<Mutex<()>>,
    token: &str,
) -> Result<(iroh::endpoint::SendStream, iroh::endpoint::RecvStream), String> {
    // Fast path: reuse healthy cached QUIC connection.
    let (seen_gen, cached) = {
        let guard = shared_conn.lock().await;
        (
            guard.generation,
            guard
                .conn
                .as_ref()
                .filter(|c| c.close_reason().is_none())
                .cloned(),
        )
    };

    if let Some(conn) = cached {
        if let Ok((mut send, recv)) = conn.open_bi().await {
            if write_stream_auth_preamble(&mut send, token).await.is_ok() {
                return Ok((send, recv));
            }
        }
    }

    // Double-checked reconnect lock: serialize concurrent reconnects on network handoff
    // (e.g. Wi-Fi <-> 5G) to prevent reconnect storms and close any superseded QUIC connection.
    let _reconnect_guard = reconnect_lock.lock().await;
    let rechecked = {
        let guard = shared_conn.lock().await;
        if guard.generation != seen_gen {
            guard
                .conn
                .as_ref()
                .filter(|c| c.close_reason().is_none())
                .cloned()
        } else {
            None
        }
    };

    if let Some(conn) = rechecked {
        if let Ok((mut send, recv)) = conn.open_bi().await {
            if write_stream_auth_preamble(&mut send, token).await.is_ok() {
                return Ok((send, recv));
            }
        }
    }

    // Reconnect and retry once on dropped connection.
    let fresh = dial_remote_connection(endpoint, target_addr).await?;
    let previous = {
        let mut guard = shared_conn.lock().await;
        guard.generation = guard.generation.wrapping_add(1);
        guard.conn.replace(fresh.clone())
    };
    if let Some(old_conn) = previous {
        if old_conn.close_reason().is_none() {
            old_conn.close(0u32.into(), b"client_reconnect");
        }
    }
    let (mut send, recv) = fresh
        .open_bi()
        .await
        .map_err(|e| format!("Could not open bidirectional QUIC stream: {e}"))?;
    write_stream_auth_preamble(&mut send, token).await?;
    Ok((send, recv))
}

async fn handle_local_proxy_stream(
    mut tcp_stream: TcpStream,
    endpoint: Endpoint,
    target_addr: EndpointAddr,
    shared_conn: Arc<Mutex<CachedConnection>>,
    reconnect_lock: Arc<Mutex<()>>,
    token: String,
) {
    let _ = tcp_stream.set_nodelay(true);
    let (mut quic_send, mut quic_recv) = match open_authenticated_stream(
        &endpoint,
        &target_addr,
        &shared_conn,
        &reconnect_lock,
        &token,
    )
    .await
    {
        Ok(pair) => pair,
        Err(_) => {
            let _ = tcp_stream.write_all(BAD_GATEWAY_HTTP_RESPONSE).await;
            let _ = tcp_stream.shutdown().await;
            return;
        }
    };

    let (mut tcp_read, mut tcp_write) = tcp_stream.into_split();
    let c2s = async move {
        let res = tokio::io::copy(&mut tcp_read, &mut quic_send).await;
        let _ = quic_send.finish();
        res
    };
    let s2c = async move {
        let res = tokio::io::copy(&mut quic_recv, &mut tcp_write).await;
        let _ = tcp_write.shutdown().await;
        res
    };
    let _ = tokio::join!(c2s, s2c);
}

struct ActiveClientTunnel {
    endpoint: Endpoint,
    target_endpoint_id: String,
    relay_url: Option<String>,
    local_port: u16,
    shared_conn: Arc<Mutex<CachedConnection>>,
    accept_task: JoinHandle<()>,
}

/// Managed mobile-side P2P client tunnel state exposed via Tauri IPC commands.
#[derive(Default)]
pub struct P2pTunnelManager {
    lifecycle: Mutex<()>,
    inner: Mutex<Option<ActiveClientTunnel>>,
}

impl P2pTunnelManager {
    async fn teardown_tunnel(active: ActiveClientTunnel) {
        active.accept_task.abort();
        if let Some(conn) = active.shared_conn.lock().await.conn.take() {
            conn.close(0u32.into(), b"client_disconnect");
        }
        active.endpoint.close().await;
    }

    async fn disconnect_locked(&self) {
        let previous = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(active) = previous {
            Self::teardown_tunnel(active).await;
        }
    }

    pub async fn connect(&self, config: P2pConnectConfig) -> Result<P2pTunnelStatus, String> {
        let target_id_text = config.endpoint_id.trim().to_string();
        let target_id = EndpointId::from_str(&target_id_text)
            .map_err(|e| format!("Invalid computer EndpointId: {e}"))?;
        let token = config.token.trim().to_string();
        if token.len() < MIN_TOKEN_LEN || token.len() > MAX_TOKEN_LEN {
            return Err("Access token must contain 8 to 512 characters".to_string());
        }

        let relay_hint = parse_optional_relay_url(config.relay_url.as_deref())?;
        let custom_relay = parse_optional_relay_url(config.custom_relay_url.as_deref())?;
        let disable_relay = config.disable_relay.unwrap_or(false);

        // Serialize connect/disconnect transitions so an in-flight connect can never leak an
        // Endpoint/accept_task or resurrect a tunnel after disconnect().
        let _lifecycle = self.lifecycle.lock().await;
        self.disconnect_locked().await;

        let endpoint = if disable_relay {
            Endpoint::builder(presets::Minimal)
                .relay_mode(RelayMode::Disabled)
                .bind()
                .await
                .map_err(|e| format!("Could not start local P2P endpoint: {e}"))?
        } else if let Some(ref custom) = custom_relay {
            Endpoint::builder(presets::N0)
                .relay_mode(RelayMode::custom([custom.clone()]))
                .bind()
                .await
                .map_err(|e| format!("Could not start custom relay endpoint: {e}"))?
        } else {
            Endpoint::builder(presets::N0)
                .bind()
                .await
                .map_err(|e| format!("Could not start P2P endpoint: {e}"))?
        };

        if !disable_relay {
            let _ = tokio::time::timeout(Duration::from_secs(3), endpoint.online()).await;
        }

        let effective_relay_url = custom_relay
            .as_ref()
            .or(relay_hint.as_ref())
            .map(|r| r.to_string());
        let target_addr = build_target_endpoint_addr(
            target_id,
            relay_hint,
            custom_relay,
            config.direct_addrs.as_deref(),
        );

        let initial_conn = match dial_remote_connection(&endpoint, &target_addr).await {
            Ok(conn) => conn,
            Err(err) => {
                endpoint.close().await;
                return Err(err);
            }
        };

        let (route_mode, selected_remote_addr, rtt_ms) = inspect_connection_route(&initial_conn);
        let listener = match TcpListener::bind("127.0.0.1:0").await {
            Ok(l) => l,
            Err(e) => {
                initial_conn.close(0u32.into(), b"proxy_bind_failed");
                endpoint.close().await;
                return Err(format!("Could not bind local tunnel port: {e}"));
            }
        };
        let local_port = match listener.local_addr() {
            Ok(addr) => addr.port(),
            Err(e) => {
                initial_conn.close(0u32.into(), b"proxy_bind_failed");
                endpoint.close().await;
                return Err(format!("Could not read local tunnel port: {e}"));
            }
        };

        let shared_conn = Arc::new(Mutex::new(CachedConnection {
            generation: 1,
            conn: Some(initial_conn),
        }));
        let reconnect_lock = Arc::new(Mutex::new(()));
        let loop_endpoint = endpoint.clone();
        let loop_target = target_addr.clone();
        let loop_shared = shared_conn.clone();
        let loop_reconnect = reconnect_lock.clone();
        let loop_token = token.clone();
        let accept_task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let ep = loop_endpoint.clone();
                let target = loop_target.clone();
                let conn_slot = loop_shared.clone();
                let reconn = loop_reconnect.clone();
                let tok = loop_token.clone();
                tokio::spawn(async move {
                    handle_local_proxy_stream(stream, ep, target, conn_slot, reconn, tok).await;
                });
            }
        });

        let client_endpoint_id = endpoint.id().to_string();
        let active = ActiveClientTunnel {
            endpoint,
            target_endpoint_id: target_id_text.clone(),
            relay_url: effective_relay_url.clone(),
            local_port,
            shared_conn,
            accept_task,
        };
        let replaced = {
            let mut guard = self.inner.lock().await;
            guard.replace(active)
        };
        if let Some(stale) = replaced {
            Self::teardown_tunnel(stale).await;
        }

        Ok(P2pTunnelStatus {
            active: true,
            local_proxy_url: Some(format!("http://127.0.0.1:{local_port}")),
            target_endpoint_id: Some(target_id_text),
            client_endpoint_id: Some(client_endpoint_id),
            route_mode,
            selected_remote_addr,
            rtt_ms,
            relay_url: effective_relay_url,
        })
    }

    pub async fn status(&self) -> P2pTunnelStatus {
        let guard = self.inner.lock().await;
        let Some(active) = guard.as_ref() else {
            return P2pTunnelStatus::disconnected();
        };

        let conn_snapshot = {
            let cguard = active.shared_conn.lock().await;
            cguard.conn.clone()
        };

        let (route_mode, selected_remote_addr, rtt_ms) = match conn_snapshot {
            Some(ref conn) if conn.close_reason().is_none() => inspect_connection_route(conn),
            _ => ("negotiating".to_string(), None, None),
        };

        P2pTunnelStatus {
            active: true,
            local_proxy_url: Some(format!("http://127.0.0.1:{}", active.local_port)),
            target_endpoint_id: Some(active.target_endpoint_id.clone()),
            client_endpoint_id: Some(active.endpoint.id().to_string()),
            route_mode,
            selected_remote_addr,
            rtt_ms,
            relay_url: active.relay_url.clone(),
        }
    }

    pub async fn disconnect(&self) {
        let _lifecycle = self.lifecycle.lock().await;
        self.disconnect_locked().await;
    }
}

/// Configuration for running the home workstation P2P host bridge.
#[derive(Debug, Clone)]
pub struct P2pHostConfig {
    pub secret_key_bytes: [u8; 32],
    pub backend_addr: SocketAddr,
    pub access_token: String,
    pub host_label: Option<String>,
    pub custom_relay_url: Option<String>,
    pub disable_relay: bool,
}

/// Running handle for a home workstation P2P host bridge.
pub struct P2pHostHandle {
    endpoint: Endpoint,
    ticket: P2pPairingTicket,
    pairing_code: String,
    accept_task: JoinHandle<()>,
}

impl P2pHostHandle {
    pub fn endpoint_id(&self) -> String {
        self.ticket.endpoint_id.clone()
    }

    pub fn ticket(&self) -> &P2pPairingTicket {
        &self.ticket
    }

    pub fn pairing_code(&self) -> &str {
        &self.pairing_code
    }

    pub async fn shutdown(self) {
        self.accept_task.abort();
        self.endpoint.close().await;
    }
}

/// Home workstation QUIC P2P bridge forwarding authenticated streams to loopback `127.0.0.1:8765`.
pub struct P2pHostBridge;

impl P2pHostBridge {
    pub async fn start(config: P2pHostConfig) -> Result<P2pHostHandle, String> {
        let token = config.access_token.trim().to_string();
        if token.len() < MIN_TOKEN_LEN || token.len() > MAX_TOKEN_LEN {
            return Err("Host token must contain 8 to 512 characters".to_string());
        }
        let custom_relay = parse_optional_relay_url(config.custom_relay_url.as_deref())?;
        let secret_key = SecretKey::from_bytes(&config.secret_key_bytes);

        let endpoint = if config.disable_relay {
            Endpoint::builder(presets::Minimal)
                .secret_key(secret_key)
                .relay_mode(RelayMode::Disabled)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("Could not start local P2P test host: {e}"))?
        } else if let Some(ref custom) = custom_relay {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .relay_mode(RelayMode::custom([custom.clone()]))
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("Could not start custom relay host: {e}"))?
        } else {
            Endpoint::builder(presets::N0)
                .secret_key(secret_key)
                .alpns(vec![P2P_HTTP_TUNNEL_ALPN.to_vec()])
                .bind()
                .await
                .map_err(|e| format!("Could not start P2P host: {e}"))?
        };

        if !config.disable_relay {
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
            token: token.clone(),
            relay_url,
            direct_addrs: if direct_addrs.is_empty() {
                None
            } else {
                Some(direct_addrs)
            },
            host: config.host_label,
        };
        let pairing_code = encode_pcm2_pairing_code(&ticket)?;

        let accept_ep = endpoint.clone();
        let backend_addr = config.backend_addr;
        let expected_token = Arc::new(token);
        let accept_task = tokio::spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let tok = expected_token.clone();
                tokio::spawn(async move {
                    if let Ok(conn) = incoming.await {
                        handle_host_connection(conn, backend_addr, tok).await;
                    }
                });
            }
        });

        Ok(P2pHostHandle {
            endpoint,
            ticket,
            pairing_code,
            accept_task,
        })
    }
}

async fn handle_host_connection(
    conn: Connection,
    backend_addr: SocketAddr,
    expected_token: Arc<String>,
) {
    while let Ok((send, recv)) = conn.accept_bi().await {
        let tok = expected_token.clone();
        tokio::spawn(async move {
            handle_host_bi_stream(send, recv, backend_addr, &tok).await;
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
    if request_line.is_empty() || request_line.bytes().any(|b| b < 0x20 || b == 0x7f) {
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
            "keep-alive" => {
                // Hop-by-hop Keep-Alive header must never be forwarded upstream.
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
    expected_token: &str,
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
        let _ = quic_send.write_all(FORBIDDEN_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

    let (raw_head, trailing_body) = match read_http_head_from_quic(&mut quic_recv).await {
        Ok(parts) => parts,
        Err(err_resp) => {
            let _ = quic_send.write_all(err_resp).await;
            let _ = quic_send.finish();
            return;
        }
    };

    let (sanitized_head, is_ws_upgrade) = match sanitize_and_authorize_p2p_http_head(&raw_head) {
        Ok(parsed) => parsed,
        Err(err_resp) => {
            let _ = quic_send.write_all(err_resp).await;
            let _ = quic_send.finish();
            return;
        }
    };

    if is_ws_upgrade && !trailing_body.is_empty() {
        let _ = quic_send.write_all(BAD_REQUEST_HTTP_RESPONSE).await;
        let _ = quic_send.finish();
        return;
    }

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
            // Upgrade was refused by backend: forward error response only and never pass client bytes.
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
    use rand::Rng;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_hardens_http_head_and_rejects_ws_smuggling() {
        let (allowed, is_ws) = sanitize_and_authorize_p2p_http_head(
            b"POST /api/remote/preview-webp HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\nKeep-Alive: timeout=5, max=100\r\n\r\n",
        )
        .expect("mobile preview route allowed");
        assert!(!is_ws);
        let allowed_str = String::from_utf8_lossy(&allowed);
        assert!(allowed_str.contains("Connection: close\r\n"));
        assert!(!allowed_str.to_ascii_lowercase().contains("keep-alive"));
        assert!(allowed_str.contains("X-Portrait-Craft-Client: mobile-p2p\r\n"));

        let (ws_ok, ws_flag) = sanitize_and_authorize_p2p_http_head(
            b"GET /ws/tether/sess_01?admin_token=abc HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        )
        .expect("valid RFC 6455 websocket upgrade allowed");
        assert!(ws_flag);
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

        for bad in [
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: keep-alive\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nContent-Length: 2\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nTransfer-Encoding: chunked\r\n\r\n"[..],
            &b"GET /ws/tether/sess_01 HTTP/1.0\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: 1\n\nDELETE /projects/p1 HTTP/1.1\r\n\r\n"[..],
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

    #[test]
    fn test_pcm2_ticket_roundtrip_and_constant_time_eq() {
        let mut rng = rand::rng();
        let secret = SecretKey::from_bytes(&rng.random());
        let endpoint_id = secret.public().to_string();
        let ticket = P2pPairingTicket {
            v: 2,
            endpoint_id: endpoint_id.clone(),
            token: "studio_home_token_9876543210abcdef".to_string(),
            relay_url: Some("https://relay.example.com/".to_string()),
            direct_addrs: Some(vec!["127.0.0.1:4433".to_string()]),
            host: Some("Studio-RTX4090".to_string()),
        };

        let code = encode_pcm2_pairing_code(&ticket).expect("encode PCM2");
        assert!(code.starts_with(PCM2_PAIRING_PREFIX));

        let decoded = decode_pcm2_pairing_code(&code).expect("decode PCM2");
        assert_eq!(decoded, ticket);

        assert!(constant_time_eq(b"same_secret_token", b"same_secret_token"));
        assert!(!constant_time_eq(b"same_secret_token", b"diff_secret_token"));
        assert!(!constant_time_eq(b"short", b"longer_token"));
        assert!(decode_pcm2_pairing_code("PCM1:abc").is_err());
    }

    #[tokio::test]
    async fn test_p2p_quic_tunnel_end_to_end_http_and_auth_rejection() {
        // 1. Spawn a mock loopback Portrait Craft backend returning JSON on GET /api/remote/node-info.
        let mock_hits = Arc::new(AtomicUsize::new(0));
        let mock_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock backend");
        let mock_addr = mock_listener.local_addr().expect("mock local_addr");
        let hits_clone = mock_hits.clone();
        let mock_task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = mock_listener.accept().await {
                let hits = hits_clone.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 2048];
                    let _ = stream.read(&mut buf).await;
                    hits.fetch_add(1, Ordering::SeqCst);
                    let body = r#"{"hostname":"Home-RTX4090","gpu_name":"RTX 4090","vram_total_mb":24576}"#;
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

        // 2. Start P2P Host Bridge in offline direct UDP mode (no external network required).
        let mut rng = rand::rng();
        let secret_bytes: [u8; 32] = rng.random();
        let valid_token = "p2p_test_token_0123456789abcdef0123456789".to_string();
        let host = P2pHostBridge::start(P2pHostConfig {
            secret_key_bytes: secret_bytes,
            backend_addr: mock_addr,
            access_token: valid_token.clone(),
            host_label: Some("Home-RTX4090".to_string()),
            custom_relay_url: None,
            disable_relay: true,
        })
        .await
        .expect("start P2pHostBridge");

        let parsed_ticket =
            decode_pcm2_pairing_code(host.pairing_code()).expect("decode host pairing code");
        assert!(
            parsed_ticket
                .direct_addrs
                .as_ref()
                .map(|a| !a.is_empty())
                .unwrap_or(false),
            "host must expose at least one direct UDP address"
        );

        // 3. Connect Mobile Client Tunnel with the valid token and issue a real HTTP request.
        let client_mgr = P2pTunnelManager::default();
        let status = client_mgr
            .connect(P2pConnectConfig {
                endpoint_id: parsed_ticket.endpoint_id.clone(),
                token: parsed_ticket.token.clone(),
                relay_url: None,
                custom_relay_url: None,
                direct_addrs: parsed_ticket.direct_addrs.clone(),
                disable_relay: Some(true),
            })
            .await
            .expect("client connect over QUIC");

        assert!(status.active);
        assert_eq!(status.route_mode, "p2p_direct");
        let proxy_url = status.local_proxy_url.expect("local proxy url");
        let proxy_addr = proxy_url
            .strip_prefix("http://")
            .expect("http prefix")
            .to_string();

        let mut req_stream = TcpStream::connect(&proxy_addr)
            .await
            .expect("connect to local mobile proxy");
        req_stream
            .write_all(
                b"GET /api/remote/node-info HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("send HTTP request through P2P proxy");
        let mut resp_bytes = Vec::new();
        req_stream
            .read_to_end(&mut resp_bytes)
            .await
            .expect("read tunneled HTTP response");
        let resp_text = String::from_utf8_lossy(&resp_bytes);
        assert!(resp_text.starts_with("HTTP/1.1 200 OK"), "got: {resp_text}");
        assert!(resp_text.contains("Home-RTX4090"), "got: {resp_text}");
        assert_eq!(mock_hits.load(Ordering::SeqCst), 1);

        let live_status = client_mgr.status().await;
        assert!(live_status.active);
        assert_eq!(live_status.route_mode, "p2p_direct");

        // 4. Verify unauthorized client with a wrong token gets 403 BEFORE touching mock backend.
        let bad_mgr = P2pTunnelManager::default();
        let bad_status = bad_mgr
            .connect(P2pConnectConfig {
                endpoint_id: parsed_ticket.endpoint_id.clone(),
                token: "wrong_token_999999999999999999".to_string(),
                relay_url: None,
                custom_relay_url: None,
                direct_addrs: parsed_ticket.direct_addrs.clone(),
                disable_relay: Some(true),
            })
            .await
            .expect("QUIC transport connects, stream auth rejects");
        let bad_proxy_addr = bad_status
            .local_proxy_url
            .expect("bad proxy url")
            .strip_prefix("http://")
            .expect("http prefix")
            .to_string();

        let mut bad_stream = TcpStream::connect(&bad_proxy_addr)
            .await
            .expect("connect to bad proxy");
        bad_stream
            .write_all(
                b"GET /api/remote/node-info HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("send unauthorized HTTP request");
        let mut bad_resp = Vec::new();
        bad_stream
            .read_to_end(&mut bad_resp)
            .await
            .expect("read 403 response");
        let bad_text = String::from_utf8_lossy(&bad_resp);
        assert!(
            bad_text.starts_with("HTTP/1.1 403 Forbidden"),
            "expected 403 Forbidden, got: {bad_text}"
        );
        assert_eq!(
            mock_hits.load(Ordering::SeqCst),
            1,
            "unauthorized stream must NEVER reach the loopback backend"
        );

        client_mgr.disconnect().await;
        bad_mgr.disconnect().await;
        host.shutdown().await;
        mock_task.abort();
    }
}
