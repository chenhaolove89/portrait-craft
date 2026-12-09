//! Standalone home-workstation QUIC P2P hole-punching bridge CLI.
//!
//! Run on the home PC (while desktop UI integration is being developed in parallel) to expose
//! the local `127.0.0.1:8765` Portrait Craft backend to Portrait Craft Mobile over encrypted
//! QUIC P2P NAT hole punching (no public IP or router port forwarding needed).
//!
//! Usage:
//!   cargo run --manifest-path apps/mobile/src-tauri/Cargo.toml --bin p2p-host-bridge -- \
//!     [--backend 127.0.0.1:8765] [--token <secret>] [--relay https://relay.example.com] [--state-file <path>]

use portrait_craft_mobile_lib::p2p_tunnel::{P2pHostBridge, P2pHostConfig};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedHostState {
    secret_key_hex: String,
    token: String,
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
        return Err("私钥 Hex 长度必须为 64 字符".to_string());
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in trimmed.as_bytes().chunks(2).enumerate() {
        let hi = (chunk[0] as char)
            .to_digit(16)
            .ok_or_else(|| "私钥包含非法十六进制字符".to_string())?;
        let lo = (chunk[1] as char)
            .to_digit(16)
            .ok_or_else(|| "私钥包含非法十六进制字符".to_string())?;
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

fn default_state_path() -> PathBuf {
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        return PathBuf::from(home).join(".portrait-craft-p2p-host.json");
    }
    PathBuf::from(".portrait-craft-p2p-host.json")
}

fn load_or_create_state(path: &Path) -> Result<([u8; 32], String), String> {
    if path.is_file() {
        let content = fs::read_to_string(path).map_err(|e| format!("读取持久化密钥失败：{e}"))?;
        let state: PersistedHostState =
            serde_json::from_str(&content).map_err(|e| format!("解析持久化密钥失败：{e}"))?;
        let key = decode_hex_32(&state.secret_key_hex)?;
        return Ok((key, state.token));
    }

    let mut rng = rand::rng();
    let secret_bytes: [u8; 32] = rng.random();
    let token = generate_random_token(48);
    let state = PersistedHostState {
        secret_key_hex: encode_hex(&secret_bytes),
        token: token.clone(),
    };
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let json =
        serde_json::to_string_pretty(&state).map_err(|e| format!("序列化持久化密钥失败：{e}"))?;
    fs::write(path, json).map_err(|e| format!("写入持久化密钥失败：{e}"))?;
    Ok((secret_bytes, token))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut backend_str = "127.0.0.1:8765".to_string();
    let mut cli_token: Option<String> = None;
    let mut custom_relay: Option<String> = None;
    let mut state_file = default_state_path();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => {
                if let Some(v) = args.next() {
                    backend_str = v;
                }
            }
            "--token" => {
                cli_token = args.next();
            }
            "--relay" => {
                custom_relay = args.next();
            }
            "--state-file" => {
                if let Some(v) = args.next() {
                    state_file = PathBuf::from(v);
                }
            }
            "--help" | "-h" => {
                println!(
                    "Portrait Craft P2P Host Bridge\n\n用法:\n  p2p-host-bridge [--backend 127.0.0.1:8765] [--token <密钥>] [--relay <自定义中继URL>] [--state-file <路径>]"
                );
                return Ok(());
            }
            other => {
                eprintln!("未知参数：{other}（使用 --help 查看说明）");
                std::process::exit(2);
            }
        }
    }

    let backend_addr: SocketAddr = backend_str
        .parse()
        .map_err(|e| format!("无效的 --backend 地址 ({backend_str})：{e}"))?;

    let (secret_bytes, persisted_token) = load_or_create_state(&state_file)?;
    let env_token = env::var("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 8);
    let effective_token = cli_token
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 8)
        .or(env_token)
        .unwrap_or(persisted_token);

    let host_label = env::var("COMPUTERNAME")
        .or_else(|_| env::var("HOSTNAME"))
        .ok()
        .filter(|s| !s.trim().is_empty());

    let handle = P2pHostBridge::start(P2pHostConfig {
        secret_key_bytes: secret_bytes,
        backend_addr,
        access_token: effective_token,
        host_label,
        custom_relay_url: custom_relay,
        disable_relay: false,
    })
    .await?;

    println!("============================================================");
    println!("Portrait Craft P2P 异地打洞桥接已就绪（无需公网 IP / 端口映射）");
    println!("转发目标后端 : http://{backend_addr}");
    println!("电脑节点公钥 : {}", handle.endpoint_id());
    if let Some(relay) = handle.ticket().relay_url.as_deref() {
        println!("协助打洞中继 : {relay}");
    }
    println!("密钥持久化文件 : {}", state_file.display());
    println!("------------------------------------------------------------");
    println!("复制下方 PCM2 配对码到手机端 Portrait Craft Mobile：");
    println!("{}", handle.pairing_code());
    println!("============================================================");
    println!("按 Ctrl+C 停止桥接服务...");

    tokio::signal::ctrl_c().await?;
    println!("\n正在关闭 P2P 异地打洞桥接...");
    handle.shutdown().await;
    Ok(())
}
