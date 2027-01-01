pub mod local_media;
pub mod p2p_host;
pub mod tsnet_host;

use local_media::{
    compute_local_file_sha256, extract_local_raw_preview, scan_local_media_folder,
    upload_local_asset_chunked,
};

use p2p_host::{DesktopP2pHostManager, DesktopP2pHostStatus, DesktopP2pStartOptions};
use tsnet_host::{DesktopTsnetHostManager, DesktopTsnetHostStatus, DesktopTsnetStartOptions};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
#[cfg(target_os = "windows")]
use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager, RunEvent};
use tauri_plugin_deep_link::DeepLinkExt;

const DEEP_LINK_EVENT: &str = "portrait-craft://deep-link";
const MAX_DEEP_LINK_LEN: usize = 65_536;

struct PendingDeepLinks {
    queue: Mutex<Vec<String>>,
}

impl PendingDeepLinks {
    fn new() -> Self {
        Self {
            queue: Mutex::new(Vec::new()),
        }
    }

    fn push(&self, url: String) {
        if let Ok(mut guard) = self.queue.lock() {
            if !guard.contains(&url) {
                if guard.len() >= 16 {
                    guard.remove(0);
                }
                guard.push(url);
            }
        }
    }

    fn take_all(&self) -> Vec<String> {
        if let Ok(mut guard) = self.queue.lock() {
            std::mem::take(&mut *guard)
        } else {
            Vec::new()
        }
    }
}

fn validate_portraitcraft_deep_link(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_DEEP_LINK_LEN {
        return Err("native.deepLinkSize".to_string());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("native.deepLinkCharacters".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("portraitcraft://preset/install?") {
        return Err("native.deepLinkScheme".to_string());
    }
    let query = &lower["portraitcraft://preset/install?".len()..];
    let has_param = query
        .split('&')
        .any(|kv| kv.starts_with("code=") || kv.starts_with("url=") || kv.starts_with("preset="));
    if !has_param {
        return Err("native.deepLinkParameter".to_string());
    }
    Ok(trimmed.to_string())
}

fn dispatch_deep_link(app: &tauri::AppHandle, raw: &str) {
    let Ok(clean) = validate_portraitcraft_deep_link(raw) else {
        return;
    };
    let pending = app.state::<PendingDeepLinks>();
    pending.push(clean.clone());
    let _ = app.emit(DEEP_LINK_EVENT, clean);
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

#[tauri::command]
fn take_pending_deep_links(state: tauri::State<'_, PendingDeepLinks>) -> Vec<String> {
    state.take_all()
}

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(unix)]
use std::os::unix::process::{CommandExt, ExitStatusExt};

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn generate_ephemeral_session_token() -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    let bytes: [u8; 32] = rng.random();
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn negotiate_available_loopback_port(preferred: u16) -> u16 {
    if !is_port_reachable(preferred) {
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
            drop(listener);
            return preferred;
        }
    }
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) {
        if let Ok(addr) = listener.local_addr() {
            return addr.port();
        }
    }
    preferred
}

fn read_log_tail(path: &Path, max_chars: usize) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("[tauri]"))
        .collect();
    if lines.is_empty() {
        return None;
    }
    let start = lines.len().saturating_sub(4);
    let joined = lines[start..].join(" | ");
    let char_count = joined.chars().count();
    if char_count <= max_chars {
        Some(joined)
    } else {
        let skip = char_count.saturating_sub(max_chars);
        let tail: String = joined.chars().skip(skip).collect();
        Some(format!("…{tail}"))
    }
}

fn exit_signal(status: ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        status.signal()
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        None
    }
}

fn format_backend_exit(status: ExitStatus) -> String {
    match (status.code(), exit_signal(status)) {
        (Some(code), _) => format!("code={code}"),
        (_, Some(signal)) => format!("signal={signal}"),
        _ => "unknown".to_string(),
    }
}

#[derive(Default)]
struct ManagedChild {
    process: Option<Child>,
    exit: Option<ExitStatus>,
}

struct ManagedBackend {
    child: Mutex<ManagedChild>,
    auto_started: Mutex<bool>,
    starting: AtomicBool,
    exiting: AtomicBool,
    sidecar_found: AtomicBool,
    startup_notify: tokio::sync::Notify,
    launch_mode: Mutex<&'static str>,
    port: AtomicU16,
    session_token: Mutex<Option<String>>,
    log_path: Mutex<Option<PathBuf>>,
    last_error: Mutex<Option<String>>,
}

impl ManagedBackend {
    fn new() -> Self {
        Self {
            child: Mutex::new(ManagedChild::default()),
            auto_started: Mutex::new(false),
            starting: AtomicBool::new(false),
            exiting: AtomicBool::new(false),
            sidecar_found: AtomicBool::new(false),
            startup_notify: tokio::sync::Notify::new(),
            launch_mode: Mutex::new("none"),
            port: AtomicU16::new(LOCAL_BACKEND_PORT),
            session_token: Mutex::new(None),
            log_path: Mutex::new(None),
            last_error: Mutex::new(None),
        }
    }

    fn set_sidecar_found(&self, found: bool) {
        self.sidecar_found.store(found, Ordering::SeqCst);
    }

    fn is_sidecar_found(&self) -> bool {
        self.sidecar_found.load(Ordering::SeqCst)
    }

    fn poll_child(&self) -> (bool, bool, Option<ExitStatus>) {
        let Ok(mut child) = self.child.lock() else {
            return (self.is_starting(), false, None);
        };
        // A restart may still be replacing the previous child. Never reap a
        // process and discard its exit while the spawn thread publishes it.
        if self.is_starting() {
            return (true, false, None);
        }
        if let Some(process) = child.process.as_mut() {
            match process.try_wait() {
                Ok(None) => return (false, true, None),
                Err(_) => return (false, false, None),
                Ok(Some(status)) => {
                    child.process = None;
                    child.exit = Some(status);
                    self.set_auto_started(false);
                    self.set_launch_mode("none");
                    if let Some(path) = self.get_log_path() {
                        if let Ok(mut log) = OpenOptions::new().append(true).open(&path) {
                            let _ = writeln!(
                                log,
                                "[tauri] backend exited {}",
                                format_backend_exit(status)
                            );
                        }
                        if self.get_last_error().is_none() {
                            self.set_last_error(read_log_tail(&path, 480));
                        }
                    }
                }
            }
        }
        (false, false, child.exit)
    }

    fn set_log_path(&self, path: Option<PathBuf>) {
        if let Ok(mut guard) = self.log_path.lock() {
            *guard = path;
        }
    }

    fn get_log_path(&self) -> Option<PathBuf> {
        self.log_path.lock().ok().and_then(|g| g.clone())
    }

    fn set_last_error(&self, err: Option<String>) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = err;
        }
    }

    fn get_last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    fn active_port(&self) -> u16 {
        self.port.load(Ordering::SeqCst)
    }

    fn set_binding(&self, port: u16, token: Option<String>) {
        self.port.store(port, Ordering::SeqCst);
        if let Ok(mut guard) = self.session_token.lock() {
            *guard = token.clone();
        }
        p2p_host::set_managed_backend_binding(port, token);
    }

    fn get_session_token(&self) -> Option<String> {
        self.session_token.lock().ok().and_then(|g| g.clone())
    }

    fn set_launch_mode(&self, mode: &'static str) {
        if let Ok(mut guard) = self.launch_mode.lock() {
            *guard = mode;
        }
    }

    fn set_auto_started(&self, value: bool) {
        if let Ok(mut guard) = self.auto_started.lock() {
            *guard = value;
        }
    }

    fn set_starting(&self, value: bool) {
        self.starting.store(value, Ordering::SeqCst);
        if !value {
            self.startup_notify.notify_waiters();
        }
    }

    fn is_starting(&self) -> bool {
        self.starting.load(Ordering::SeqCst)
    }

    fn try_begin_starting(&self) -> bool {
        let Ok(mut child) = self.child.lock() else {
            return false;
        };
        if self.is_exiting()
            || self
                .starting
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
        {
            return false;
        }
        child.exit = None;
        true
    }

    fn is_exiting(&self) -> bool {
        self.exiting.load(Ordering::SeqCst)
    }

    async fn wait_until_startup_settled(&self, max_wait: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + max_wait;
        loop {
            let notified = self.startup_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_exiting() {
                return false;
            }
            if !self.is_starting() {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return !self.is_starting() && !self.is_exiting();
            }
            let _ = tokio::time::timeout(remaining, notified).await;
        }
    }

    fn shutdown(&self) {
        self.exiting.store(true, Ordering::SeqCst);
        self.set_starting(false);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.process.take() {
                terminate_process_tree(&mut child);
            }
        }
    }
}

fn terminate_process_tree(child: &mut Child) {
    #[cfg(target_os = "windows")]
    {
        let pid = child.id().to_string();
        let mut cmd = Command::new("taskkill");
        cmd.args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let _ = cmd.status();
    }
    #[cfg(unix)]
    {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        // Signal the child's isolated process group (-pgid) directly via POSIX
        // kill(2) so uvicorn and PyInstaller's onefile bootloader can clean up
        // /tmp/_MEI* dirs and child workers without relying on external `kill`
        // CLI flag parsing (procps-ng truncates `-<pid>` without `--`).
        let pid = child.id();
        if pid > 1 && pid <= i32::MAX as u32 {
            let pgid = -(pid as libc::pid_t);
            unsafe {
                let _ = libc::kill(pgid, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_millis(1500);
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            unsafe {
                let _ = libc::kill(pgid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn current_target_triple() -> &'static str {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "x86_64-pc-windows-msvc"
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        "aarch64-pc-windows-msvc"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "aarch64-apple-darwin"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "x86_64-apple-darwin"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "x86_64-unknown-linux-gnu"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "aarch64-unknown-linux-gnu"
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
    )))]
    {
        "unknown"
    }
}

fn sidecar_candidate_filenames(triple: &str, is_windows: bool) -> Vec<String> {
    let ext = if is_windows { ".exe" } else { "" };
    let mut names = vec![format!("portrait-craft-backend{ext}")];
    if !triple.is_empty() && triple != "unknown" {
        names.push(format!("portrait-craft-backend-{triple}{ext}"));
    }
    names
}

fn discover_sidecar_binary(app: &tauri::AppHandle) -> Option<PathBuf> {
    if cfg!(feature = "microsoft-store") {
        // The unpackaged client cleans up its own executable by name. Give
        // the Store sidecar a distinct name and load only the packaged copy.
        let exe = std::env::current_exe().ok()?;
        let sidecar = exe.parent()?.join("portrait-craft-store-backend.exe");
        return sidecar.is_file().then_some(sidecar);
    }
    if let Ok(explicit) = std::env::var("PORTRAIT_CRAFT_BACKEND_BIN") {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    let names = sidecar_candidate_filenames(current_target_triple(), cfg!(target_os = "windows"));
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_dirs.push(parent.join("backend-sidecar"));
            search_dirs.push(parent.to_path_buf());
            search_dirs.push(parent.join("binaries"));
            search_dirs.push(parent.join("resources"));
            search_dirs.push(parent.join("resources").join("backend-sidecar"));
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        search_dirs.push(res_dir.join("backend-sidecar"));
        search_dirs.push(res_dir.clone());
        search_dirs.push(res_dir.join("binaries"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd.join("binaries"));
        search_dirs.push(cwd.join("src-tauri").join("binaries"));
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

const LOCAL_BACKEND_PORT: u16 = if cfg!(feature = "microsoft-store") {
    8766
} else {
    8765
};

fn is_port_reachable(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(160)).is_ok()
}

fn is_local_backend_reachable() -> bool {
    is_port_reachable(LOCAL_BACKEND_PORT)
}

#[cfg(any(test, target_os = "windows"))]
fn looks_like_portrait_craft_health(response: &str) -> bool {
    let header_end = response.find("\r\n\r\n").or_else(|| response.find("\n\n"));
    let first_line = response.lines().next().unwrap_or("");
    if !first_line.contains("200") {
        return false;
    }
    let body = match header_end {
        Some(idx) => &response[idx..],
        None => response,
    };
    let has_ok = body.contains("\"status\":\"ok\"") || body.contains("\"status\": \"ok\"");
    let has_signature = body.contains("\"photocraft\"")
        || body.contains("\"rawpy\"")
        || body.contains("\"portrait-craft\"")
        || body.contains("\"mediapipe_version\"");
    has_ok && has_signature
}

#[cfg(target_os = "windows")]
fn is_portrait_craft_backend_on_local_port() -> bool {
    let addr: SocketAddr = "127.0.0.1:8765".parse().expect("valid loopback addr");
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(700)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nConnection: close\r\n\r\n";
    if stream.write_all(req).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 2048];
    while buf.len() < 65_536 {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Ok(text) = std::str::from_utf8(&buf) {
                    if looks_like_portrait_craft_health(text) {
                        return true;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&buf);
    looks_like_portrait_craft_health(&text)
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_windows_netstat_listening_pids(output: &str, port: u16) -> Vec<u32> {
    let suffix = format!(":{port}");
    let self_pid = std::process::id();
    let mut pids: Vec<u32> = Vec::new();
    for line in output.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 5 {
            continue;
        }
        if !cols[0].eq_ignore_ascii_case("TCP") {
            continue;
        }
        if !cols[1].ends_with(&suffix) {
            continue;
        }
        let foreign = cols[2];
        let is_listening = cols[3].eq_ignore_ascii_case("LISTENING")
            || foreign == "0.0.0.0:0"
            || foreign == "[::]:0";
        if !is_listening {
            continue;
        }
        if let Ok(pid) = cols[4].parse::<u32>() {
            if pid > 0 && pid != self_pid && !pids.contains(&pid) {
                pids.push(pid);
            }
        }
    }
    pids
}

#[cfg(target_os = "windows")]
fn wait_for_local_port_release(timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_local_backend_reachable() {
            return;
        }
        std::thread::sleep(Duration::from_millis(80));
    }
}

fn stop_existing_local_backend_processes(_managed: &ManagedBackend) {
    #[cfg(target_os = "windows")]
    {
        // Step 1: Silently stop any running Portrait Craft sidecar processes (including PyInstaller
        // bootloader + child Python process trees, even if still unpacking and not yet listening).
        let mut killed_any_sidecar = false;
        for image_name in sidecar_candidate_filenames(current_target_triple(), true) {
            let mut cmd = Command::new("taskkill");
            cmd.args(["/F", "/T", "/IM", &image_name])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW);
            if matches!(cmd.status(), Ok(st) if st.success()) {
                killed_any_sidecar = true;
            }
        }
        if killed_any_sidecar && is_local_backend_reachable() {
            wait_for_local_port_release(Duration::from_millis(1500));
        }

        // Step 2: If port 8765 is still occupied by a Portrait Craft backend (e.g. uv/python dev
        // server), verify via /health signature before terminating its process tree so unrelated
        // local services are never touched.
        let had_pc_on_port = is_local_backend_reachable() && is_portrait_craft_backend_on_local_port();
        if had_pc_on_port {
            let mut netstat = Command::new("netstat");
            netstat
                .args(["-ano", "-p", "tcp"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW);
            if let Ok(out) = netstat.output() {
                let text = String::from_utf8_lossy(&out.stdout);
                for pid in parse_windows_netstat_listening_pids(&text, LOCAL_BACKEND_PORT) {
                    let pid_str = pid.to_string();
                    let mut kill = Command::new("taskkill");
                    kill.args(["/F", "/T", "/PID", &pid_str])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .creation_flags(CREATE_NO_WINDOW);
                    let _ = kill.status();
                }
            }
            wait_for_local_port_release(Duration::from_secs(5));
        }
    }

    #[cfg(unix)]
    {
        // Only stop our own process group. A name match or a listener on
        // the preferred port may belong to another installation.
        let previous = _managed
            .child
            .lock()
            .ok()
            .and_then(|mut c| c.process.take());
        if let Some(mut previous) = previous {
            terminate_process_tree(&mut previous);
        }
    }
}

fn discover_backend_dir() -> Option<PathBuf> {
    if cfg!(feature = "microsoft-store") {
        return None;
    }
    if let Ok(explicit) = std::env::var("PORTRAIT_CRAFT_BACKEND_DIR") {
        let candidate = PathBuf::from(explicit);
        if candidate.join("pyproject.toml").is_file() {
            return Some(candidate);
        }
    }
    let mut seeds = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        seeds.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            seeds.push(parent.to_path_buf());
        }
    }
    for seed in seeds {
        let mut cursor: Option<&Path> = Some(seed.as_path());
        while let Some(dir) = cursor {
            let direct = dir.join("backend");
            if direct.join("pyproject.toml").is_file() {
                return Some(direct);
            }
            if dir.join("pyproject.toml").is_file()
                && dir.join("src").join("portrait_craft").is_dir()
            {
                return Some(dir.to_path_buf());
            }
            cursor = dir.parent();
        }
    }
    None
}

fn rotate_sidecar_log(dir: &Path) {
    // rename replaces the single previous log. If the file is locked or
    // rotation fails, the launcher appends instead of destroying evidence.
    let _ = fs::rename(dir.join("sidecar.log"), dir.join("sidecar.prev.log"));
}

fn open_sidecar_log_stdio(
    data_dir: Option<&Path>,
    mode: &str,
    binary_display: &str,
    port: u16,
) -> (Stdio, Stdio, Option<PathBuf>) {
    if let Some(dir) = data_dir {
        let _ = fs::create_dir_all(dir);
        let log_path = dir.join("sidecar.log");
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&log_path) {
            let binary = Path::new(binary_display)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy();
            let _ = writeln!(
                file,
                "[tauri] launching mode={mode} bin={binary} port={port}"
            );
            let _ = file.flush();
            if let Ok(stderr_file) = file.try_clone() {
                return (Stdio::from(file), Stdio::from(stderr_file), Some(log_path));
            }
        }
        return (Stdio::null(), Stdio::null(), Some(log_path));
    }
    (Stdio::null(), Stdio::null(), None)
}

fn spawn_backend_process(
    sidecar_bin: Option<&Path>,
    backend_dir: Option<&Path>,
    data_dir: Option<&Path>,
    port: u16,
    session_token: &str,
) -> Result<(Child, &'static str, Option<PathBuf>), (String, Option<PathBuf>)> {
    let port_str = port.to_string();
    // Rotate once per attempt, even if a failed sidecar spawn falls back to uv.
    if let Some(dir) = data_dir {
        rotate_sidecar_log(dir);
    }
    let mut last_spawn_err: Option<String> = None;
    let mut last_log_path: Option<PathBuf> = data_dir.map(|d| d.join("sidecar.log"));

    if let Some(sidecar) = sidecar_bin {
        let sidecar_display = sidecar.to_string_lossy().to_string();
        let (stdout_io, stderr_io, log_path) =
            open_sidecar_log_stdio(data_dir, "sidecar", &sidecar_display, port);
        last_log_path = log_path.clone();
        let mut command = Command::new(sidecar);
        command
            .args(["--host", "127.0.0.1", "--port", &port_str])
            .env("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", session_token)
            .env("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .env("PYTHONFAULTHANDLER", "1")
            .stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io);
        if let Some(dir) = data_dir {
            let _ = fs::create_dir_all(dir);
            command
                .arg("--data-dir")
                .arg(dir)
                .env("PORTRAIT_CRAFT_DATA_DIR", dir);
        }
        #[cfg(target_os = "windows")]
        {
            command.creation_flags(CREATE_NO_WINDOW);
        }
        #[cfg(unix)]
        {
            command.process_group(0);
        }
        match command.spawn() {
            Ok(child) => return Ok((child, "sidecar", log_path)),
            Err(err) => {
                last_spawn_err = Some(format!(
                    "native.engineSpawn: {sidecar_display} · {err}"
                ));
            }
        }
    }

    if let Some(dir) = backend_dir {
        let dir_display = dir.to_string_lossy().to_string();
        let (stdout_io, stderr_io, log_path) =
            open_sidecar_log_stdio(data_dir, "uv_dev", &dir_display, port);
        last_log_path = log_path.clone();
        let mut command = Command::new("uv");
        command
            .current_dir(dir)
            .args([
                "run",
                "portrait-craft",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
            ])
            .env("PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN", session_token)
            .env("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .env("PYTHONFAULTHANDLER", "1")
            .stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io);
        if let Some(app_data_dir) = data_dir {
            let _ = fs::create_dir_all(app_data_dir);
            command.env("PORTRAIT_CRAFT_DATA_DIR", app_data_dir);
        }
        #[cfg(target_os = "windows")]
        {
            command.creation_flags(CREATE_NO_WINDOW);
        }
        #[cfg(unix)]
        {
            command.process_group(0);
        }
        match command.spawn() {
            Ok(child) => return Ok((child, "uv_dev", log_path)),
            Err(err) => {
                if last_spawn_err.is_none() {
                    last_spawn_err = Some(format!("native.devEngineSpawn: {err}"));
                }
            }
        }
    }

    Err((
        last_spawn_err.unwrap_or_else(|| "native.engineMissing".to_string()),
        last_log_path,
    ))
}

fn update_managed_backend_binding(
    app: &tauri::AppHandle,
    managed: &ManagedBackend,
    port: u16,
    token: Option<String>,
) {
    managed.set_binding(port, token);
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        if handle.state::<ManagedBackend>().is_exiting() {
            return;
        }
        let tsnet_state = handle.state::<DesktopTsnetHostManager>();
        tsnet_state.sync_managed_backend_from_runtime().await;
    });
}

// Development overrides for an unpackaged build must not redirect the
// Store client or its pairing services to another installation.
fn developer_override(name: &str) -> Option<String> {
    if cfg!(feature = "microsoft-store") {
        return None;
    }
    std::env::var(name).ok()
}

fn try_autostart_backend(app: &tauri::AppHandle, state: &ManagedBackend) {
    if let Some(url) = developer_override("PORTRAIT_CRAFT_API_URL") {
        let trimmed = url.trim();
        if !trimmed.is_empty()
            && !trimmed.contains("127.0.0.1:8765")
            && !trimmed.contains("localhost:8765")
        {
            state.set_launch_mode("external");
            return;
        }
    }
    if developer_override("PORTRAIT_CRAFT_NO_AUTOSTART").as_deref() == Some("1") {
        return;
    }

    let sidecar_bin = discover_sidecar_binary(app);
    let backend_dir = discover_backend_dir();
    let has_local_engine = sidecar_bin.is_some() || backend_dir.is_some();
    state.set_sidecar_found(has_local_engine);
    if !has_local_engine {
        if !cfg!(feature = "microsoft-store") && is_local_backend_reachable() {
            state.set_launch_mode("external");
        } else {
            let binary = if cfg!(feature = "microsoft-store") {
                "portrait-craft-store-backend.exe"
            } else {
                "portrait-craft-backend.exe"
            };
            state.set_last_error(Some(format!(
                "native.binaryMissing: {binary}"
            )));
        }
        return;
    }

    let initial_mode = if sidecar_bin.is_some() {
        "sidecar"
    } else {
        "uv_dev"
    };
    let data_dir = app.path().app_local_data_dir().ok();
    if !state.try_begin_starting() {
        return;
    }
    state.set_auto_started(true);
    state.set_launch_mode(initial_mode);
    state.set_last_error(None);
    state.set_log_path(data_dir.as_ref().map(|d| d.join("sidecar.log")));

    let app_handle = app.clone();
    std::thread::spawn(move || {
        let managed = app_handle.state::<ManagedBackend>();

        if !cfg!(feature = "microsoft-store") {
            stop_existing_local_backend_processes(&managed);
        }

        if managed.is_exiting() {
            managed.set_starting(false);
            return;
        }

        let chosen_port = negotiate_available_loopback_port(LOCAL_BACKEND_PORT);
        let ephemeral_token = generate_ephemeral_session_token();
        update_managed_backend_binding(
            &app_handle,
            &managed,
            chosen_port,
            Some(ephemeral_token.clone()),
        );

        match spawn_backend_process(
            sidecar_bin.as_deref(),
            backend_dir.as_deref(),
            data_dir.as_deref(),
            chosen_port,
            &ephemeral_token,
        ) {
            Ok((child, mode, log_path)) => {
                managed.set_log_path(log_path);
                let (prev_to_terminate, orphan_to_terminate) = {
                    if let Ok(mut guard) = managed.child.lock() {
                        if managed.is_exiting() {
                            (None, Some(child))
                        } else {
                            let prev = guard.process.replace(child);
                            (prev, None)
                        }
                    } else {
                        (None, Some(child))
                    }
                };
                if let Some(mut prev) = prev_to_terminate {
                    terminate_process_tree(&mut prev);
                }
                if let Some(mut orphan) = orphan_to_terminate {
                    terminate_process_tree(&mut orphan);
                    managed.set_starting(false);
                    return;
                }
                managed.set_auto_started(true);
                managed.set_launch_mode(mode);
            }
            Err((err_msg, log_path)) => {
                managed.set_log_path(log_path);
                managed.set_last_error(Some(err_msg));
                update_managed_backend_binding(&app_handle, &managed, LOCAL_BACKEND_PORT, None);
                managed.set_auto_started(false);
                managed.set_launch_mode(if !cfg!(feature = "microsoft-store") && is_local_backend_reachable() {
                    "external"
                } else {
                    "none"
                });
            }
        }
        managed.set_starting(false);
    });
}

#[tauri::command]
fn get_backend_url(state: tauri::State<'_, ManagedBackend>) -> Option<String> {
    let launch_mode = state.launch_mode.lock().map(|v| *v).unwrap_or("none");
    if launch_mode == "external" || launch_mode == "none" {
        if let Some(explicit) = developer_override("PORTRAIT_CRAFT_API_URL") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    Some(format!("http://127.0.0.1:{}", state.active_port()))
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, ManagedBackend>) -> serde_json::Value {
    #[cfg(target_os = "macos")]
    if std::env::var_os("PORTRAIT_CRAFT_PREVIEW_SMOKE").is_some() {
        static FIRST_IPC: std::sync::Once = std::sync::Once::new();
        FIRST_IPC.call_once(|| eprintln!("Portrait Craft: webview requested backend status"));
    }
    let (starting, running_child, exit) = state.poll_child();
    let port = state.active_port();
    let token = state.get_session_token();
    let auto_started = state.auto_started.lock().map(|v| *v).unwrap_or(false);
    let launch_mode = state.launch_mode.lock().map(|v| *v).unwrap_or("none");
    let explicit_url = developer_override("PORTRAIT_CRAFT_API_URL")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let reachable = !starting
        && exit.is_none()
        && ((explicit_url.is_some() && launch_mode == "external")
            || ((!cfg!(feature = "microsoft-store") || running_child) && is_port_reachable(port)));
    let url = if launch_mode == "external" || launch_mode == "none" {
        explicit_url
            .clone()
            .unwrap_or_else(|| format!("http://127.0.0.1:{port}"))
    } else {
        format!("http://127.0.0.1:{port}")
    };
    let log_path = state
        .get_log_path()
        .map(|p| p.to_string_lossy().to_string());
    serde_json::json!({
        "auto_started": auto_started,
        "managed_running": running_child,
        "starting": starting,
        "reachable": reachable,
        "launch_mode": launch_mode,
        "port": port,
        "url": url,
        "session_token": token,
        "token_protected": token.is_some(),
        "sidecar_found": state.is_sidecar_found(),
        "last_exit_code": exit.and_then(|status| status.code()),
        "last_exit_signal": exit.and_then(exit_signal),
        "log_path": log_path,
        "last_error": state.get_last_error(),
    })
}

#[tauri::command]
fn restart_backend(
    app: tauri::AppHandle,
    state: tauri::State<'_, ManagedBackend>,
) -> serde_json::Value {
    if !state.is_starting() && !state.is_exiting() {
        try_autostart_backend(&app, &state);
    }
    get_backend_status(state)
}

fn workspace_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map(|path| path.join("editor-workspace.json"))
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn load_editor_workspace(app: tauri::AppHandle) -> Result<Option<serde_json::Value>, String> {
    let path = workspace_path(&app)?;
    match fs::read(path) {
        Ok(contents) => serde_json::from_slice(&contents)
            .map(Some)
            .map_err(|error| error.to_string()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

fn write_workspace(path: &Path, workspace: &serde_json::Value) -> io::Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let directory = path.parent().expect("workspace path has a data directory");
    fs::create_dir_all(directory)?;
    let temp = directory.join(format!(
        ".editor-workspace-{}-{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, workspace)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[tauri::command]
async fn save_editor_workspace(
    app: tauri::AppHandle,
    workspace: serde_json::Value,
) -> Result<(), String> {
    write_workspace(&workspace_path(&app)?, &workspace).map_err(|error| error.to_string())
}

fn validate_external_https_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("https://") {
        return Err("native.https".to_string());
    }
    if trimmed.len() < 12 || trimmed.len() > 2048 {
        return Err("native.urlLength".to_string());
    }
    if trimmed.chars().any(|c| {
        c.is_whitespace()
            || c.is_control()
            || matches!(c, '"' | '\'' | '`' | '<' | '>' | '|' | ';' | '\\')
    }) {
        return Err("native.urlCharacters".to_string());
    }
    let after_scheme = &trimmed["https://".len()..];
    let before_query = after_scheme.split(['?', '#']).next().unwrap_or("");
    if before_query.contains('&') {
        return Err("native.urlCharacters".to_string());
    }
    let host = before_query.split('/').next().unwrap_or("");
    if host.is_empty() || !host.contains('.') || host.starts_with('.') || host.ends_with('.') {
        return Err("native.urlHost".to_string());
    }
    Ok(trimmed.to_string())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let clean = validate_external_https_url(&url)?;
    #[cfg(target_os = "windows")]
    {
        let mut command = Command::new("rundll32.exe");
        command
            .args(["url.dll,FileProtocolHandler", &clean])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        command.spawn().map_err(|error| error.to_string())?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&clean)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&clean)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    #[allow(unreachable_code)]
    Err("native.urlPlatform".to_string())
}

fn p2p_host_config_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map(|path| path.join("mobile-p2p-host.json"))
        .map_err(|error| error.to_string())
}

fn tsnet_host_state_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map(|path| path.join("tsnet-host"))
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn mobile_tsnet_status(
    app: tauri::AppHandle,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
    p2p_manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopTsnetHostStatus, String> {
    let state_dir = tsnet_host_state_dir(&app)?;
    let p2p_cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let res_dir = app.path().resource_dir().ok();
    let iroh_status = p2p_manager.status(&p2p_cfg_path, backend_addr).await.ok();
    tsnet_manager
        .status(
            res_dir.as_deref(),
            current_target_triple(),
            &state_dir,
            &p2p_cfg_path,
            backend_addr,
            iroh_status.as_ref(),
        )
        .await
}

#[tauri::command]
async fn mobile_tsnet_start(
    options: Option<DesktopTsnetStartOptions>,
    app: tauri::AppHandle,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
    p2p_manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopTsnetHostStatus, String> {
    let state_dir = tsnet_host_state_dir(&app)?;
    let p2p_cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let res_dir = app.path().resource_dir().ok();
    let iroh_status = p2p_manager.status(&p2p_cfg_path, backend_addr).await.ok();
    tsnet_manager
        .start(
            res_dir.as_deref(),
            current_target_triple(),
            &state_dir,
            &p2p_cfg_path,
            backend_addr,
            options,
            iroh_status.as_ref(),
        )
        .await
}

#[tauri::command]
async fn mobile_tsnet_stop(
    disable_auto_start: Option<bool>,
    app: tauri::AppHandle,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
    p2p_manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopTsnetHostStatus, String> {
    let state_dir = tsnet_host_state_dir(&app)?;
    let p2p_cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let res_dir = app.path().resource_dir().ok();
    let iroh_status = p2p_manager.status(&p2p_cfg_path, backend_addr).await.ok();
    tsnet_manager
        .stop(
            res_dir.as_deref(),
            current_target_triple(),
            &state_dir,
            &p2p_cfg_path,
            backend_addr,
            disable_auto_start,
            iroh_status.as_ref(),
        )
        .await
}

#[tauri::command]
async fn mobile_tsnet_logout(
    app: tauri::AppHandle,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
    p2p_manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopTsnetHostStatus, String> {
    let state_dir = tsnet_host_state_dir(&app)?;
    let p2p_cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let res_dir = app.path().resource_dir().ok();
    let iroh_status = p2p_manager.status(&p2p_cfg_path, backend_addr).await.ok();
    tsnet_manager
        .logout(
            res_dir.as_deref(),
            current_target_triple(),
            &state_dir,
            &p2p_cfg_path,
            backend_addr,
            iroh_status.as_ref(),
        )
        .await
}

#[tauri::command]
async fn mobile_tsnet_rotate_token(
    app: tauri::AppHandle,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
    p2p_manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopTsnetHostStatus, String> {
    let state_dir = tsnet_host_state_dir(&app)?;
    let p2p_cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let res_dir = app.path().resource_dir().ok();
    tsnet_manager
        .rotate_shared_token(
            res_dir.as_deref(),
            current_target_triple(),
            &state_dir,
            &p2p_cfg_path,
            backend_addr,
            &p2p_manager,
        )
        .await
}

#[tauri::command]
async fn mobile_p2p_status(
    app: tauri::AppHandle,
    manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopP2pHostStatus, String> {
    let cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    manager.status(&cfg_path, backend_addr).await
}

#[tauri::command]
async fn mobile_p2p_start(
    options: Option<DesktopP2pStartOptions>,
    app: tauri::AppHandle,
    manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopP2pHostStatus, String> {
    let cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    manager.start(&cfg_path, backend_addr, options).await
}

#[tauri::command]
async fn mobile_p2p_stop(
    disable_auto_start: Option<bool>,
    app: tauri::AppHandle,
    manager: tauri::State<'_, DesktopP2pHostManager>,
) -> Result<DesktopP2pHostStatus, String> {
    let cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    manager
        .stop(&cfg_path, backend_addr, disable_auto_start)
        .await
}

#[tauri::command]
async fn mobile_p2p_rotate_token(
    app: tauri::AppHandle,
    manager: tauri::State<'_, DesktopP2pHostManager>,
    tsnet_manager: tauri::State<'_, DesktopTsnetHostManager>,
) -> Result<DesktopP2pHostStatus, String> {
    let cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    let status = manager.rotate_token(&cfg_path, backend_addr).await?;
    tsnet_manager.shutdown().await;
    Ok(status)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();

    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
        for arg in argv.iter().skip(1) {
            if arg.to_ascii_lowercase().starts_with("portraitcraft://") {
                dispatch_deep_link(app, arg);
            }
        }
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.unminimize();
            let _ = window.show();
            let _ = window.set_focus();
        }
    }));

    let app = builder
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_deep_link::init())
        .manage(ManagedBackend::new())
        .manage(DesktopP2pHostManager::default())
        .manage(DesktopTsnetHostManager::default())
        .manage(PendingDeepLinks::new())
        .setup(|app| {
            let state = app.state::<ManagedBackend>();
            try_autostart_backend(app.handle(), &state);

            // Register deep-link listener for warm launches & drain cold-start URLs
            #[cfg(any(target_os = "linux", all(debug_assertions, windows)))]
            {
                let _ = app.deep_link().register_all();
            }
            if let Ok(Some(urls)) = app.deep_link().get_current() {
                for url in urls {
                    dispatch_deep_link(app.handle(), url.as_str());
                }
            }
            for arg in std::env::args().skip(1) {
                if arg.to_ascii_lowercase().starts_with("portraitcraft://") {
                    dispatch_deep_link(app.handle(), &arg);
                }
            }
            let dl_handle = app.handle().clone();
            app.deep_link().on_open_url(move |event| {
                for url in event.urls() {
                    dispatch_deep_link(&dl_handle, url.as_str());
                }
            });

            if let Ok(cfg_path) = p2p_host_config_path(app.handle()) {
                if p2p_host::should_autostart_from_disk(&cfg_path) {
                    let handle = app.handle().clone();
                    tauri::async_runtime::spawn(async move {
                        if !handle
                            .state::<ManagedBackend>()
                            .wait_until_startup_settled(Duration::from_secs(15))
                            .await
                        {
                            return;
                        }
                        let backend_addr = p2p_host::resolve_local_backend_addr();
                        let p2p_state = handle.state::<DesktopP2pHostManager>();
                        let _ = p2p_state.start(&cfg_path, backend_addr, None).await;
                    });
                }
            }
            if let (Ok(state_dir), Ok(p2p_cfg_path)) = (
                tsnet_host_state_dir(app.handle()),
                p2p_host_config_path(app.handle()),
            ) {
                let tsnet_cfg = state_dir.join("portrait-tsnet-host.json");
                if tsnet_host::should_autostart_tsnet_from_disk(&tsnet_cfg) {
                    let handle = app.handle().clone();
                    let res_dir = app.path().resource_dir().ok();
                    tauri::async_runtime::spawn(async move {
                        if !handle
                            .state::<ManagedBackend>()
                            .wait_until_startup_settled(Duration::from_secs(15))
                            .await
                        {
                            return;
                        }
                        let backend_addr = p2p_host::resolve_local_backend_addr();
                        let tsnet_state = handle.state::<DesktopTsnetHostManager>();
                        let p2p_state = handle.state::<DesktopP2pHostManager>();
                        let iroh_status = p2p_state.status(&p2p_cfg_path, backend_addr).await.ok();
                        if handle.state::<ManagedBackend>().is_exiting() {
                            return;
                        }
                        let _ = tsnet_state
                            .start(
                                res_dir.as_deref(),
                                current_target_triple(),
                                &state_dir,
                                &p2p_cfg_path,
                                backend_addr,
                                None,
                                iroh_status.as_ref(),
                            )
                            .await;
                    });
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            get_backend_status,
            restart_backend,
            load_editor_workspace,
            save_editor_workspace,
            open_external_url,
            take_pending_deep_links,
            scan_local_media_folder,
            extract_local_raw_preview,
            compute_local_file_sha256,
            upload_local_asset_chunked,
            mobile_p2p_status,
            mobile_p2p_start,
            mobile_p2p_stop,
            mobile_p2p_rotate_token,
            mobile_tsnet_status,
            mobile_tsnet_start,
            mobile_tsnet_stop,
            mobile_tsnet_logout,
            mobile_tsnet_rotate_token
        ])
        .build(tauri::generate_context!())
        .expect("error while building Portrait Craft desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            let state = app_handle.state::<ManagedBackend>();
            state.shutdown();
            let tsnet_state = app_handle.state::<DesktopTsnetHostManager>();
            tauri::async_runtime::block_on(tsnet_state.shutdown());
            let p2p_state = app_handle.state::<DesktopP2pHostManager>();
            tauri::async_runtime::block_on(p2p_state.shutdown());
        }
    });
}

#[cfg(test)]
mod tests {
    fn log_dir() -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("portrait-craft-log-{}", rand::random::<u64>()));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn rotates_one_log_and_keeps_both_spawn_attempts() {
        let dir = log_dir();
        let path = dir.join("sidecar.log");
        let prev = dir.join("sidecar.prev.log");
        std::fs::write(&prev, "older").unwrap();
        std::fs::write(&path, "previous failure").unwrap();
        super::rotate_sidecar_log(&dir);
        drop(super::open_sidecar_log_stdio(
            Some(&dir),
            "sidecar",
            "engine",
            1234,
        ));
        drop(super::open_sidecar_log_stdio(
            Some(&dir),
            "uv_dev",
            "uv",
            1234,
        ));
        assert_eq!(std::fs::read_to_string(&prev).unwrap(), "previous failure");
        let current = std::fs::read_to_string(&path).unwrap();
        assert!(current.contains("mode=sidecar"));
        assert!(current.contains("mode=uv_dev"));
        assert!(!current.contains("previous failure"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_rotation_does_not_truncate_the_only_log() {
        let dir = log_dir();
        let path = dir.join("sidecar.log");
        std::fs::write(&path, "original failure\n").unwrap();
        std::fs::create_dir(dir.join("sidecar.prev.log")).unwrap();
        super::rotate_sidecar_log(&dir);
        drop(super::open_sidecar_log_stdio(
            Some(&dir),
            "sidecar",
            "engine",
            1234,
        ));
        let current = std::fs::read_to_string(path).unwrap();
        assert!(current.starts_with("original failure"));
        assert!(current.contains("mode=sidecar"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn early_exit_during_publication_survives_repeated_polling() {
        let state = super::ManagedBackend::new();
        let dir = log_dir();
        let log = dir.join("sidecar.log");
        std::fs::write(&log, "failed to initialize\n").unwrap();
        state.set_log_path(Some(log.clone()));
        assert!(state.try_begin_starting());
        #[cfg(unix)]
        let mut child = std::process::Command::new("sh")
            .args(["-c", "exit 23"])
            .spawn()
            .unwrap();
        #[cfg(target_os = "windows")]
        let mut child = std::process::Command::new("cmd.exe")
            .args(["/D", "/C", "exit 23"])
            .spawn()
            .unwrap();
        child.wait().unwrap();
        state.child.lock().unwrap().process = Some(child);
        assert_eq!(state.poll_child(), (true, false, None));
        state.set_starting(false);
        let first = state.poll_child();
        assert_eq!(first.2.unwrap().code(), Some(23));
        assert_eq!(first, state.poll_child());
        assert_eq!(
            state.get_last_error().as_deref(),
            Some("failed to initialize")
        );
        assert_eq!(
            std::fs::read_to_string(log)
                .unwrap()
                .matches("code=23")
                .count(),
            1
        );
        assert!(state.try_begin_starting());
        state.set_starting(false);
        assert_eq!(state.poll_child(), (false, false, None));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn unix_signal_is_preserved_when_no_exit_code_exists() {
        use std::os::unix::process::ExitStatusExt;
        let status = std::process::ExitStatus::from_raw(libc::SIGTERM);
        assert_eq!(status.code(), None);
        assert_eq!(super::exit_signal(status), Some(libc::SIGTERM));
        assert_eq!(super::format_backend_exit(status), "signal=15");
    }

    #[test]
    fn busy_preferred_port_is_left_alone() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert_ne!(super::negotiate_available_loopback_port(port), port);
        assert!(super::is_port_reachable(port));
    }

    #[test]
    fn store_uses_its_own_default_endpoint_and_ignores_developer_overrides() {
        if cfg!(feature = "microsoft-store") {
            assert_eq!(super::ManagedBackend::new().active_port(), 8766);
            assert_eq!(super::developer_override("PATH"), None);
        } else {
            assert_eq!(super::ManagedBackend::new().active_port(), 8765);
            assert_eq!(super::developer_override("PATH"), std::env::var("PATH").ok());
        }
    }

    use super::{
        current_target_triple, looks_like_portrait_craft_health,
        parse_windows_netstat_listening_pids, sidecar_candidate_filenames,
        validate_external_https_url, validate_portraitcraft_deep_link,
    };

    #[test]
    fn recognizes_portrait_craft_health_payload_and_rejects_unrelated_services() {
        let pc_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\",\"version\":\"0.3.0\",\"tools\":{\"photocraft\":{\"available\":true},\"rawpy\":{\"available\":true}}}";
        assert!(looks_like_portrait_craft_health(pc_resp));

        let unrelated = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\",\"service\":\"other-app\"}";
        assert!(!looks_like_portrait_craft_health(unrelated));

        let err_resp = "HTTP/1.1 500 Internal Server Error\r\n\r\n{\"status\":\"ok\",\"rawpy\":{}}";
        assert!(!looks_like_portrait_craft_health(err_resp));
    }

    #[test]
    fn parses_windows_netstat_listening_pids_for_target_port_only() {
        let sample = "\
  TCP    127.0.0.1:8533         127.0.0.1:8765         ESTABLISHED     56640
  TCP    127.0.0.1:8765         0.0.0.0:0              LISTENING       53752
  TCP    127.0.0.1:8765         127.0.0.1:2659         TIME_WAIT       0
  TCP    0.0.0.0:8765           0.0.0.0:0              LISTENING       60001
  TCP    127.0.0.1:18765        0.0.0.0:0              LISTENING       77777
";
        let pids = parse_windows_netstat_listening_pids(sample, 8765);
        assert_eq!(pids, vec![53752, 60001]);
    }

    #[test]
    fn resolves_windows_sidecar_candidates_in_priority_order() {
        let names = sidecar_candidate_filenames("x86_64-pc-windows-msvc", true);
        assert_eq!(
            names,
            vec![
                "portrait-craft-backend.exe".to_string(),
                "portrait-craft-backend-x86_64-pc-windows-msvc.exe".to_string(),
            ]
        );
    }

    #[test]
    fn resolves_unix_sidecar_candidates_without_exe_extension() {
        let names = sidecar_candidate_filenames("aarch64-apple-darwin", false);
        assert_eq!(
            names,
            vec![
                "portrait-craft-backend".to_string(),
                "portrait-craft-backend-aarch64-apple-darwin".to_string(),
            ]
        );
    }

    #[test]
    fn target_triple_is_non_empty() {
        assert!(!current_target_triple().is_empty());
    }

    #[test]
    fn validates_external_https_urls_strictly() {
        assert!(validate_external_https_url(
            "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.0"
        )
        .is_ok());
        assert!(validate_external_https_url(
            "https://github.com/chenhaolove89/portrait-craft/issues/new?title=bug&body=details"
        )
        .is_ok());
        assert!(validate_external_https_url("http://github.com/chenhaolove89/portrait-craft").is_err());
        assert!(validate_external_https_url("file:///C:/Windows/System32/calc.exe").is_err());
        assert!(validate_external_https_url("https://github.com/a & calc.exe").is_err());
        assert!(validate_external_https_url("https://github.com/a&b").is_err());
        assert!(validate_external_https_url("https://github.com/a;calc").is_err());
        assert!(validate_external_https_url("https://localhost/test").is_err());
    }

    #[test]
    fn validates_portraitcraft_deep_links_strictly() {
        assert!(validate_portraitcraft_deep_link(
            "portraitcraft://preset/install?code=PC2-eJzLSM3JyQcAAwgBaw"
        )
        .is_ok());
        assert!(validate_portraitcraft_deep_link(
            "portraitcraft://preset/install?url=https%3A%2F%2Fportraitcraft.dev%2Fp.pcpreset"
        )
        .is_ok());
        assert!(validate_portraitcraft_deep_link("https://portraitcraft.dev/?preset=PC2-abc").is_err());
        assert!(validate_portraitcraft_deep_link("portraitcraft://preset/delete?id=1").is_err());
        assert!(validate_portraitcraft_deep_link("portraitcraft://preset/install?foo=bar").is_err());
        assert!(validate_portraitcraft_deep_link("portraitcraft://preset/install?code=PC2-a b").is_err());
    }
}
