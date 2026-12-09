pub mod p2p_host;

use p2p_host::{DesktopP2pHostManager, DesktopP2pHostStatus, DesktopP2pStartOptions};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct ManagedBackend {
    child: Mutex<Option<Child>>,
    auto_started: Mutex<bool>,
    launch_mode: Mutex<&'static str>,
}

impl ManagedBackend {
    fn new() -> Self {
        Self {
            child: Mutex::new(None),
            auto_started: Mutex::new(false),
            launch_mode: Mutex::new("none"),
        }
    }

    fn set_launch_mode(&self, mode: &'static str) {
        if let Ok(mut guard) = self.launch_mode.lock() {
            *guard = mode;
        }
    }

    fn shutdown(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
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
            search_dirs.push(parent.to_path_buf());
            search_dirs.push(parent.join("binaries"));
            search_dirs.push(parent.join("resources"));
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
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

fn is_local_backend_reachable() -> bool {
    let addr: SocketAddr = "127.0.0.1:8765".parse().expect("valid loopback addr");
    TcpStream::connect_timeout(&addr, Duration::from_millis(160)).is_ok()
}

fn discover_backend_dir() -> Option<PathBuf> {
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

fn try_autostart_backend(app: &tauri::AppHandle, state: &ManagedBackend) {
    if let Ok(url) = std::env::var("PORTRAIT_CRAFT_API_URL") {
        if !url.is_empty() && !url.contains("127.0.0.1:8765") && !url.contains("localhost:8765") {
            state.set_launch_mode("external");
            return;
        }
    }
    if std::env::var("PORTRAIT_CRAFT_NO_AUTOSTART").ok().as_deref() == Some("1") {
        return;
    }
    if is_local_backend_reachable() {
        state.set_launch_mode("external");
        return;
    }

    if let Some(sidecar_bin) = discover_sidecar_binary(app) {
        let mut command = Command::new(&sidecar_bin);
        command
            .args(["--host", "127.0.0.1", "--port", "8765"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Ok(data_dir) = app.path().app_local_data_dir() {
            let _ = fs::create_dir_all(&data_dir);
            command
                .arg("--data-dir")
                .arg(&data_dir)
                .env("PORTRAIT_CRAFT_DATA_DIR", &data_dir);
        }
        #[cfg(target_os = "windows")]
        {
            command.creation_flags(CREATE_NO_WINDOW);
        }
        if let Ok(child) = command.spawn() {
            if let Ok(mut guard) = state.child.lock() {
                *guard = Some(child);
            }
            if let Ok(mut flag) = state.auto_started.lock() {
                *flag = true;
            }
            state.set_launch_mode("sidecar");
            return;
        }
    }

    let Some(backend_dir) = discover_backend_dir() else {
        return;
    };

    let mut command = Command::new("uv");
    command
        .current_dir(&backend_dir)
        .args([
            "run",
            "portrait-craft",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        command.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(child) = command.spawn() {
        if let Ok(mut guard) = state.child.lock() {
            *guard = Some(child);
        }
        if let Ok(mut flag) = state.auto_started.lock() {
            *flag = true;
        }
        state.set_launch_mode("uv_dev");
    }
}

#[tauri::command]
fn get_backend_url() -> Option<String> {
    std::env::var("PORTRAIT_CRAFT_API_URL").ok()
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, ManagedBackend>) -> serde_json::Value {
    let auto_started = state.auto_started.lock().map(|v| *v).unwrap_or(false);
    let launch_mode = state.launch_mode.lock().map(|v| *v).unwrap_or("none");
    let running_child = state
        .child
        .lock()
        .ok()
        .and_then(|mut g| g.as_mut().map(|c| c.try_wait().ok().flatten().is_none()))
        .unwrap_or(false);
    serde_json::json!({
        "auto_started": auto_started,
        "managed_running": running_child,
        "reachable": is_local_backend_reachable(),
        "launch_mode": launch_mode,
    })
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
        return Err("Only https:// URLs are permitted.".to_string());
    }
    if trimmed.len() < 12 || trimmed.len() > 2048 {
        return Err("URL length is out of allowed bounds.".to_string());
    }
    if trimmed.chars().any(|c| {
        c.is_whitespace()
            || c.is_control()
            || matches!(c, '"' | '\'' | '`' | '<' | '>' | '|' | '&' | ';' | '\\')
    }) {
        return Err("URL contains forbidden characters.".to_string());
    }
    let after_scheme = &trimmed["https://".len()..];
    let host = after_scheme.split('/').next().unwrap_or("");
    if host.is_empty() || !host.contains('.') || host.starts_with('.') || host.ends_with('.') {
        return Err("URL host is invalid.".to_string());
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
    Err("Unsupported platform for opening external URLs.".to_string())
}

fn p2p_host_config_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_local_data_dir()
        .map(|path| path.join("mobile-p2p-host.json"))
        .map_err(|error| error.to_string())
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
) -> Result<DesktopP2pHostStatus, String> {
    let cfg_path = p2p_host_config_path(&app)?;
    let backend_addr = p2p_host::resolve_local_backend_addr();
    manager.rotate_token(&cfg_path, backend_addr).await
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(ManagedBackend::new())
        .manage(DesktopP2pHostManager::default())
        .setup(|app| {
            let state = app.state::<ManagedBackend>();
            try_autostart_backend(app.handle(), &state);
            if let Ok(cfg_path) = p2p_host_config_path(app.handle()) {
                if p2p_host::should_autostart_from_disk(&cfg_path) {
                    let handle = app.handle().clone();
                    let backend_addr = p2p_host::resolve_local_backend_addr();
                    tauri::async_runtime::spawn(async move {
                        let p2p_state = handle.state::<DesktopP2pHostManager>();
                        let _ = p2p_state.start(&cfg_path, backend_addr, None).await;
                    });
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            get_backend_status,
            load_editor_workspace,
            save_editor_workspace,
            open_external_url,
            mobile_p2p_status,
            mobile_p2p_start,
            mobile_p2p_stop,
            mobile_p2p_rotate_token
        ])
        .build(tauri::generate_context!())
        .expect("error while building Portrait Craft desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            let p2p_state = app_handle.state::<DesktopP2pHostManager>();
            tauri::async_runtime::block_on(p2p_state.shutdown());
            let state = app_handle.state::<ManagedBackend>();
            state.shutdown();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{current_target_triple, sidecar_candidate_filenames, validate_external_https_url};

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
        assert!(validate_external_https_url("http://github.com/chenhaolove89/portrait-craft").is_err());
        assert!(validate_external_https_url("file:///C:/Windows/System32/calc.exe").is_err());
        assert!(validate_external_https_url("https://github.com/a & calc.exe").is_err());
        assert!(validate_external_https_url("https://github.com/a;calc").is_err());
        assert!(validate_external_https_url("https://localhost/test").is_err());
    }
}
