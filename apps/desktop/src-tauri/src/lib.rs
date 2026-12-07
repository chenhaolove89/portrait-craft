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
}

impl ManagedBackend {
    fn new() -> Self {
        Self {
            child: Mutex::new(None),
            auto_started: Mutex::new(false),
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

fn try_autostart_backend(state: &ManagedBackend) {
    if let Ok(url) = std::env::var("PORTRAIT_CRAFT_API_URL") {
        if !url.is_empty() && !url.contains("127.0.0.1:8765") && !url.contains("localhost:8765") {
            return;
        }
    }
    if std::env::var("PORTRAIT_CRAFT_NO_AUTOSTART").ok().as_deref() == Some("1") {
        return;
    }
    if is_local_backend_reachable() {
        return;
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
    }
}

#[tauri::command]
fn get_backend_url() -> Option<String> {
    std::env::var("PORTRAIT_CRAFT_API_URL").ok()
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, ManagedBackend>) -> serde_json::Value {
    let auto_started = state.auto_started.lock().map(|v| *v).unwrap_or(false);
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(ManagedBackend::new())
        .setup(|app| {
            let state = app.state::<ManagedBackend>();
            try_autostart_backend(&state);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            get_backend_status,
            load_editor_workspace,
            save_editor_workspace
        ])
        .build(tauri::generate_context!())
        .expect("error while building Portrait Craft desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            let state = app_handle.state::<ManagedBackend>();
            state.shutdown();
        }
    });
}
