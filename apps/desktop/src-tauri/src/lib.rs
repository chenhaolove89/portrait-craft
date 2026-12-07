use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tauri::Manager;

#[tauri::command]
fn get_backend_url() -> Option<String> {
    std::env::var("PORTRAIT_CRAFT_API_URL").ok()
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
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            load_editor_workspace,
            save_editor_workspace
        ])
        .run(tauri::generate_context!())
        .expect("error while running Portrait Craft desktop application");
}
