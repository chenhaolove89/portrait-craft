#[tauri::command]
fn get_backend_url() -> String {
    std::env::var("PORTRAIT_CRAFT_API_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8765".to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .run(tauri::generate_context!())
        .expect("error while running Portrait Craft desktop application");
}
