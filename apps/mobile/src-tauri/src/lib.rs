use serde::Serialize;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MobileRuntimeInfo {
    pub app_name: &'static str,
    pub version: &'static str,
    pub platform: &'static str,
    pub arch: &'static str,
    pub is_mobile_target: bool,
}

#[tauri::command]
fn mobile_runtime_info() -> MobileRuntimeInfo {
    MobileRuntimeInfo {
        app_name: "Portrait Craft Mobile",
        version: env!("CARGO_PKG_VERSION"),
        platform: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        is_mobile_target: cfg!(mobile),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![mobile_runtime_info])
        .run(tauri::generate_context!())
        .expect("error while running Portrait Craft Mobile");
}
