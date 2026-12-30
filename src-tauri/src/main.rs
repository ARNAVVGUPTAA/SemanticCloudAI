#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use semantic_cloud::DesktopService;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tauri::{Manager, State};
use tauri_plugin_dialog::DialogExt;

type Service = Arc<Mutex<Result<DesktopService, String>>>;

#[tauri::command]
async fn api(
    request: tauri::ipc::Request<'_>,
    state: State<'_, Service>,
) -> Result<serde_json::Value, String> {
    let path = request
        .headers()
        .get("x-sc-path")
        .and_then(|v| v.to_str().ok())
        .ok_or("Missing request path")?
        .to_owned();
    let method = request
        .headers()
        .get("x-sc-method")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("GET")
        .to_owned();
    let body = match request.body() {
        tauri::ipc::InvokeBody::Raw(bytes) => bytes.clone(),
        _ => Vec::new(),
    };
    if body.len() > 32 * 1024 * 1024 {
        return Err("File exceeds 32 MiB".into());
    }
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut state = state
            .lock()
            .map_err(|_| "Backend unavailable".to_string())?;
        let service = state.as_mut().map_err(|s| s.clone())?;
        service
            .request(&path, &method, body)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn choose_folder(
    app: tauri::AppHandle,
    state: State<'_, Service>,
) -> Result<Option<String>, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let Some(path) = app
            .dialog()
            .file()
            .set_title("Choose a folder to watch")
            .blocking_pick_folder()
        else {
            return Ok(None);
        };
        let path = path.into_path().map_err(|e| e.to_string())?;
        let mut state = state
            .lock()
            .map_err(|_| "Backend unavailable".to_string())?;
        let service = state.as_mut().map_err(|s| s.clone())?;
        service
            .choose_folder(path)
            .map(Some)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app|{
            let model=app.path().resource_dir()?.join("model");
            let state:Service=Arc::new(Mutex::new(Err("Loading the local search engine…".into())));
            app.manage(state.clone());
            std::thread::spawn(move||{
                let backend=DesktopService::open(Some(model)).map_err(|e|format!("Could not start search: {e}. Run semantic-cloud setup to check the model and extraction tools."));
                if let Ok(mut guard)=state.lock(){*guard=backend;}
                loop{
                    if let Ok(mut guard)=state.lock(){if let Ok(service)=guard.as_mut(){if let Err(err)=service.tick(){eprintln!("Indexing failed: {err}")}}}
                    std::thread::sleep(Duration::from_millis(50));
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![api,choose_folder])
        .run(tauri::generate_context!())
        .expect("Could not start the Semantic Cloud window");
}
