#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use std::{process::{Child, Command}, sync::Mutex, thread, time::Duration};
use tauri::{Manager, RunEvent, State};

struct BackendProcess(Mutex<Option<Child>>);

fn start_backend(state: &BackendProcess, app: &tauri::AppHandle) -> Result<(), String> {
    let mut child = state.0.lock().map_err(|_| "backend process lock poisoned")?;
    if child.is_some() { return Ok(()); }
    let resource = app.path().resource_dir().map_err(|e| e.to_string())?;
    let candidates = if cfg!(windows) {
        vec![resource.join("alpr-backend-x86_64-pc-windows-msvc.exe"), resource.join("alpr-backend.exe")]
    } else { vec![resource.join("alpr-backend")] };
    let binary = candidates.into_iter().find(|path| path.exists());
    let spawned = if let Some(binary) = binary {
        Command::new(binary).arg("--host").arg("127.0.0.1").arg("--port").arg("8000").spawn()
    } else if cfg!(debug_assertions) {
        // Development fallback only. Packaged builds must contain the sidecar.
        Command::new("python").args(["-m", "backend.main", "--host", "127.0.0.1", "--port", "8000"]).current_dir(resource).spawn()
    } else {
        return Err("Packaged backend sidecar is missing from the application resources".into());
    };
    *child = Some(spawned.map_err(|e| format!("failed to start backend: {e}"))?);
    // Give the sidecar a short readiness window; the frontend also retries health checks.
    thread::sleep(Duration::from_millis(250));
    Ok(())
}

fn stop_backend(state: &BackendProcess) {
    if let Ok(mut child) = state.0.lock() { if let Some(mut process) = child.take() { let _ = process.kill(); let _ = process.wait(); } }
}

#[tauri::command]
fn backend_url() -> &'static str { "http://127.0.0.1:8000" }

#[tauri::command]
fn ensure_backend(state: State<'_, BackendProcess>, app: tauri::AppHandle) -> Result<(), String> { start_backend(&state, &app) }

pub fn run() {
    let state = BackendProcess(Mutex::new(None));
    tauri::Builder::default().manage(state)
        .setup(|app| { let state = app.state::<BackendProcess>(); start_backend(&state, app.handle())?; Ok(()) })
        .invoke_handler(tauri::generate_handler![backend_url, ensure_backend])
        .build(tauri::generate_context!()).expect("error while building ALPR desktop application")
        .run(|app, event| { if matches!(event, RunEvent::Exit) { stop_backend(&app.state::<BackendProcess>()); } });
}
