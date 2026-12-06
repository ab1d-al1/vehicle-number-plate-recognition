#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, RunEvent, State};

struct Backend {
    url: String,
    child: Mutex<Child>,
}

fn ready(address: SocketAddr) -> bool {
    let timeout = Duration::from_millis(400);
    let Ok(mut socket) = TcpStream::connect_timeout(&address, timeout) else {
        return false;
    };
    let mut response = String::new();
    socket.set_read_timeout(Some(timeout)).is_ok()
        && socket
            .write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
            .is_ok()
        && socket.read_to_string(&mut response).is_ok()
        && response.starts_with("HTTP/1.1 200")
        && response.contains("\"service\":\"alpr-backend\"")
}

fn launch(app: &tauri::AppHandle) -> Result<Backend, Box<dyn std::error::Error>> {
    let address = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let data = app.path().app_local_data_dir()?;
    let weights = std::env::var_os("ALPR_WEIGHTS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| data.join("weights"));
    fs::create_dir_all(weights.join("detectors"))?;
    fs::create_dir_all(weights.join("ocr"))?;
    fs::create_dir_all(&data)?;
    let log_path = data.join(format!("backend-{}.log", std::process::id()));
    let log = File::create(&log_path)?;
    let mut command = Command::new(app.path().resource_dir()?.join("sidecar/alpr-backend.exe"));
    #[cfg(windows)]
    command.creation_flags(0x08000000); // CREATE_NO_WINDOW; retain redirected stdio.
    let mut child = command
        .args(["--host", "127.0.0.1", "--port", &address.port().to_string()])
        .env("ALPR_WEIGHTS_DIR", weights)
        .env("YOLO_OFFLINE", "true")
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        if let Some(status) = child.try_wait()? {
            return Err(format!("Backend exited ({status}); see {}", log_path.display()).into());
        }
        if ready(address) {
            return Ok(Backend {
                url: format!("http://{address}"),
                child: Mutex::new(child),
            });
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("Backend readiness timeout; see {}", log_path.display()).into());
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[tauri::command]
fn backend_url(state: State<'_, Backend>) -> String {
    state.url.clone()
}

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            app.manage(launch(app.handle())?);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![backend_url])
        .build(tauri::generate_context!())
        .expect("desktop startup failed")
        .run(|app, event| {
            if matches!(event, RunEvent::Exit) {
                if let Ok(mut child) = app.state::<Backend>().child.lock() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        });
}
