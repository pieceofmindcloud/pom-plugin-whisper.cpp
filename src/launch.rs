//! What is particular to whisper.cpp: where its runtime is and how one
//! `whisper-server` is started for one audio deployment. The server binds
//! loopback on the port given here, loads the model the POM sends before it
//! listens (so `GET /` answering means loaded), and gets no secret.

use crate::audio::ServeRequest;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// How long a model may take to load before the load is an error.
pub const LOAD_TIMEOUT_SECS: u64 = 600;
/// The environment variable an operator sets to a runtime built by hand.
pub const RUNTIME_ENV: &str = "POM_WHISPER_RUNTIME_DIR";
/// What the server decodes itself (miniaudio + stb_vorbis), by name.
pub const FORMATS: &[&str] = &["wav", "mp3", "flac", "ogg"];
pub const TASKS: &[&str] = &["transcribe", "translate"];

/// One start of a `whisper-server`.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Added to a cleared environment (`PATH` and `HOME` are kept).
    pub env: Vec<(String, String)>,
    /// A GET that answers 200 once the model is loaded.
    pub health_path: String,
}

/// What a usable runtime directory holds.
pub fn is_runtime(dir: &Path) -> bool {
    server_program(dir).is_file()
}

/// The server inside a runtime, with the platform's suffix (`.exe` on Windows).
pub fn server_program(runtime: &Path) -> PathBuf {
    runtime.join(format!("bin/server{}", std::env::consts::EXE_SUFFIX))
}

/// A runtime that needs no download, first match wins: the operator's
/// directory, then the `build/runtime` of the source this library was built
/// from (the POM's development rebuild compiles the mounted source), then a
/// copy placed by hand in the plugin directory. A release build then
/// downloads the runtime it pins (`runtime.rs`).
pub fn find_runtime(plugin_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        std::env::var_os(RUNTIME_ENV).map(PathBuf::from),
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("build/runtime")),
        Some(plugin_dir.join("runtime")),
    ];
    candidates.into_iter().flatten().find(|dir| is_runtime(dir))
}

/// The version a runtime reports, for the dashboard (`RUNTIME.json`).
pub fn runtime_version(runtime: &Path) -> Option<String> {
    let text = std::fs::read_to_string(runtime.join("RUNTIME.json")).ok()?;
    let info: Value = serde_json::from_str(&text).ok()?;
    let version = info["version"].as_str()?;
    Some(match info["backend"].as_str() {
        Some(backend) => format!("{version} ({backend})"),
        None => version.to_owned(),
    })
}

/// The one GPU this server runs on and how to pin it: whisper.cpp uses a
/// single device, so the first the deployment chose. `None` = the default
/// device (Apple silicon, CPU, or the only GPU).
fn gpu_pin(request: &ServeRequest) -> Option<(&'static str, String)> {
    let first = *request.gpus.first()?;
    let device = request
        .gpu_devices
        .iter()
        .find(|device| device["index"].as_u64() == Some(u64::from(first)));
    let vendor = device.and_then(|device| device["vendor"].as_str());
    let ordinal = device
        .and_then(|device| device["ordinal"].as_u64())
        .unwrap_or(u64::from(first));
    match vendor {
        Some("amd") => Some(("HIP_VISIBLE_DEVICES", ordinal.to_string())),
        Some("nvidia") => Some(("CUDA_VISIBLE_DEVICES", ordinal.to_string())),
        // An older node sends NVIDIA indices only.
        None => Some(("CUDA_VISIBLE_DEVICES", first.to_string())),
        Some(_) => None,
    }
}

pub fn command(runtime: &Path, request: &ServeRequest, port: u16) -> Launch {
    let setting = |key: &str| request.settings.get(key);
    let threads = setting("threads").and_then(Value::as_u64).unwrap_or(4);
    let mut args = vec![
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--model".into(),
        request.model_path.display().to_string(),
        "--threads".into(),
        threads.to_string(),
    ];
    let flash = setting("flash_attn")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    args.push(
        if flash {
            "--flash-attn"
        } else {
            "--no-flash-attn"
        }
        .into(),
    );
    if let Some(beam) = setting("beam_size").and_then(Value::as_u64) {
        args.extend(["--beam-size".into(), beam.to_string()]);
    }
    let use_gpu = setting("use_gpu").and_then(Value::as_bool).unwrap_or(true);
    if !use_gpu {
        args.push("--no-gpu".into());
    }
    let mut env = vec![(
        "LD_LIBRARY_PATH".into(),
        runtime.join("lib").display().to_string(),
    )];
    if let Some((name, value)) = gpu_pin(request).filter(|_| use_gpu) {
        env.push((name.into(), value));
    }
    Launch {
        program: server_program(runtime),
        args,
        env,
        health_path: "/".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(value: Value) -> ServeRequest {
        ServeRequest::from_json(&value).unwrap()
    }

    #[test]
    fn the_server_listens_on_loopback_with_the_model_and_no_secret() {
        let serve = request(
            json!({"deploy_id": "d1", "model_path": crate::test_abs("/models/ggml-base.bin")}),
        );
        let launch = command(Path::new("/rt"), &serve, 4242);
        let args = launch.args.join(" ");
        assert!(args.contains("--host 127.0.0.1 --port 4242"));
        assert!(args.contains(&format!(
            "--model {}",
            crate::test_abs("/models/ggml-base.bin")
        )));
        assert!(args.contains("--threads 4 --flash-attn"));
        assert_eq!(launch.program, server_program(Path::new("/rt")));
        assert_eq!(launch.health_path, "/");
        assert!(!args.contains("key") && !args.contains("token"));
    }

    #[test]
    fn the_chosen_gpu_is_pinned_by_its_vendor() {
        let devices = json!([
            {"index": 0, "vendor": "nvidia", "ordinal": 0},
            {"index": 1, "vendor": "amd", "ordinal": 0}
        ]);
        let amd = request(
            json!({"deploy_id": "d", "model_path": crate::test_abs("/m.bin"), "gpus": [1], "gpu_devices": devices}),
        );
        let env = command(Path::new("/rt"), &amd, 1).env;
        assert!(env.contains(&("HIP_VISIBLE_DEVICES".into(), "0".into())));
        let nvidia = request(
            json!({"deploy_id": "d", "model_path": crate::test_abs("/m.bin"), "gpus": [0, 1], "gpu_devices": devices}),
        );
        let env = command(Path::new("/rt"), &nvidia, 1).env;
        assert!(env.contains(&("CUDA_VISIBLE_DEVICES".into(), "0".into())));
        let none = request(json!({"deploy_id": "d", "model_path": crate::test_abs("/m.bin")}));
        assert_eq!(command(Path::new("/rt"), &none, 1).env.len(), 1);
    }

    #[test]
    fn settings_map_to_flags_and_cpu_only_drops_the_gpu() {
        let serve = request(
            json!({"deploy_id": "d", "model_path": crate::test_abs("/m.bin"), "gpus": [0],
            "settings": {"threads": 8, "flash_attn": false, "beam_size": 5, "use_gpu": false}}),
        );
        let launch = command(Path::new("/rt"), &serve, 1);
        let args = launch.args.join(" ");
        assert!(args.contains("--threads 8 --no-flash-attn --beam-size 5 --no-gpu"));
        assert_eq!(launch.env.len(), 1, "no device pinned without the GPU");
    }
}
