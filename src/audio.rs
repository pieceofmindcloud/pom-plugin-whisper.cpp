//! The audio deployments this machine serves: one `whisper-server` per
//! deployment, started when the POM serves it here (`audio.serve`) and
//! stopped when the POM releases it (`audio.release`). The contract is
//! `docs/IMPLEMENTATION.md` section 2.
//!
//! One manager thread owns every server process. `query` never waits on it:
//! commands go through a channel and the state is read from a shared
//! snapshot. Each child starts from that long-lived thread in its own process
//! group with `stdin` closed and its output in `run/engine.log`; on Linux it
//! gets the parent-death signal, on macOS (no such signal) its PID is kept in
//! `run/<deploy_id>.pid` and a stale one is stopped at the next start, so a
//! killed plugin host never strands GPU memory for long. What is served is
//! kept in `served.json` and served again when the plugin starts.

use crate::bridge::{Bridge, Counts};
use crate::http;
use crate::launch::{self, Launch};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(500);
/// How long a server may take to stop before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(15);
/// Restarts of a server that dies on its own before it stays in `error`.
const RESTART_BUDGET: u32 = 3;
const RESTART_DELAY: Duration = Duration::from_secs(5);

/// A deployment id: what the node names a deployment by. It becomes a file
/// name (`run/<id>.pid`), so it is kept to a safe alphabet.
pub fn valid_deploy_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
        && !id.starts_with('.')
}

/// What the POM sends in `audio.serve`.
#[derive(Debug, Clone, PartialEq)]
pub struct ServeRequest {
    pub deploy_id: String,
    /// The name the network knows the deployment by (the API's `model`).
    pub name: String,
    pub model_path: PathBuf,
    /// The node's GPU indices the deployment chose; whisper.cpp uses the
    /// first. Empty = the default device.
    pub gpus: Vec<u32>,
    /// Every GPU of the machine: `{index, vendor, ordinal, name, vram_total_mb}`.
    pub gpu_devices: Vec<Value>,
    /// The settings the deployment chose (`crate::settings`).
    pub settings: Map<String, Value>,
}

impl ServeRequest {
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let deploy_id = value["deploy_id"]
            .as_str()
            .filter(|id| valid_deploy_id(id))
            .ok_or("deploy_id is missing or not [A-Za-z0-9_.-]{1,64}")?
            .to_owned();
        let model_path = value["model_path"]
            .as_str()
            .filter(|path| !path.is_empty())
            .ok_or("model_path is missing")?;
        let model_path = PathBuf::from(model_path);
        if !model_path.is_absolute() {
            return Err("model_path must be absolute".into());
        }
        let name = value["name"]
            .as_str()
            .filter(|name| !name.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| deploy_id.clone());
        Ok(Self {
            deploy_id,
            name,
            model_path,
            gpus: value["gpus"]
                .as_array()
                .map(|list| {
                    list.iter()
                        .filter_map(Value::as_u64)
                        .filter(|gpu| *gpu < 64)
                        .map(|gpu| gpu as u32)
                        .collect()
                })
                .unwrap_or_default(),
            gpu_devices: value["gpu_devices"].as_array().cloned().unwrap_or_default(),
            settings: crate::settings::select(&value["settings"]),
        })
    }

    /// The same request as the node would send it, for `served.json`.
    pub fn to_json(&self) -> Value {
        json!({
            "deploy_id": self.deploy_id,
            "name": self.name,
            "model_path": self.model_path,
            "gpus": self.gpus,
            "gpu_devices": self.gpu_devices,
            "settings": self.settings,
        })
    }

    /// What is refused before anything starts.
    pub fn check(&self) -> Result<(), String> {
        if !self.model_path.is_file() {
            return Err(format!(
                "the model {} is not on this machine",
                self.model_path.display()
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Loading,
    Ready,
    Error,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Loading => "loading",
            Phase::Ready => "ready",
            Phase::Error => "error",
        }
    }
}

/// One served deployment as the screen and the node see it.
#[derive(Debug, Clone)]
pub struct Deployment {
    pub request: ServeRequest,
    pub phase: Phase,
    pub detail: Option<String>,
    /// The server's loopback port while it runs.
    pub port: Option<u16>,
    pub since: Instant,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub runtime: Option<PathBuf>,
    pub runtime_version: Option<String>,
    /// The pinned runtime being downloaded (`downloading 42%`), or why the
    /// download failed.
    pub installing: Option<String>,
    pub deployments: BTreeMap<String, Deployment>,
}

impl Snapshot {
    fn deployment_json(&self, deployment: &Deployment, counts: &Counts) -> Value {
        json!({
            "deploy_id": deployment.request.deploy_id,
            "name": deployment.request.name,
            "state": deployment.phase.as_str(),
            "detail": deployment.detail,
            "model_path": deployment.request.model_path.display().to_string(),
            "gpus": deployment.request.gpus,
            "in_flight": counts.of(&deployment.request.deploy_id),
            "seconds_in_state": deployment.since.elapsed().as_secs(),
        })
    }

    /// For the POM (`audio.status`) and the screen: never a secret, never
    /// audio or text.
    pub fn status_json(&self, counts: &Counts) -> Value {
        json!({
            "runtime": {"ready": self.runtime.is_some(), "version": self.runtime_version,
                        "installing": self.installing},
            "in_flight": counts.total(),
            "deployments": self
                .deployments
                .values()
                .map(|deployment| self.deployment_json(deployment, counts))
                .collect::<Vec<_>>(),
        })
    }

    /// The service the POM draws next to this machine (`host.services`).
    pub fn service(&self, counts: &Counts) -> Value {
        let phases: Vec<Phase> = self.deployments.values().map(|d| d.phase).collect();
        let (status, detail) = if let (None, Some(installing)) = (&self.runtime, &self.installing) {
            ("installing", installing.clone())
        } else if self.runtime.is_none() {
            (
                "waiting",
                format!("no {} runtime on this machine", crate::PLUGIN_CODE),
            )
        } else if phases.is_empty() {
            ("ready", "no audio model served".to_owned())
        } else if phases.contains(&Phase::Error) {
            let failed = self
                .deployments
                .values()
                .find(|d| d.phase == Phase::Error)
                .and_then(|d| d.detail.clone())
                .unwrap_or_default();
            ("error", failed)
        } else if phases.contains(&Phase::Loading) {
            ("starting", "loading an audio model".to_owned())
        } else {
            let names: Vec<&str> = self
                .deployments
                .values()
                .map(|d| d.request.name.as_str())
                .collect();
            ("ready", names.join(", "))
        };
        json!({
            "id": crate::PLUGIN_CODE,
            "kind": "audio",
            "name": "Whisper",
            "status": status,
            "version": self.runtime_version,
            "detail": detail.chars().take(190).collect::<String>(),
            "tasks": launch::TASKS,
            "formats": launch::FORMATS,
            "models": self.deployments.values().map(|deployment| json!({
                "deploy_id": deployment.request.deploy_id,
                "name": deployment.request.name,
                "file": deployment.request.model_path.file_name()
                    .map(|name| name.to_string_lossy().into_owned()),
                "state": deployment.phase.as_str(),
                "in_flight": counts.of(&deployment.request.deploy_id),
            })).collect::<Vec<_>>(),
            "in_flight": counts.total(),
            "settings": crate::settings::schema(),
            // The POM's Logs screen gives this service a tab, read through `rpc.logs`.
            "logs": true,
        })
    }
}

enum Order {
    Serve(Box<ServeRequest>),
    Release(String),
    Stop,
}

pub struct Audio {
    shared: Arc<Mutex<Snapshot>>,
    orders: Sender<Order>,
    manager: Option<JoinHandle<()>>,
    bridge: Option<Bridge>,
    log: PathBuf,
}

impl Audio {
    pub fn start(base: PathBuf) -> Result<Self, String> {
        let run = base.join("run");
        fs::create_dir_all(&run).map_err(|error| format!("{}: {error}", run.display()))?;
        let shared = Arc::new(Mutex::new(Snapshot::default()));
        let reader = Arc::clone(&shared);
        let bridge = Bridge::start(Arc::new(move |deploy_id: &str| {
            let snapshot = reader.lock().unwrap_or_else(PoisonError::into_inner);
            snapshot
                .deployments
                .get(deploy_id)
                .filter(|deployment| deployment.phase == Phase::Ready)
                .and_then(|deployment| deployment.port)
        }))?;
        let (orders, receiver) = channel();
        // What was served before the plugin host stopped is served again.
        for request in read_served(&base) {
            let _ = orders.send(Order::Serve(Box::new(request)));
        }
        let manager = Manager {
            base,
            run: run.clone(),
            shared: Arc::clone(&shared),
            orders: receiver,
            servers: BTreeMap::new(),
            installs: BTreeMap::new(),
        };
        let manager = thread::Builder::new()
            .name(format!("pom-plugin-{}-audio", crate::PLUGIN_CODE))
            .spawn(move || manager.run())
            .map_err(|error| error.to_string())?;
        Ok(Self {
            shared,
            orders,
            manager: Some(manager),
            bridge: Some(bridge),
            log: run.join("engine.log"),
        })
    }

    pub fn snapshot(&self) -> Snapshot {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn counts(&self) -> Counts {
        self.bridge
            .as_ref()
            .map(|bridge| bridge.counts.clone())
            .unwrap_or_default()
    }

    pub fn status_json(&self) -> Value {
        self.snapshot().status_json(&self.counts())
    }

    pub fn service(&self) -> Value {
        self.snapshot().service(&self.counts())
    }

    /// `audio.upstream`: the bridge; with a `deploy_id`, only while that
    /// deployment is ready.
    pub fn upstream_json(&self, deploy_id: Option<&str>) -> Value {
        let Some(bridge) = &self.bridge else {
            return json!({"status": "error", "error": "the bridge is not running"});
        };
        let ready = json!({"status": "ready", "port": bridge.port, "token": bridge.token});
        let Some(deploy_id) = deploy_id else {
            return ready;
        };
        let snapshot = self.snapshot();
        match snapshot.deployments.get(deploy_id) {
            Some(deployment) if deployment.phase == Phase::Ready => ready,
            Some(deployment) if deployment.phase == Phase::Error => {
                json!({"status": "error", "error": deployment.detail})
            }
            Some(_) => json!({"status": "starting"}),
            None => json!({"status": "error", "error": "this deployment is not served here"}),
        }
    }

    pub fn serve(&self, request: ServeRequest) -> Result<(), String> {
        request.check()?;
        self.orders
            .send(Order::Serve(Box::new(request)))
            .map_err(|_| "the audio manager stopped".to_owned())
    }

    pub fn release(&self, deploy_id: &str) -> Result<(), String> {
        if !valid_deploy_id(deploy_id) {
            return Err("deploy_id is missing or invalid".into());
        }
        self.orders
            .send(Order::Release(deploy_id.to_owned()))
            .map_err(|_| "the audio manager stopped".to_owned())
    }

    /// The servers' own output, for the Logs screen.
    pub fn log_tail(&self, lines: usize) -> Vec<String> {
        log_tail(&self.log, lines)
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.bridge = None;
        let _ = self.orders.send(Order::Stop);
        if let Some(manager) = self.manager.take() {
            let _ = manager.join();
        }
    }
}

/// The last `lines` lines of a log, reading at most its last 512 KiB.
fn log_tail(path: &Path, lines: usize) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let length = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    let start = length.saturating_sub(512 * 1024);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    let text = String::from_utf8_lossy(&bytes);
    let mut all: Vec<&str> = text.lines().collect();
    if start > 0 && !all.is_empty() {
        all.remove(0); // a line cut by the window
    }
    all[all.len().saturating_sub(lines)..]
        .iter()
        .map(|line| (*line).to_owned())
        .collect()
}

fn served_file(base: &Path) -> PathBuf {
    base.join("served.json")
}

fn read_served(base: &Path) -> Vec<ServeRequest> {
    let Ok(text) = fs::read_to_string(served_file(base)) else {
        return Vec::new();
    };
    let Ok(Value::Array(list)) = serde_json::from_str(&text) else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|entry| ServeRequest::from_json(entry).ok())
        .collect()
}

fn write_served(base: &Path, requests: &[&ServeRequest]) {
    let file = served_file(base);
    if requests.is_empty() {
        let _ = fs::remove_file(file);
        return;
    }
    let list: Vec<Value> = requests.iter().map(|request| request.to_json()).collect();
    let temporary = file.with_extension("json.tmp");
    if fs::write(&temporary, Value::Array(list).to_string()).is_ok() {
        let _ = fs::rename(temporary, file);
    }
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
}
#[cfg(target_os = "linux")]
extern "C" {
    fn prctl(option: i32, ...) -> i32;
}
const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;

/// One server: its own process group, so a stop reaches every process it
/// started.
struct Group {
    child: Child,
    pid_file: PathBuf,
}

impl Group {
    fn spawn(launch: &Launch, run: &Path, deploy_id: &str) -> Result<Self, String> {
        let pid_file = run.join(format!("{deploy_id}.pid"));
        stop_stale(&pid_file, &launch.program);
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(run.join("engine.log"))
            .map_err(|error| error.to_string())?;
        let errors = log.try_clone().map_err(|error| error.to_string())?;
        let mut command = Command::new(&launch.program);
        command
            .args(&launch.args)
            .current_dir(run)
            .env_clear()
            .envs(
                ["PATH", "HOME"]
                    .iter()
                    .filter_map(|key| std::env::var(key).ok().map(|value| (*key, value))),
            )
            .envs(
                launch
                    .env
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.as_str())),
            )
            // The plugin host's stdin/stdout are its IPC with the node.
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(errors));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
            #[cfg(target_os = "linux")]
            unsafe {
                command.pre_exec(|| {
                    // PR_SET_PDEATHSIG: the child dies with the thread that
                    // spawned it, so spawn only from the manager thread.
                    if prctl(1, SIGTERM) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(not(unix))]
        return Err("this plugin runs on Linux and macOS".into());
        #[cfg(unix)]
        {
            let child = command
                .spawn()
                .map_err(|error| format!("{}: {error}", launch.program.display()))?;
            let _ = fs::write(
                &pid_file,
                format!("{}\n{}\n", child.id(), launch.program.display()),
            );
            Ok(Self { child, pid_file })
        }
    }

    fn exited(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    fn stop(mut self, grace: Duration) {
        #[cfg(unix)]
        unsafe {
            kill(-(self.child.id() as i32), SIGTERM);
        }
        let until = Instant::now() + grace;
        while Instant::now() < until {
            if self.exited().is_some() {
                let _ = fs::remove_file(&self.pid_file);
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        #[cfg(unix)]
        unsafe {
            kill(-(self.child.id() as i32), SIGKILL);
        }
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.pid_file);
    }
}

/// Stops a server group left by a plugin host that was killed: the saved
/// PID, and only when that process still runs the server's program.
fn stop_stale(pid_file: &Path, program: &Path) {
    let Ok(text) = fs::read_to_string(pid_file) else {
        return;
    };
    let _ = fs::remove_file(pid_file);
    let Some(pid) = text
        .lines()
        .next()
        .and_then(|line| line.trim().parse::<i32>().ok())
    else {
        return;
    };
    let running = Command::new("ps")
        .args(["-o", "command=", "-p", &pid.to_string()])
        .stdin(Stdio::null())
        .output()
        .map(|output| {
            String::from_utf8_lossy(&output.stdout).contains(&program.display().to_string())
        })
        .unwrap_or(false);
    #[cfg(unix)]
    if running && pid > 1 {
        unsafe {
            kill(-pid, SIGKILL);
        }
    }
}

/// What the manager keeps for one deployment.
enum Install {
    Running(JoinHandle<Result<PathBuf, String>>),
    Failed(Instant),
}

/// How long a failed runtime download waits before the next attempt.
const INSTALL_RETRY: Duration = Duration::from_secs(300);

struct Server {
    request: ServeRequest,
    group: Option<Group>,
    port: u16,
    health_path: String,
    /// Until when the load may take; `None` once ready.
    deadline: Option<Instant>,
    restarts: u32,
    /// When a server that died on its own starts again.
    restart_at: Option<Instant>,
}

struct Manager {
    /// The download of each pinned runtime: running, or failed at that time
    /// (tried again after `INSTALL_RETRY`).
    installs: BTreeMap<crate::runtime::Flavor, Install>,
    base: PathBuf,
    run: PathBuf,
    shared: Arc<Mutex<Snapshot>>,
    orders: Receiver<Order>,
    servers: BTreeMap<String, Server>,
}

impl Manager {
    fn update(&self, change: impl FnOnce(&mut Snapshot)) {
        change(&mut self.shared.lock().unwrap_or_else(PoisonError::into_inner));
    }

    fn set_phase(&self, deploy_id: &str, phase: Phase, detail: Option<String>, port: Option<u16>) {
        self.update(|snapshot| {
            if let Some(deployment) = snapshot.deployments.get_mut(deploy_id) {
                if deployment.phase != phase {
                    deployment.since = Instant::now();
                }
                deployment.phase = phase;
                deployment.detail = detail;
                deployment.port = port;
            }
        });
    }

    fn append_log(&self, line: &str) {
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.run.join("engine.log"))
        {
            let _ = writeln!(file, "[pom-plugin-{}] {line}", crate::PLUGIN_CODE);
        }
    }

    fn find_runtime(&mut self, flavor: crate::runtime::Flavor) -> Option<PathBuf> {
        let hip = flavor == crate::runtime::Flavor::Hip;
        let runtime = launch::find_runtime(&self.base, hip)
            .or_else(|| crate::runtime::installed(&self.base, flavor));
        if runtime.is_none() {
            self.install_runtime(flavor);
        }
        let version = runtime.as_deref().and_then(launch::runtime_version);
        self.update(|snapshot| {
            snapshot.runtime = runtime.clone();
            snapshot.runtime_version = version;
        });
        runtime
    }

    /// Starts the download of the pinned runtime on a thread of its own, or
    /// collects the one that finished.
    fn install_runtime(&mut self, flavor: crate::runtime::Flavor) {
        if !crate::runtime::has_release(flavor) {
            return;
        }
        match self.installs.remove(&flavor) {
            Some(Install::Running(handle)) if !handle.is_finished() => {
                self.installs.insert(flavor, Install::Running(handle));
            }
            Some(Install::Running(handle)) => {
                let result = handle
                    .join()
                    .unwrap_or_else(|_| Err("the download stopped".into()));
                match result {
                    Ok(dir) => {
                        self.append_log(&format!("runtime installed in {}", dir.display()));
                        self.update(|snapshot| snapshot.installing = None);
                    }
                    Err(error) => {
                        self.append_log(&format!("runtime download failed: {error}"));
                        self.update(|snapshot| {
                            snapshot.installing = Some(format!("runtime download failed: {error}"))
                        });
                        self.installs
                            .insert(flavor, Install::Failed(Instant::now()));
                    }
                }
            }
            Some(Install::Failed(at)) if at.elapsed() < INSTALL_RETRY => {
                self.installs.insert(flavor, Install::Failed(at));
            }
            _ => {
                self.append_log("downloading the Whisper runtime");
                self.update(|snapshot| {
                    snapshot.installing = Some("downloading the runtime".into())
                });
                let (base, shared) = (self.base.clone(), Arc::clone(&self.shared));
                let handle = thread::Builder::new()
                    .name(format!("pom-plugin-{}-install", crate::PLUGIN_CODE))
                    .spawn(move || {
                        crate::runtime::install(&base, flavor, &|read, total| {
                            let percent = (read * 100).checked_div(total).unwrap_or(0);
                            shared
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .installing = Some(format!("downloading the runtime {percent}%"));
                        })
                    });
                if let Ok(handle) = handle {
                    self.installs.insert(flavor, Install::Running(handle));
                }
            }
        }
    }

    fn persist(&self) {
        let requests: Vec<&ServeRequest> = self
            .servers
            .values()
            .map(|server| &server.request)
            .collect();
        write_served(&self.base, &requests);
    }

    fn run(mut self) {
        self.find_runtime(crate::runtime::Flavor::for_this_machine());
        loop {
            match self.orders.recv_timeout(POLL) {
                Ok(Order::Serve(request)) => self.serve(*request),
                Ok(Order::Release(deploy_id)) => self.release(&deploy_id),
                Ok(Order::Stop) | Err(RecvTimeoutError::Disconnected) => {
                    // Stopping the plugin keeps `served.json`: serve again on start.
                    let ids: Vec<String> = self.servers.keys().cloned().collect();
                    for deploy_id in ids {
                        self.stop_server(&deploy_id);
                    }
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
            // Collects a finished download even with nothing served.
            let pending: Vec<_> = self.installs.keys().copied().collect();
            for flavor in pending {
                self.find_runtime(flavor);
            }
            self.poll();
        }
    }

    fn stop_server(&mut self, deploy_id: &str) -> Option<Server> {
        let mut server = self.servers.remove(deploy_id)?;
        if let Some(group) = server.group.take() {
            self.append_log(&format!("{deploy_id}: stopping"));
            group.stop(STOP_GRACE);
        }
        Some(server)
    }

    fn release(&mut self, deploy_id: &str) {
        self.stop_server(deploy_id);
        self.update(|snapshot| {
            snapshot.deployments.remove(deploy_id);
        });
        self.persist();
        self.append_log(&format!("{deploy_id}: released"));
    }

    fn serve(&mut self, request: ServeRequest) {
        let deploy_id = request.deploy_id.clone();
        // Serving the same deployment again restarts it with the new request.
        self.stop_server(&deploy_id);
        self.update(|snapshot| {
            snapshot.deployments.insert(
                deploy_id.clone(),
                Deployment {
                    request: request.clone(),
                    phase: Phase::Loading,
                    detail: Some(format!("loading {}", request.name)),
                    port: None,
                    since: Instant::now(),
                },
            );
        });
        self.servers.insert(
            deploy_id.clone(),
            Server {
                request,
                group: None,
                port: 0,
                health_path: String::new(),
                deadline: None,
                restarts: 0,
                restart_at: None,
            },
        );
        self.persist();
        self.launch(&deploy_id);
    }

    fn fail(&mut self, deploy_id: &str, error: String) {
        self.append_log(&format!("{deploy_id}: {error}"));
        if let Some(server) = self.servers.get_mut(deploy_id) {
            if let Some(group) = server.group.take() {
                group.stop(STOP_GRACE);
            }
            server.deadline = None;
        }
        self.set_phase(deploy_id, Phase::Error, Some(error), None);
    }

    fn launch(&mut self, deploy_id: &str) {
        let Some(request) = self.servers.get(deploy_id).map(|s| s.request.clone()) else {
            return;
        };
        // An AMD card needs the HIP runtime: the CUDA one would load on the
        // default NVIDIA card instead (and run out of its memory).
        let hip = launch::wants_hip(&request);
        let flavor = crate::runtime::Flavor::for_deployment(hip);
        let Some(runtime) = self.find_runtime(flavor) else {
            if matches!(self.installs.get(&flavor), Some(Install::Running(_))) {
                // The deployment starts once the download is done.
                if let Some(server) = self.servers.get_mut(deploy_id) {
                    server.restart_at = Some(Instant::now() + Duration::from_secs(5));
                }
                return self.set_phase(
                    deploy_id,
                    Phase::Loading,
                    Some("waiting for the Whisper runtime download".into()),
                    None,
                );
            }
            return self.fail(
                deploy_id,
                if hip {
                    format!(
                        "this {} build has no runtime for AMD cards: build it (scripts/build-runtime.sh --hip) or set {}; or deploy on another card or the CPU",
                        crate::PLUGIN_CODE,
                        launch::RUNTIME_HIP_ENV
                    )
                } else {
                    format!(
                        "no {} runtime: build it (scripts/build-runtime.sh) or set {}",
                        crate::PLUGIN_CODE,
                        launch::RUNTIME_ENV
                    )
                },
            );
        };
        if let Err(error) = request.check() {
            return self.fail(deploy_id, error);
        }
        let port = match http::free_port() {
            Ok(port) => port,
            Err(error) => return self.fail(deploy_id, error),
        };
        let launch = launch::command(&runtime, &request, port);
        self.append_log(&format!(
            "{deploy_id}: loading {} on port {port}",
            request.model_path.display()
        ));
        self.set_phase(
            deploy_id,
            Phase::Loading,
            Some(format!("loading {}", request.name)),
            None,
        );
        match Group::spawn(&launch, &self.run, deploy_id) {
            Ok(group) => {
                if let Some(server) = self.servers.get_mut(deploy_id) {
                    server.group = Some(group);
                    server.port = port;
                    server.health_path = launch.health_path;
                    server.deadline =
                        Some(Instant::now() + Duration::from_secs(launch::LOAD_TIMEOUT_SECS));
                    server.restart_at = None;
                }
            }
            Err(error) => self.fail(deploy_id, error),
        }
    }

    fn poll(&mut self) {
        let ids: Vec<String> = self.servers.keys().cloned().collect();
        for deploy_id in ids {
            self.poll_one(&deploy_id);
        }
    }

    fn poll_one(&mut self, deploy_id: &str) {
        let Some(server) = self.servers.get_mut(deploy_id) else {
            return;
        };
        if server.restart_at.is_some_and(|at| Instant::now() >= at) {
            return self.launch(deploy_id);
        }
        let Some(group) = server.group.as_mut() else {
            return;
        };
        if let Some(status) = group.exited() {
            server.group = None;
            let _ = fs::remove_file(self.run.join(format!("{deploy_id}.pid")));
            if server.restarts < RESTART_BUDGET {
                server.restarts += 1;
                server.restart_at = Some(Instant::now() + RESTART_DELAY);
                let attempt = server.restarts;
                self.append_log(&format!(
                    "{deploy_id}: the server stopped ({status}); restart {attempt} of {RESTART_BUDGET}"
                ));
                return self.set_phase(
                    deploy_id,
                    Phase::Loading,
                    Some(format!("the server stopped ({status}); restarting")),
                    None,
                );
            }
            return self.fail(deploy_id, format!("the server stopped ({status})"));
        }
        let Some(deadline) = server.deadline else {
            return;
        };
        let (port, path) = (server.port, server.health_path.clone());
        let healthy = http::request("GET", port, &path, &[], None, Duration::from_secs(1))
            .is_ok_and(|response| response.status == 200);
        if healthy {
            server.deadline = None;
            self.append_log(&format!("{deploy_id}: ready"));
            self.set_phase(deploy_id, Phase::Ready, None, Some(port));
        } else if Instant::now() > deadline {
            self.fail(
                deploy_id,
                "the server did not finish loading in time".into(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pom-whisper-{name}-{}-{}",
            std::process::id(),
            http::random_hex(4)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_serve_request_is_read_with_safe_defaults() {
        let request = ServeRequest::from_json(
            &json!({"deploy_id": "a1", "model_path": crate::test_abs("/m/ggml-base.bin"),
                "settings": {"threads": 2, "evil": "--rm"}}),
        )
        .unwrap();
        assert_eq!(request.name, "a1");
        assert!(request.gpus.is_empty());
        assert_eq!(request.settings.len(), 1);
        assert!(ServeRequest::from_json(&json!({"deploy_id": "a"}))
            .unwrap_err()
            .contains("model_path"));
        assert!(
            ServeRequest::from_json(&json!({"deploy_id": "a", "model_path": "m.bin"})).is_err()
        );
        for bad in ["", "../x", ".hidden", "a/b", "a b"] {
            assert!(
                ServeRequest::from_json(
                    &json!({"deploy_id": bad, "model_path": crate::test_abs("/m")})
                )
                .is_err(),
                "{bad}"
            );
        }
        let again = ServeRequest::from_json(&request.to_json()).unwrap();
        assert_eq!(again, request);
    }

    #[test]
    fn a_model_that_is_not_here_is_refused_before_it_starts() {
        let request = ServeRequest::from_json(
            &json!({"deploy_id": "a", "model_path": crate::test_abs("/nowhere/m.bin")}),
        )
        .unwrap();
        assert!(request.check().unwrap_err().contains("not on this machine"));
    }

    #[test]
    fn the_service_is_of_kind_audio_and_says_what_is_served() {
        let counts = Counts::default();
        let mut snapshot = Snapshot::default();
        let service = snapshot.service(&counts);
        assert_eq!(service["kind"], "audio");
        assert_eq!(service["status"], "waiting");
        assert_eq!(service["logs"], true);
        snapshot.runtime = Some(PathBuf::from("/rt"));
        assert_eq!(snapshot.service(&counts)["status"], "ready");
        let request = ServeRequest::from_json(
            &json!({"deploy_id": "d", "name": "whisper-turbo", "model_path": crate::test_abs("/m/ggml-turbo.bin")}),
        )
        .unwrap();
        snapshot.deployments.insert(
            "d".into(),
            Deployment {
                request,
                phase: Phase::Ready,
                detail: None,
                port: Some(1),
                since: Instant::now(),
            },
        );
        let service = snapshot.service(&counts);
        assert_eq!(service["models"][0]["file"], "ggml-turbo.bin");
        assert_eq!(service["detail"], "whisper-turbo");
        let status = snapshot.status_json(&counts);
        assert_eq!(status["deployments"][0]["state"], "ready");
        assert!(!status.to_string().contains("token"));
    }

    #[test]
    fn served_deployments_are_kept_across_restarts() {
        let base = temp_dir("served");
        let request = ServeRequest::from_json(
            &json!({"deploy_id": "d", "model_path": crate::test_abs("/m.bin")}),
        )
        .unwrap();
        write_served(&base, &[&request]);
        assert_eq!(read_served(&base), vec![request]);
        write_served(&base, &[]);
        assert!(read_served(&base).is_empty());
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn the_log_tail_returns_the_last_lines() {
        let base = temp_dir("log");
        let log = base.join("engine.log");
        fs::write(&log, "a\nb\nc\n").unwrap();
        assert_eq!(log_tail(&log, 2), vec!["b", "c"]);
        assert!(log_tail(&base.join("none"), 5).is_empty());
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn a_server_that_cannot_start_is_an_error_and_release_forgets_it() {
        let base = temp_dir("start");
        let audio = Audio::start(base.clone()).unwrap();
        let model = std::env::current_exe().unwrap();
        audio
            .serve(
                ServeRequest::from_json(&json!({"deploy_id": "d", "model_path": model})).unwrap(),
            )
            .unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        let failed = || {
            audio
                .snapshot()
                .deployments
                .get("d")
                .is_some_and(|d| d.phase == Phase::Error)
        };
        while !failed() && Instant::now() < until {
            thread::sleep(Duration::from_millis(50));
        }
        // No runtime in a test environment, or a runtime given a model that
        // is not one: either way an error with its reason, never `ready`.
        let snapshot = audio.snapshot();
        if snapshot.runtime.is_none() {
            assert!(failed());
            assert_eq!(audio.upstream_json(Some("d"))["status"], "error");
        }
        assert_eq!(audio.upstream_json(None)["status"], "ready");
        audio.release("d").unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        while audio.snapshot().deployments.contains_key("d") && Instant::now() < until {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(!audio.snapshot().deployments.contains_key("d"));
        assert!(!served_file(&base).exists());
        assert!(audio.release("../x").is_err());
        drop(audio);
        let _ = fs::remove_dir_all(base);
    }
}
