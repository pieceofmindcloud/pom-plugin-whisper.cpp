//! The pinned `whisper-server` runtime of a release build: downloaded once
//! into the plugin directory, verified against the size and SHA-256 the
//! release pinned at build time (`build.rs`, `WHISPER_RUNTIME_*`), and only
//! then unpacked. A development build pins nothing and reads a runtime built
//! by hand (`launch::find_runtime`).
//!
//! Up to three runtimes per platform: the GPU one (CUDA on Linux and Windows,
//! Metal on macOS), a CPU one (Linux and Windows) for a machine without an
//! NVIDIA driver, and the AMD one (HIP, Linux) for a deployment on an AMD
//! card. The archive holds one `runtime/` folder with the layout of
//! `scripts/build-runtime.sh` (`bin/server`, `lib/`, `RUNTIME.json`).

use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

include!(concat!(env!("OUT_DIR"), "/runtime_release.rs"));

/// Which pinned runtime a machine takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Flavor {
    /// CUDA on Linux and Windows, Metal on macOS.
    Gpu,
    /// No GPU driver (Linux and Windows).
    Cpu,
    /// An AMD card (HIP, Linux), with the ROCm libraries it needs.
    Hip,
}

impl Flavor {
    fn release(self) -> (&'static str, &'static str, u64) {
        match self {
            Flavor::Gpu => (RUNTIME_URL, RUNTIME_SHA256, RUNTIME_SIZE),
            Flavor::Cpu => (RUNTIME_CPU_URL, RUNTIME_CPU_SHA256, RUNTIME_CPU_SIZE),
            Flavor::Hip => (RUNTIME_HIP_URL, RUNTIME_HIP_SHA256, RUNTIME_HIP_SIZE),
        }
    }

    /// The flavor one deployment runs on: HIP on an AMD card, else this machine's.
    pub fn for_deployment(hip: bool) -> Self {
        if hip {
            Flavor::Hip
        } else {
            Flavor::for_this_machine()
        }
    }

    /// The flavor this machine runs: Metal on a Mac, CUDA where an NVIDIA
    /// driver is installed, else the CPU one (or the GPU one when this
    /// build pins no CPU runtime).
    pub fn for_this_machine() -> Self {
        let nvidia = if cfg!(target_os = "linux") {
            Path::new("/proc/driver/nvidia/version").exists()
                || Path::new("/dev/nvidiactl").exists()
        } else if cfg!(windows) {
            Path::new("C:\\Windows\\System32\\nvcuda.dll").exists()
        } else {
            true // macOS: Metal
        };
        if nvidia || RUNTIME_CPU_URL.is_empty() {
            Flavor::Gpu
        } else {
            Flavor::Cpu
        }
    }
}

pub fn has_release(flavor: Flavor) -> bool {
    !flavor.release().0.is_empty()
}

/// Where a pinned runtime is unpacked: one folder per archive digest, so a
/// new release never mixes with an old one.
pub fn installed_dir(base: &Path, flavor: Flavor) -> Option<PathBuf> {
    let (_, sha, _) = flavor.release();
    (!sha.is_empty()).then(|| base.join("runtime").join(&sha[..16]).join("runtime"))
}

/// The pinned runtime, when it is already unpacked here.
pub fn installed(base: &Path, flavor: Flavor) -> Option<PathBuf> {
    installed_dir(base, flavor).filter(|dir| crate::launch::is_runtime(dir))
}

/// Downloads, verifies and unpacks the pinned runtime; `progress` gets the
/// bytes read and the expected total.
pub fn install(
    base: &Path,
    flavor: Flavor,
    progress: &dyn Fn(u64, u64),
) -> Result<PathBuf, String> {
    let (url, sha, size) = flavor.release();
    let target = installed_dir(base, flavor).ok_or("this build pins no Whisper runtime")?;
    if crate::launch::is_runtime(&target) {
        return Ok(target);
    }
    let holder = target.parent().ok_or("bad runtime directory")?;
    std::fs::create_dir_all(holder).map_err(|error| error.to_string())?;
    let archive = holder.join("runtime.tar.gz.part");
    let response = ureq::get(url)
        .call()
        .map_err(|error| format!("download failed: {error}"))?;
    let mut reader = response.into_reader().take(size + 1);
    let mut file = std::fs::File::create(&archive).map_err(|error| error.to_string())?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        std::io::Write::write_all(&mut file, &buffer[..read]).map_err(|error| error.to_string())?;
        total += read as u64;
        progress(total, size);
    }
    drop(file);
    if total != size || format!("{:x}", hasher.finalize()) != sha {
        let _ = std::fs::remove_file(&archive);
        return Err("the downloaded runtime does not match the pinned size and SHA-256".into());
    }
    let unpacking = holder.join("unpacking");
    let _ = std::fs::remove_dir_all(&unpacking);
    std::fs::create_dir_all(&unpacking).map_err(|error| error.to_string())?;
    let file = std::fs::File::open(&archive).map_err(|error| error.to_string())?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    tar.set_preserve_permissions(true);
    for entry in tar.entries().map_err(|error| error.to_string())? {
        let mut entry = entry.map_err(|error| error.to_string())?;
        // `unpack_in` refuses a path that leaves the folder.
        if !entry
            .unpack_in(&unpacking)
            .map_err(|error| error.to_string())?
        {
            return Err("the runtime archive has an unsafe path".into());
        }
    }
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir_all(&target);
    std::fs::rename(unpacking.join("runtime"), &target).map_err(|error| error.to_string())?;
    let _ = std::fs::remove_dir_all(&unpacking);
    if crate::launch::is_runtime(&target) {
        Ok(target)
    } else {
        Err("the runtime archive is incomplete".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_development_build_pins_nothing_and_installs_nothing() {
        let dir = std::env::temp_dir().join("pom-whisper-runtime-test");
        if RUNTIME_URL.is_empty() {
            assert!(!has_release(Flavor::Gpu));
            assert!(installed_dir(&dir, Flavor::Gpu).is_none());
            assert!(install(&dir, Flavor::Gpu, &|_, _| {}).is_err());
        }
    }
}
