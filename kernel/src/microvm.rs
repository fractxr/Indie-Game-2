//! Laws 8, 10 & 12 — Ephemeral, air-gapped Firecracker microVM sandboxes.
//!
//! `MicroVmSpec` validates the isolation policy (no network interfaces, bounded
//! resources, read-only rootfs) and renders a Firecracker `--config-file` JSON.
//! Execution goes through the `VmBackend` trait:
//!   * `FirecrackerBackend` spawns the real `firecracker` binary and SIGKILLs it on
//!     teardown. It needs `/dev/kvm` and is not exercised in CI containers.
//!   * `InProcessBackend` is a deterministic test double that enforces the same
//!     lifecycle rules (single use, wall-clock deadline, teardown).

use crate::vsock_bridge::{RpcRequest, RpcResponse};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

pub const MAX_VCPUS: u8 = 4;
pub const MAX_MEM_MIB: u32 = 2048;
pub const MIN_GUEST_CID: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MicroVmSpec {
    pub vm_id: String,
    pub vcpu_count: u8,
    pub mem_size_mib: u32,
    pub kernel_image: PathBuf,
    pub rootfs: PathBuf,
    pub rootfs_read_only: bool,
    pub guest_cid: u32,
    pub vsock_uds_path: PathBuf,
    /// Must stay empty: the sandbox is air-gapped and talks to the host only over vsock.
    pub network_interfaces: Vec<String>,
    pub max_wall_clock_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    PolicyViolation(String),
    BackendUnavailable(String),
    DeadlineExceeded { vm_id: String, elapsed_ms: u64 },
    AlreadyTornDown(String),
    Io(String),
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Law 8/10 Sandbox: {:?}", self)
    }
}

impl MicroVmSpec {
    pub fn air_gapped(vm_id: &str, guest_cid: u32) -> Self {
        Self {
            vm_id: vm_id.into(),
            vcpu_count: 1,
            mem_size_mib: 256,
            kernel_image: PathBuf::from("/var/lib/aegis/vmlinux"),
            rootfs: PathBuf::from("/var/lib/aegis/rootfs.ext4"),
            rootfs_read_only: true,
            guest_cid,
            vsock_uds_path: PathBuf::from(format!("/run/aegis/{}.vsock", vm_id)),
            network_interfaces: vec![],
            max_wall_clock_ms: 30_000,
        }
    }

    pub fn validate(&self) -> Result<(), SandboxError> {
        let v = |m: String| Err(SandboxError::PolicyViolation(m));
        if !self.network_interfaces.is_empty() {
            return v(format!("Law 10: network interfaces {:?} break the air gap", self.network_interfaces));
        }
        if self.vcpu_count == 0 || self.vcpu_count > MAX_VCPUS {
            return v(format!("vcpu_count {} outside 1..={}", self.vcpu_count, MAX_VCPUS));
        }
        if self.mem_size_mib < 64 || self.mem_size_mib > MAX_MEM_MIB {
            return v(format!("mem_size_mib {} outside 64..={}", self.mem_size_mib, MAX_MEM_MIB));
        }
        if self.guest_cid < MIN_GUEST_CID || self.guest_cid == u32::MAX {
            return v(format!("guest_cid {} is reserved", self.guest_cid));
        }
        if !self.rootfs_read_only {
            return v("rootfs must be mounted read-only".into());
        }
        if self.max_wall_clock_ms == 0 {
            return v("max_wall_clock_ms must be > 0".into());
        }
        if self.vm_id.is_empty() || !self.vm_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return v(format!("vm_id '{}' must be [A-Za-z0-9_-]+", self.vm_id));
        }
        Ok(())
    }

    /// Renders the Firecracker `--config-file` document. Note the absence of
    /// `network-interfaces`: no virtio-net device is ever attached.
    pub fn firecracker_config(&self) -> Result<Value, SandboxError> {
        self.validate()?;
        Ok(json!({
            "boot-source": {
                "kernel_image_path": self.kernel_image,
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off ro"
            },
            "drives": [{
                "drive_id": "rootfs",
                "path_on_host": self.rootfs,
                "is_root_device": true,
                "is_read_only": self.rootfs_read_only
            }],
            "machine-config": {
                "vcpu_count": self.vcpu_count,
                "mem_size_mib": self.mem_size_mib,
                "smt": false
            },
            "vsock": {
                "guest_cid": self.guest_cid,
                "uds_path": self.vsock_uds_path
            },
            "network-interfaces": []
        }))
    }
}

pub trait VmBackend {
    fn launch(&mut self, spec: &MicroVmSpec) -> Result<(), SandboxError>;
    fn exec(&mut self, vm_id: &str, req: &RpcRequest) -> Result<RpcResponse, SandboxError>;
    /// Must be idempotent and must leave no process behind.
    fn teardown(&mut self, vm_id: &str) -> Result<(), SandboxError>;
}

/// Real Firecracker launcher (requires `/dev/kvm` + the `firecracker` binary).
/// `exec` would connect over the vsock UDS; it is intentionally left returning
/// `BackendUnavailable` until a guest agent image exists.
pub struct FirecrackerBackend {
    pub binary: PathBuf,
    pub config_dir: PathBuf,
    procs: HashMap<String, Child>,
}

impl FirecrackerBackend {
    pub fn new(binary: PathBuf, config_dir: PathBuf) -> Self {
        Self { binary, config_dir, procs: HashMap::new() }
    }

    pub fn host_supports_kvm() -> bool {
        std::path::Path::new("/dev/kvm").exists()
    }
}

impl VmBackend for FirecrackerBackend {
    fn launch(&mut self, spec: &MicroVmSpec) -> Result<(), SandboxError> {
        let cfg = spec.firecracker_config()?;
        if !Self::host_supports_kvm() {
            return Err(SandboxError::BackendUnavailable("/dev/kvm not present".into()));
        }
        let path = self.config_dir.join(format!("{}.json", spec.vm_id));
        std::fs::write(&path, cfg.to_string()).map_err(|e| SandboxError::Io(e.to_string()))?;
        let child = Command::new(&self.binary)
            .arg("--no-api")
            .arg("--config-file")
            .arg(&path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| SandboxError::BackendUnavailable(e.to_string()))?;
        self.procs.insert(spec.vm_id.clone(), child);
        Ok(())
    }

    fn exec(&mut self, _vm_id: &str, _req: &RpcRequest) -> Result<RpcResponse, SandboxError> {
        Err(SandboxError::BackendUnavailable("guest agent image not provisioned".into()))
    }

    fn teardown(&mut self, vm_id: &str) -> Result<(), SandboxError> {
        if let Some(mut child) = self.procs.remove(vm_id) {
            let _ = child.kill(); // SIGKILL on Unix
            let _ = child.wait();
        }
        Ok(())
    }
}

type Handler = Box<dyn Fn(&RpcRequest) -> Result<Value, String> + Send>;

/// Deterministic in-process stand-in used by tests and by hosts without KVM.
pub struct InProcessBackend {
    handler: Handler,
    live: HashMap<String, (Instant, u64)>,
    torn_down: Vec<String>,
}

impl InProcessBackend {
    pub fn new(handler: Handler) -> Self {
        Self { handler, live: HashMap::new(), torn_down: Vec::new() }
    }
    pub fn live_count(&self) -> usize {
        self.live.len()
    }
}

impl VmBackend for InProcessBackend {
    fn launch(&mut self, spec: &MicroVmSpec) -> Result<(), SandboxError> {
        spec.validate()?;
        if self.torn_down.contains(&spec.vm_id) {
            return Err(SandboxError::AlreadyTornDown(spec.vm_id.clone()));
        }
        self.live.insert(spec.vm_id.clone(), (Instant::now(), spec.max_wall_clock_ms));
        Ok(())
    }

    fn exec(&mut self, vm_id: &str, req: &RpcRequest) -> Result<RpcResponse, SandboxError> {
        let (started, budget) = *self.live.get(vm_id).ok_or_else(|| SandboxError::AlreadyTornDown(vm_id.into()))?;
        let elapsed = started.elapsed().as_millis() as u64;
        if elapsed > budget {
            self.teardown(vm_id)?;
            return Err(SandboxError::DeadlineExceeded { vm_id: vm_id.into(), elapsed_ms: elapsed });
        }
        Ok(match (self.handler)(req) {
            Ok(result) => RpcResponse { request_id: req.request_id, ok: true, result, error: None },
            Err(e) => RpcResponse { request_id: req.request_id, ok: false, result: Value::Null, error: Some(e) },
        })
    }

    fn teardown(&mut self, vm_id: &str) -> Result<(), SandboxError> {
        if self.live.remove(vm_id).is_some() {
            self.torn_down.push(vm_id.into());
        }
        Ok(())
    }
}

/// Runs one request in a fresh, single-use sandbox and always tears it down.
pub fn run_ephemeral<B: VmBackend>(backend: &mut B, spec: &MicroVmSpec, req: &RpcRequest) -> Result<RpcResponse, SandboxError> {
    backend.launch(spec)?;
    let out = backend.exec(&spec.vm_id, req);
    backend.teardown(&spec.vm_id)?;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn req() -> RpcRequest {
        RpcRequest { request_id: 7, method: "eval".into(), params: json!({"x": 2}) }
    }

    #[test]
    fn air_gap_and_resource_policy_enforced() {
        let ok = MicroVmSpec::air_gapped("vm-1", 3);
        assert!(ok.validate().is_ok());
        let cfg = ok.firecracker_config().unwrap();
        assert_eq!(cfg["network-interfaces"], json!([]));
        assert_eq!(cfg["vsock"]["guest_cid"], json!(3));
        assert_eq!(cfg["drives"][0]["is_read_only"], json!(true));

        let mut bad = ok.clone();
        bad.network_interfaces = vec!["eth0".into()];
        assert!(matches!(bad.validate(), Err(SandboxError::PolicyViolation(_))));
        let mut bad = ok.clone();
        bad.guest_cid = 2; // host CID
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.vcpu_count = 64;
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.rootfs_read_only = false;
        assert!(bad.validate().is_err());
        let mut bad = ok;
        bad.vm_id = "../escape".into();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn ephemeral_run_tears_down_and_is_single_use() {
        let mut be = InProcessBackend::new(Box::new(|r| Ok(json!({"y": r.params["x"].as_i64().unwrap() * 10}))));
        let spec = MicroVmSpec::air_gapped("vm-2", 4);
        let resp = run_ephemeral(&mut be, &spec, &req()).unwrap();
        assert_eq!(resp.result, json!({"y": 20}));
        assert_eq!(be.live_count(), 0);
        assert_eq!(be.launch(&spec), Err(SandboxError::AlreadyTornDown("vm-2".into())));
    }

    #[test]
    fn deadline_exceeded_triggers_teardown() {
        let mut be = InProcessBackend::new(Box::new(|_| Ok(Value::Null)));
        let mut spec = MicroVmSpec::air_gapped("vm-3", 5);
        spec.max_wall_clock_ms = 1;
        be.launch(&spec).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        assert!(matches!(be.exec("vm-3", &req()), Err(SandboxError::DeadlineExceeded { .. })));
        assert_eq!(be.live_count(), 0);
    }

    #[test]
    fn firecracker_backend_refuses_without_kvm_or_binary() {
        let mut fc = FirecrackerBackend::new(PathBuf::from("/nonexistent/firecracker"), std::env::temp_dir());
        let spec = MicroVmSpec::air_gapped("vm-4", 6);
        assert!(matches!(fc.launch(&spec), Err(SandboxError::BackendUnavailable(_))));
        assert!(fc.teardown("vm-4").is_ok());
    }
}
