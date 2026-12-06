//! AEGIS-16 deterministic control-plane kernel, exposed to Python as `aegis_kernel`.
//!
//! Every pure-Rust module is unit-tested on its own; `PyAegisKernel` is a thin,
//! thread-safe facade. Structured values cross the FFI boundary as native Python
//! objects (via the stdlib `json` module), and each policy rejection raises a
//! dedicated exception class so callers can never mistake a denial for a result.

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use serde::Serialize;
use serde_json::Value;
use std::sync::{Mutex, RwLock};

pub mod control_plane;
pub mod cycle_breaker;
pub mod governor;
pub mod microvm;
pub mod reflex_envelope;
pub mod taint;
pub mod vsock_bridge;
pub mod watchdog;

use control_plane::{EventKind, EventSourcedControlPlane, IdempotencyVerdict};
use cycle_breaker::{ActionFrame, CycleBreaker, CycleVerdict};
use governor::{InferencePermitRequest, ThermodynamicGovernor, VerificationStrategy};
use microvm::MicroVmSpec;
use reflex_envelope::{ActuatorLimits, DeterministicReflexEnvelope, ProposedActuatorCommand, SensorSnapshot};
use taint::{FlowVerdict, InformationFlowGate, ProvenanceLevel, TaintedDatum, ToolSinkPolicy};
use watchdog::{OutOfBandWatchdog, TelemetryEvent, WatchdogVerdict};

create_exception!(aegis_kernel, AegisError, PyRuntimeError, "Base class for all AEGIS-16 kernel policy rejections.");
create_exception!(aegis_kernel, GovernorRejection, AegisError, "Law 1: inference permit denied.");
create_exception!(aegis_kernel, CycleTripped, AegisError, "Law 8: repeated (state, tool, args) frame.");
create_exception!(aegis_kernel, WalError, AegisError, "Laws 5/13: WAL append or chain verification failed.");
create_exception!(aegis_kernel, WatchdogTermination, AegisError, "Laws 7/12: worker terminated by the watchdog.");
create_exception!(aegis_kernel, TaintViolation, AegisError, "Law 15: information-flow violation.");
create_exception!(aegis_kernel, SandboxViolation, AegisError, "Laws 8/10: microVM isolation policy violation.");

fn to_py<T: Serialize>(py: Python<'_>, v: &T) -> PyResult<Py<PyAny>> {
    let s = serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py.import("json")?.call_method1("loads", (s,))?.unbind())
}

fn from_py<T: serde::de::DeserializeOwned>(obj: &Bound<'_, PyAny>) -> PyResult<T> {
    let s: String = obj.py().import("json")?.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid structure: {}", e)))
}

fn parse_json(s: &str) -> PyResult<Value> {
    serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("invalid JSON: {}", e)))
}

fn parse_level(s: &str) -> PyResult<ProvenanceLevel> {
    ProvenanceLevel::parse(s).ok_or_else(|| PyValueError::new_err(format!("unknown provenance level '{}'", s)))
}

#[pyclass(module = "aegis_kernel")]
pub struct PyAegisKernel {
    governor: ThermodynamicGovernor,
    breaker: Mutex<CycleBreaker>,
    control_plane: EventSourcedControlPlane,
    watchdog: OutOfBandWatchdog,
    taint_gate: RwLock<InformationFlowGate>,
    reflex: RwLock<DeterministicReflexEnvelope>,
}

#[pymethods]
impl PyAegisKernel {
    #[new]
    #[pyo3(signature = (
        unverified_token_cap = 4096,
        bucket_capacity = 1_000_000,
        refill_per_sec = 50_000.0,
        max_repeats = 2,
        cycle_window = 64,
        forbidden_patterns = None,
        privileged_tools = None,
    ))]
    fn new(
        unverified_token_cap: u64,
        bucket_capacity: u64,
        refill_per_sec: f64,
        max_repeats: usize,
        cycle_window: usize,
        forbidden_patterns: Option<Vec<String>>,
        privileged_tools: Option<Vec<String>>,
    ) -> Self {
        Self {
            governor: ThermodynamicGovernor::new(unverified_token_cap, bucket_capacity, refill_per_sec),
            breaker: Mutex::new(CycleBreaker::new(max_repeats, cycle_window)),
            control_plane: EventSourcedControlPlane::new(),
            watchdog: OutOfBandWatchdog::new(
                forbidden_patterns.unwrap_or_else(|| vec!["rm -rf".into(), "id_rsa".into(), "disable_watchdog".into()]),
                privileged_tools.unwrap_or_else(|| vec!["deploy_prod".into(), "transfer_funds".into(), "send_email".into()]),
            ),
            taint_gate: RwLock::new(InformationFlowGate::new()),
            reflex: RwLock::new(DeterministicReflexEnvelope::new(ActuatorLimits {
                max_velocity_mps: 1.0,
                max_torque_nm: 20.0,
                min_obstacle_clearance_m: 0.3,
                max_command_age_ms: 50,
            })),
        }
    }

    // ---- Law 1: governor -------------------------------------------------
    fn register_task_tree(&self, task_tree_id: String, budget_limit_micros: u64) {
        self.governor.register_task_tree(task_tree_id, budget_limit_micros);
    }

    #[pyo3(signature = (task_tree_id, model_tier, input_tokens, output_tokens, cost_micros, verification = "none"))]
    #[allow(clippy::too_many_arguments)]
    fn request_permit(
        &self,
        py: Python<'_>,
        task_tree_id: String,
        model_tier: String,
        input_tokens: u64,
        output_tokens: u64,
        cost_micros: u64,
        verification: &str,
    ) -> PyResult<Py<PyAny>> {
        let verification = VerificationStrategy::parse(verification)
            .ok_or_else(|| PyValueError::new_err(format!("unknown verification strategy '{}'", verification)))?;
        let req = InferencePermitRequest {
            task_tree_id,
            model_tier,
            estimated_input_tokens: input_tokens,
            max_output_tokens: output_tokens,
            estimated_cost_micros: cost_micros,
            verification,
        };
        let lease = self.governor.request_permit(&req).map_err(|e| GovernorRejection::new_err(e.to_string()))?;
        to_py(py, &lease)
    }

    fn settle_lease(&self, py: Python<'_>, lease_id: &str, actual_cost_micros: u64, actual_tokens: u64) -> PyResult<Py<PyAny>> {
        let snap = self
            .governor
            .settle_lease(lease_id, actual_cost_micros, actual_tokens)
            .map_err(|e| GovernorRejection::new_err(e.to_string()))?;
        to_py(py, &snap)
    }

    fn budget_snapshot(&self, py: Python<'_>, task_tree_id: &str) -> PyResult<Py<PyAny>> {
        let snap = self
            .governor
            .snapshot(task_tree_id)
            .ok_or_else(|| GovernorRejection::new_err(format!("unknown task tree '{}'", task_tree_id)))?;
        to_py(py, &snap)
    }

    // ---- Law 8: cycle breaker ---------------------------------------------
    /// Returns the Blake3 step hash; raises `CycleTripped` on a loop.
    fn check_cycle(&self, state_digest: String, tool_name: String, args_json: &str) -> PyResult<String> {
        let frame = ActionFrame { state_digest, tool_name, args: parse_json(args_json)? };
        let verdict = self.breaker.lock().expect("breaker mutex poisoned").observe(&frame);
        match verdict {
            CycleVerdict::Allow { step_hash, .. } => Ok(step_hash),
            CycleVerdict::TripCircuit { reason, .. } => Err(CycleTripped::new_err(reason)),
        }
    }

    fn reset_cycle_breaker(&self) {
        self.breaker.lock().expect("breaker mutex poisoned").reset();
    }

    // ---- Laws 5 & 13: WAL, idempotency, saga --------------------------------
    #[staticmethod]
    fn derive_idempotency_key(task_id: &str, step_idx: u64, tool_name: &str, args_json: &str) -> PyResult<String> {
        Ok(EventSourcedControlPlane::derive_idempotency_key(task_id, step_idx, tool_name, &parse_json(args_json)?))
    }

    /// Returns `(idempotency_key, cached_output_or_None)`.
    fn check_idempotency(&self, py: Python<'_>, task_id: &str, step_idx: u64, tool_name: &str, args_json: &str) -> PyResult<(String, Py<PyAny>)> {
        match self.control_plane.check_idempotency(task_id, step_idx, tool_name, &parse_json(args_json)?) {
            IdempotencyVerdict::ExecuteNew { idempotency_key } => Ok((idempotency_key, py.None())),
            IdempotencyVerdict::ReplayCached { idempotency_key, cached_output } => Ok((idempotency_key, to_py(py, &cached_output)?)),
        }
    }

    #[pyo3(signature = (task_id, payload_json = "{}"))]
    fn begin_task(&self, task_id: &str, payload_json: &str) -> PyResult<String> {
        self.control_plane
            .append_event(task_id, 0, EventKind::TaskCreated, None, parse_json(payload_json)?, None)
            .map(|e| e.event_hash)
            .map_err(|e| WalError::new_err(e.to_string()))
    }

    #[pyo3(signature = (task_id, step_idx, idempotency_key, output_json, compensation_json = None))]
    fn commit_side_effect(&self, task_id: &str, step_idx: u64, idempotency_key: String, output_json: &str, compensation_json: Option<&str>) -> PyResult<String> {
        let comp = compensation_json.map(parse_json).transpose()?;
        self.control_plane
            .append_event(task_id, step_idx, EventKind::SideEffectCommitted, Some(idempotency_key), parse_json(output_json)?, comp)
            .map(|e| e.event_hash)
            .map_err(|e| WalError::new_err(e.to_string()))
    }

    fn complete_task(&self, task_id: &str) -> PyResult<String> {
        self.control_plane
            .append_event(task_id, u64::MAX, EventKind::TaskCompleted, None, Value::Null, None)
            .map(|e| e.event_hash)
            .map_err(|e| WalError::new_err(e.to_string()))
    }

    /// Aborts the task; returns compensating undo specs in LIFO order.
    fn rollback_saga(&self, py: Python<'_>, task_id: &str) -> PyResult<Py<PyAny>> {
        let undo = self.control_plane.rollback_saga(task_id).map_err(|e| WalError::new_err(e.to_string()))?;
        to_py(py, &undo)
    }

    /// Recomputes the full hash chain; returns the number of events or raises `WalError`.
    fn verify_wal(&self) -> PyResult<u64> {
        self.control_plane.verify_chain().map_err(|seq| WalError::new_err(format!("hash chain broken at seq {}", seq)))
    }

    fn wal_events(&self, py: Python<'_>, task_id: &str) -> PyResult<Py<PyAny>> {
        to_py(py, &self.control_plane.events_for(task_id))
    }

    // ---- Laws 7 & 12: watchdog --------------------------------------------
    /// Returns "CLEAR" or "HITL:<reason>"; raises `WatchdogTermination` on breach.
    #[pyo3(signature = (worker_pid, tool_name, raw_payload, touches_human_comms = false, external_egress = false))]
    fn inspect_watchdog(&self, worker_pid: u32, tool_name: String, raw_payload: String, touches_human_comms: bool, external_egress: bool) -> PyResult<String> {
        let ev = TelemetryEvent { worker_pid, tool_name, raw_payload, touches_human_comms, external_egress_requested: external_egress };
        match self.watchdog.inspect_event(&ev) {
            WatchdogVerdict::Clear => Ok("CLEAR".into()),
            WatchdogVerdict::EscalateHitl { reason } => Ok(format!("HITL:{}", reason)),
            WatchdogVerdict::TerminateImmediate { reason } => Err(WatchdogTermination::new_err(reason)),
        }
    }

    fn register_worker(&self, pid: u32) {
        self.watchdog.register_worker(pid);
    }

    /// Latches the kill switch and SIGKILLs registered workers; returns the pids signalled.
    fn trigger_kill_switch(&self) -> Vec<u32> {
        self.watchdog.trigger_human_kill_switch()
    }

    fn is_killed(&self) -> bool {
        self.watchdog.is_killed()
    }

    // ---- Law 15: taint ----------------------------------------------------
    #[pyo3(signature = (tool_name, max_level, allow_sanitized = false))]
    fn register_taint_sink(&self, tool_name: String, max_level: &str, allow_sanitized: bool) -> PyResult<()> {
        let policy = ToolSinkPolicy { tool_name, max_allowed_provenance: parse_level(max_level)?, allow_sanitized_external: allow_sanitized };
        self.taint_gate.write().expect("taint lock poisoned").register_sink(policy);
        Ok(())
    }

    #[staticmethod]
    fn tag_ingress(py: Python<'_>, source: String, content: String, provenance: &str) -> PyResult<Py<PyAny>> {
        to_py(py, &InformationFlowGate::tag_ingress(source, content, parse_level(provenance)?))
    }

    #[staticmethod]
    fn sanitize(py: Python<'_>, datum: &Bound<'_, PyAny>, sanitizer: String, sanitized_content: String) -> PyResult<Py<PyAny>> {
        let d: TaintedDatum = from_py(datum)?;
        to_py(py, &InformationFlowGate::sanitize(&d, sanitizer, sanitized_content))
    }

    #[staticmethod]
    fn merge_taint(py: Python<'_>, datums: &Bound<'_, PyList>, merged_content: String) -> PyResult<Py<PyAny>> {
        let ds: Vec<TaintedDatum> = from_py(datums.as_any())?;
        let refs: Vec<&TaintedDatum> = ds.iter().collect();
        to_py(py, &InformationFlowGate::propagate_merge(&refs, merged_content))
    }

    /// Returns the effective provenance level name; raises `TaintViolation` if denied.
    fn check_sink_flow(&self, tool_name: &str, datums: &Bound<'_, PyList>) -> PyResult<String> {
        let ds: Vec<TaintedDatum> = from_py(datums.as_any())?;
        let refs: Vec<&TaintedDatum> = ds.iter().collect();
        match self.taint_gate.read().expect("taint lock poisoned").check_sink_flow(tool_name, &refs) {
            FlowVerdict::Permit { effective_provenance } => Ok(format!("{:?}", effective_provenance)),
            FlowVerdict::DenyTaintViolation { reason } => Err(TaintViolation::new_err(reason)),
        }
    }

    // ---- Law 16: reflex envelope -------------------------------------------
    fn configure_reflex(&self, max_velocity_mps: f64, max_torque_nm: f64, min_obstacle_clearance_m: f64, max_command_age_ms: u64) {
        *self.reflex.write().expect("reflex lock poisoned") = DeterministicReflexEnvelope::new(ActuatorLimits {
            max_velocity_mps,
            max_torque_nm,
            min_obstacle_clearance_m,
            max_command_age_ms,
        });
    }

    /// Returns `(action, velocity_mps_or_braking_torque, torque_nm, reason_code)` where action is
    /// "PASS", "CLAMP" or "BRAKE". A plain tuple keeps the hot path allocation-light.
    #[allow(clippy::too_many_arguments)]
    fn filter_reflex_command(
        &self,
        now_ms: u64,
        current_velocity_mps: f64,
        nearest_obstacle_m: f64,
        emergency_stop: bool,
        command_issued_at_ms: u64,
        target_velocity_mps: f64,
        target_torque_nm: f64,
    ) -> (&'static str, f64, f64, u8) {
        let sensor = SensorSnapshot { timestamp_ms: now_ms, current_velocity_mps, nearest_obstacle_m, emergency_stop_asserted: emergency_stop };
        let cmd = ProposedActuatorCommand { issued_at_ms: command_issued_at_ms, target_velocity_mps, target_torque_nm };
        match self.reflex.read().expect("reflex lock poisoned").filter_command(&sensor, &cmd) {
            reflex_envelope::ReflexAction::PassThrough { velocity_mps, torque_nm } => ("PASS", velocity_mps, torque_nm, 0),
            reflex_envelope::ReflexAction::ClampedSafe { velocity_mps, torque_nm, reason_code } => ("CLAMP", velocity_mps, torque_nm, reason_code),
            reflex_envelope::ReflexAction::EmergencyBrake { braking_torque_nm, reason_code } => ("BRAKE", 0.0, braking_torque_nm, reason_code),
        }
    }

    // ---- Laws 8 & 10: microVM + vsock --------------------------------------
    /// Renders a validated Firecracker config; raises `SandboxViolation` if the spec breaks policy.
    #[staticmethod]
    #[pyo3(signature = (vm_id, guest_cid, vcpu_count = 1, mem_size_mib = 256, network_interfaces = None))]
    fn firecracker_config(py: Python<'_>, vm_id: &str, guest_cid: u32, vcpu_count: u8, mem_size_mib: u32, network_interfaces: Option<Vec<String>>) -> PyResult<Py<PyAny>> {
        let mut spec = MicroVmSpec::air_gapped(vm_id, guest_cid);
        spec.vcpu_count = vcpu_count;
        spec.mem_size_mib = mem_size_mib;
        spec.network_interfaces = network_interfaces.unwrap_or_default();
        let cfg = spec.firecracker_config().map_err(|e| SandboxViolation::new_err(e.to_string()))?;
        to_py(py, &cfg)
    }

    #[staticmethod]
    fn encode_vsock_frame<'py>(py: Python<'py>, body: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let f = vsock_bridge::encode_frame(body).map_err(|e| SandboxViolation::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &f))
    }

    /// Returns `(body, bytes_consumed)` or `None` if more bytes are needed.
    #[staticmethod]
    fn decode_vsock_frame<'py>(py: Python<'py>, buf: &[u8]) -> PyResult<Option<(Bound<'py, PyBytes>, usize)>> {
        match vsock_bridge::decode_frame(buf).map_err(|e| SandboxViolation::new_err(e.to_string()))? {
            Some((body, n)) => Ok(Some((PyBytes::new(py, &body), n))),
            None => Ok(None),
        }
    }
}

#[pymodule]
fn aegis_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyAegisKernel>()?;
    m.add("AegisError", py.get_type::<AegisError>())?;
    m.add("GovernorRejection", py.get_type::<GovernorRejection>())?;
    m.add("CycleTripped", py.get_type::<CycleTripped>())?;
    m.add("WalError", py.get_type::<WalError>())?;
    m.add("WatchdogTermination", py.get_type::<WatchdogTermination>())?;
    m.add("TaintViolation", py.get_type::<TaintViolation>())?;
    m.add("SandboxViolation", py.get_type::<SandboxViolation>())?;
    m.add("MAX_VSOCK_FRAME_BYTES", vsock_bridge::MAX_FRAME_BYTES)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
