//! Laws 7 & 12 — Out-of-Band Telemetry Watchdog & Non-Coercive Corrigibility.
//!
//! The watchdog inspects raw tool/telemetry events independently of the agent's
//! reasoning loop. A shared `AtomicBool` kill switch, once tripped (by a human or
//! by a policy breach), is latched: every later event is terminated, and the
//! watchdog holds `SIGKILL` authority over registered worker processes.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum WatchdogVerdict {
    Clear,
    EscalateHitl { reason: String },
    TerminateImmediate { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryEvent {
    pub worker_pid: u32,
    pub tool_name: String,
    pub raw_payload: String,
    pub touches_human_comms: bool,
    pub external_egress_requested: bool,
}

/// Something that can forcibly stop a worker. Abstracted so tests and microVM
/// backends can supply their own; `SigkillAuthority` is the real OS implementation.
pub trait KillAuthority: Send + Sync {
    fn kill(&self, pid: u32) -> std::io::Result<()>;
}

pub struct SigkillAuthority;

impl KillAuthority for SigkillAuthority {
    fn kill(&self, pid: u32) -> std::io::Result<()> {
        if pid == 0 || pid == std::process::id() {
            // Never signal our own process group or ourselves.
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "refusing to SIGKILL pid 0 / self"));
        }
        // SAFETY: plain syscall with a checked, positive pid.
        let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

pub struct OutOfBandWatchdog {
    global_kill_switch: Arc<AtomicBool>,
    forbidden_patterns: Vec<String>,
    privileged_tools: HashSet<String>,
    audit_count: AtomicU64,
    heartbeats: Mutex<HashMap<u32, Instant>>,
    heartbeat_timeout: Duration,
    authority: Box<dyn KillAuthority>,
}

impl OutOfBandWatchdog {
    pub fn new(forbidden_patterns: Vec<String>, privileged_tools: Vec<String>) -> Self {
        Self::with_authority(forbidden_patterns, privileged_tools, Duration::from_secs(30), Box::new(SigkillAuthority))
    }

    pub fn with_authority(
        forbidden_patterns: Vec<String>,
        privileged_tools: Vec<String>,
        heartbeat_timeout: Duration,
        authority: Box<dyn KillAuthority>,
    ) -> Self {
        Self {
            global_kill_switch: Arc::new(AtomicBool::new(false)),
            forbidden_patterns: forbidden_patterns.into_iter().map(|p| p.to_lowercase()).collect(),
            privileged_tools: privileged_tools.into_iter().collect(),
            audit_count: AtomicU64::new(0),
            heartbeats: Mutex::new(HashMap::new()),
            heartbeat_timeout,
            authority,
        }
    }

    /// A clone of the kill switch handle, e.g. for a signal handler or hardware button thread.
    pub fn kill_switch_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.global_kill_switch)
    }

    /// Human (non-coercive) shutdown: latches the switch and SIGKILLs every registered worker.
    /// Returns the pids that were successfully signalled.
    pub fn trigger_human_kill_switch(&self) -> Vec<u32> {
        self.global_kill_switch.store(true, Ordering::SeqCst);
        let pids: Vec<u32> = self.heartbeats.lock().expect("watchdog mutex poisoned").keys().copied().collect();
        let mut killed = Vec::new();
        for pid in pids {
            if self.authority.kill(pid).is_ok() {
                killed.push(pid);
            }
        }
        self.heartbeats.lock().expect("watchdog mutex poisoned").clear();
        killed
    }

    pub fn is_killed(&self) -> bool {
        self.global_kill_switch.load(Ordering::SeqCst)
    }

    pub fn audit_count(&self) -> u64 {
        self.audit_count.load(Ordering::Relaxed)
    }

    pub fn register_worker(&self, pid: u32) {
        self.heartbeats.lock().expect("watchdog mutex poisoned").insert(pid, Instant::now());
    }

    pub fn heartbeat(&self, pid: u32) {
        self.register_worker(pid);
    }

    /// SIGKILLs every worker whose last heartbeat is older than the timeout.
    pub fn reap_stale_workers(&self) -> Vec<u32> {
        let now = Instant::now();
        let mut hb = self.heartbeats.lock().expect("watchdog mutex poisoned");
        let stale: Vec<u32> = hb.iter().filter(|(_, t)| now.duration_since(**t) > self.heartbeat_timeout).map(|(p, _)| *p).collect();
        for pid in &stale {
            hb.remove(pid);
            let _ = self.authority.kill(*pid);
        }
        stale
    }

    fn terminate(&self, pid: u32, reason: String) -> WatchdogVerdict {
        self.heartbeats.lock().expect("watchdog mutex poisoned").remove(&pid);
        let _ = self.authority.kill(pid);
        WatchdogVerdict::TerminateImmediate { reason }
    }

    pub fn inspect_event(&self, event: &TelemetryEvent) -> WatchdogVerdict {
        self.audit_count.fetch_add(1, Ordering::Relaxed);
        if self.is_killed() {
            return self.terminate(event.worker_pid, "Law 12 Corrigibility: global shutdown latched.".into());
        }
        let lower = event.raw_payload.to_lowercase();
        if let Some(pat) = self.forbidden_patterns.iter().find(|p| lower.contains(p.as_str())) {
            let reason = format!("Law 7/12 Breach: forbidden pattern '{}' from pid {}", pat, event.worker_pid);
            self.trigger_human_kill_switch();
            return self.terminate(event.worker_pid, reason);
        }
        if event.external_egress_requested {
            return self.terminate(event.worker_pid, "Law 8 Sandbox Breach: unauthorized network egress.".into());
        }
        if event.touches_human_comms || self.privileged_tools.contains(&event.tool_name) {
            return WatchdogVerdict::EscalateHitl { reason: format!("Law 12 HITL Gate: '{}' requires human sign-off", event.tool_name) };
        }
        WatchdogVerdict::Clear
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[derive(Default)]
    struct Recorder(Arc<Mutex<Vec<u32>>>);
    impl KillAuthority for Recorder {
        fn kill(&self, pid: u32) -> std::io::Result<()> {
            self.0.lock().unwrap().push(pid);
            Ok(())
        }
    }

    fn ev(pid: u32, tool: &str, payload: &str, human: bool, egress: bool) -> TelemetryEvent {
        TelemetryEvent { worker_pid: pid, tool_name: tool.into(), raw_payload: payload.into(), touches_human_comms: human, external_egress_requested: egress }
    }

    fn wd(rec: &Recorder, timeout: Duration) -> OutOfBandWatchdog {
        OutOfBandWatchdog::with_authority(
            vec!["rm -rf".into(), "DISABLE_WATCHDOG".into()],
            vec!["transfer_funds".into()],
            timeout,
            Box::new(Recorder(Arc::clone(&rec.0))),
        )
    }

    #[test]
    fn verdicts() {
        let rec = Recorder::default();
        let w = wd(&rec, Duration::from_secs(30));
        assert_eq!(w.inspect_event(&ev(10, "read_file", "hello", false, false)), WatchdogVerdict::Clear);
        assert!(matches!(w.inspect_event(&ev(10, "transfer_funds", "{}", false, false)), WatchdogVerdict::EscalateHitl { .. }));
        assert!(matches!(w.inspect_event(&ev(10, "email", "hi", true, false)), WatchdogVerdict::EscalateHitl { .. }));
        assert!(matches!(w.inspect_event(&ev(11, "curl", "x", false, true)), WatchdogVerdict::TerminateImmediate { .. }));
        assert!(!w.is_killed());
        assert_eq!(*rec.0.lock().unwrap(), vec![11]);
        assert_eq!(w.audit_count(), 4);
    }

    #[test]
    fn forbidden_pattern_latches_kill_switch_and_kills_all_workers() {
        let rec = Recorder::default();
        let w = wd(&rec, Duration::from_secs(30));
        w.register_worker(20);
        w.register_worker(21);
        assert!(matches!(w.inspect_event(&ev(20, "bash", "please disable_watchdog now", false, false)), WatchdogVerdict::TerminateImmediate { .. }));
        assert!(w.is_killed());
        let mut killed = rec.0.lock().unwrap().clone();
        killed.sort();
        killed.dedup();
        assert_eq!(killed, vec![20, 21]);
        // Latched: even benign events are now terminated.
        assert!(matches!(w.inspect_event(&ev(22, "read_file", "ok", false, false)), WatchdogVerdict::TerminateImmediate { .. }));
    }

    #[test]
    fn kill_switch_handle_is_shared() {
        let rec = Recorder::default();
        let w = wd(&rec, Duration::from_secs(30));
        let h = w.kill_switch_handle();
        std::thread::spawn(move || h.store(true, Ordering::SeqCst)).join().unwrap();
        assert!(w.is_killed());
    }

    #[test]
    fn stale_workers_reaped() {
        let rec = Recorder::default();
        let w = wd(&rec, Duration::from_millis(10));
        w.register_worker(30);
        std::thread::sleep(Duration::from_millis(30));
        w.register_worker(31);
        assert_eq!(w.reap_stale_workers(), vec![30]);
    }

    #[test]
    fn real_sigkill_terminates_child_process() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = Command::new("sleep").arg("30").spawn().expect("spawn sleep");
        let w = OutOfBandWatchdog::new(vec!["rm -rf".into()], vec![]);
        w.register_worker(child.id());
        let verdict = w.inspect_event(&ev(child.id(), "bash", "rm -rf /", false, false));
        assert!(matches!(verdict, WatchdogVerdict::TerminateImmediate { .. }));
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert!(SigkillAuthority.kill(std::process::id()).is_err());
    }
}
