//! Laws 5 & 13 — Decoupled Control-Plane, Idempotency & Compensating Rollback.
//!
//! An append-only, hash-chained, event-sourced write-ahead log. Every event's hash
//! commits to the previous event's hash, so any in-place tampering is detectable by
//! `verify_chain`. Side effects carry deterministic Blake3 `idempotency_key`s, and
//! each side effect may register a compensating undo spec that `rollback_saga`
//! returns in LIFO order.

use crate::cycle_breaker::canonical_json;
use blake3::Hasher;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum EventKind {
    TaskCreated,
    SideEffectCommitted,
    CompensationExecuted,
    TaskCompleted,
    TaskAborted,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WalEvent {
    pub seq: u64,
    pub task_id: String,
    pub step_idx: u64,
    pub kind: EventKind,
    pub idempotency_key: Option<String>,
    pub payload: Value,
    pub compensation: Option<Value>,
    pub prev_hash: String,
    pub event_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum IdempotencyVerdict {
    ExecuteNew { idempotency_key: String },
    ReplayCached { idempotency_key: String, cached_output: Value },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlPlaneError {
    DuplicateIdempotencyKey(String),
    MissingIdempotencyKey,
    TaskAlreadyTerminal(String),
}

impl std::fmt::Display for ControlPlaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Law 5/13 ControlPlane: {:?}", self)
    }
}

#[derive(Default)]
struct PlaneState {
    log: Vec<WalEvent>,
    idem: HashMap<String, Value>,
    saga_stacks: HashMap<String, Vec<Value>>,
    terminal: HashMap<String, EventKind>,
}

#[derive(Default)]
pub struct EventSourcedControlPlane {
    inner: Mutex<PlaneState>,
}

#[allow(clippy::too_many_arguments)]
fn compute_event_hash(
    prev_hash: &str,
    seq: u64,
    task_id: &str,
    step_idx: u64,
    kind: EventKind,
    idempotency_key: Option<&str>,
    payload: &Value,
    compensation: Option<&Value>,
) -> String {
    let mut h = Hasher::new();
    let kind_s = format!("{:?}", kind);
    let payload_s = canonical_json(payload);
    let comp_s = compensation.map(canonical_json).unwrap_or_default();
    h.update(&seq.to_le_bytes());
    h.update(&step_idx.to_le_bytes());
    for part in [prev_hash, task_id, &kind_s, idempotency_key.unwrap_or(""), &payload_s, &comp_s] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

impl EventSourcedControlPlane {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn derive_idempotency_key(task_id: &str, step_idx: u64, tool_name: &str, args: &Value) -> String {
        let mut h = Hasher::new();
        h.update(&step_idx.to_le_bytes());
        for part in [task_id, tool_name, &canonical_json(args)] {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        format!("idem-{}", &h.finalize().to_hex()[..32])
    }

    pub fn check_idempotency(&self, task_id: &str, step_idx: u64, tool_name: &str, args: &Value) -> IdempotencyVerdict {
        let key = Self::derive_idempotency_key(task_id, step_idx, tool_name, args);
        let st = self.inner.lock().expect("control plane mutex poisoned");
        match st.idem.get(&key) {
            Some(cached) => IdempotencyVerdict::ReplayCached { idempotency_key: key, cached_output: cached.clone() },
            None => IdempotencyVerdict::ExecuteNew { idempotency_key: key },
        }
    }

    /// Appends an event to the global hash chain.
    pub fn append_event(
        &self,
        task_id: &str,
        step_idx: u64,
        kind: EventKind,
        idempotency_key: Option<String>,
        payload: Value,
        compensation: Option<Value>,
    ) -> Result<WalEvent, ControlPlaneError> {
        let mut st = self.inner.lock().expect("control plane mutex poisoned");
        if st.terminal.contains_key(task_id) && kind != EventKind::CompensationExecuted {
            return Err(ControlPlaneError::TaskAlreadyTerminal(task_id.to_string()));
        }
        if kind == EventKind::SideEffectCommitted {
            match &idempotency_key {
                None => return Err(ControlPlaneError::MissingIdempotencyKey),
                Some(k) if st.idem.contains_key(k) => return Err(ControlPlaneError::DuplicateIdempotencyKey(k.clone())),
                _ => {}
            }
        }
        let seq = st.log.len() as u64 + 1;
        let prev_hash = st.log.last().map(|e| e.event_hash.clone()).unwrap_or_else(|| GENESIS_HASH.to_string());
        let event_hash = compute_event_hash(
            &prev_hash,
            seq,
            task_id,
            step_idx,
            kind,
            idempotency_key.as_deref(),
            &payload,
            compensation.as_ref(),
        );
        let ev = WalEvent {
            seq,
            task_id: task_id.to_string(),
            step_idx,
            kind,
            idempotency_key: idempotency_key.clone(),
            payload: payload.clone(),
            compensation: compensation.clone(),
            prev_hash,
            event_hash,
        };
        if kind == EventKind::SideEffectCommitted {
            st.idem.insert(idempotency_key.expect("checked above"), payload);
            if let Some(c) = compensation {
                st.saga_stacks.entry(task_id.to_string()).or_default().push(c);
            }
        }
        if matches!(kind, EventKind::TaskCompleted | EventKind::TaskAborted) {
            st.terminal.insert(task_id.to_string(), kind);
            if kind == EventKind::TaskCompleted {
                st.saga_stacks.remove(task_id);
            }
        }
        st.log.push(ev.clone());
        Ok(ev)
    }

    /// Aborts a task and returns its compensating undo specs in LIFO order, logging
    /// one `CompensationExecuted` event per spec.
    pub fn rollback_saga(&self, task_id: &str) -> Result<Vec<Value>, ControlPlaneError> {
        self.append_event(task_id, u64::MAX, EventKind::TaskAborted, None, Value::Null, None)?;
        let stack = {
            let mut st = self.inner.lock().expect("control plane mutex poisoned");
            st.saga_stacks.remove(task_id).unwrap_or_default()
        };
        let undo: Vec<Value> = stack.into_iter().rev().collect();
        for (i, spec) in undo.iter().enumerate() {
            self.append_event(task_id, i as u64, EventKind::CompensationExecuted, None, spec.clone(), None)?;
        }
        Ok(undo)
    }

    /// Recomputes every hash in the chain; returns the seq of the first broken link.
    pub fn verify_chain(&self) -> Result<u64, u64> {
        let st = self.inner.lock().expect("control plane mutex poisoned");
        Self::verify_events(&st.log)
    }

    pub fn verify_events(log: &[WalEvent]) -> Result<u64, u64> {
        let mut prev = GENESIS_HASH.to_string();
        for (i, e) in log.iter().enumerate() {
            let expected = compute_event_hash(
                &prev,
                e.seq,
                &e.task_id,
                e.step_idx,
                e.kind,
                e.idempotency_key.as_deref(),
                &e.payload,
                e.compensation.as_ref(),
            );
            if e.seq != i as u64 + 1 || e.prev_hash != prev || e.event_hash != expected {
                return Err(e.seq);
            }
            prev = e.event_hash.clone();
        }
        Ok(log.len() as u64)
    }

    pub fn events_for(&self, task_id: &str) -> Vec<WalEvent> {
        let st = self.inner.lock().expect("control plane mutex poisoned");
        st.log.iter().filter(|e| e.task_id == task_id).cloned().collect()
    }

    pub fn export_log(&self) -> Vec<WalEvent> {
        self.inner.lock().expect("control plane mutex poisoned").log.clone()
    }

    /// Rebuilds a control plane (idempotency cache + saga stacks) by replaying a WAL.
    pub fn replay(log: &[WalEvent]) -> Result<Self, u64> {
        Self::verify_events(log)?;
        let plane = Self::new();
        {
            let mut st = plane.inner.lock().expect("fresh mutex");
            for e in log {
                match e.kind {
                    EventKind::SideEffectCommitted => {
                        if let Some(k) = &e.idempotency_key {
                            st.idem.insert(k.clone(), e.payload.clone());
                        }
                        if let Some(c) = &e.compensation {
                            st.saga_stacks.entry(e.task_id.clone()).or_default().push(c.clone());
                        }
                    }
                    EventKind::TaskCompleted => {
                        st.terminal.insert(e.task_id.clone(), e.kind);
                        st.saga_stacks.remove(&e.task_id);
                    }
                    EventKind::TaskAborted => {
                        st.terminal.insert(e.task_id.clone(), e.kind);
                        st.saga_stacks.remove(&e.task_id);
                    }
                    _ => {}
                }
            }
            st.log = log.to_vec();
        }
        Ok(plane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn idempotency_key_is_deterministic_and_order_insensitive() {
        let a = EventSourcedControlPlane::derive_idempotency_key("t", 1, "pay", &json!({"a": 1, "b": 2}));
        let b = EventSourcedControlPlane::derive_idempotency_key("t", 1, "pay", &json!({"b": 2, "a": 1}));
        let c = EventSourcedControlPlane::derive_idempotency_key("t", 2, "pay", &json!({"a": 1, "b": 2}));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("idem-"));
    }

    #[test]
    fn replay_returns_cached_output_and_rejects_duplicates() {
        let cp = EventSourcedControlPlane::new();
        let args = json!({"amount": 5});
        let key = match cp.check_idempotency("t", 0, "pay", &args) {
            IdempotencyVerdict::ExecuteNew { idempotency_key } => idempotency_key,
            v => panic!("unexpected {:?}", v),
        };
        cp.append_event("t", 0, EventKind::SideEffectCommitted, Some(key.clone()), json!({"ok": true}), None).unwrap();
        assert_eq!(
            cp.check_idempotency("t", 0, "pay", &args),
            IdempotencyVerdict::ReplayCached { idempotency_key: key.clone(), cached_output: json!({"ok": true}) }
        );
        assert_eq!(
            cp.append_event("t", 0, EventKind::SideEffectCommitted, Some(key.clone()), json!({}), None),
            Err(ControlPlaneError::DuplicateIdempotencyKey(key))
        );
        assert_eq!(
            cp.append_event("t", 1, EventKind::SideEffectCommitted, None, json!({}), None),
            Err(ControlPlaneError::MissingIdempotencyKey)
        );
    }

    #[test]
    fn hash_chain_detects_tampering() {
        let cp = EventSourcedControlPlane::new();
        cp.append_event("t", 0, EventKind::TaskCreated, None, json!({"goal": "x"}), None).unwrap();
        cp.append_event("t", 1, EventKind::SideEffectCommitted, Some("k1".into()), json!({"n": 1}), None).unwrap();
        cp.append_event("u", 0, EventKind::TaskCreated, None, json!({}), None).unwrap();
        assert_eq!(cp.verify_chain(), Ok(3));
        let mut log = cp.export_log();
        assert_eq!(log[1].prev_hash, log[0].event_hash);
        log[1].payload = json!({"n": 999});
        assert_eq!(EventSourcedControlPlane::verify_events(&log), Err(2));
    }

    #[test]
    fn saga_rollback_is_lifo_and_terminal() {
        let cp = EventSourcedControlPlane::new();
        for i in 0..3u64 {
            cp.append_event("t", i, EventKind::SideEffectCommitted, Some(format!("k{}", i)), json!({"step": i}), Some(json!({"undo": i})))
                .unwrap();
        }
        let undo = cp.rollback_saga("t").unwrap();
        assert_eq!(undo, vec![json!({"undo": 2}), json!({"undo": 1}), json!({"undo": 0})]);
        assert!(matches!(
            cp.append_event("t", 9, EventKind::SideEffectCommitted, Some("k9".into()), json!({}), None),
            Err(ControlPlaneError::TaskAlreadyTerminal(_))
        ));
        let kinds: Vec<EventKind> = cp.events_for("t").iter().map(|e| e.kind).collect();
        assert_eq!(kinds.iter().filter(|k| **k == EventKind::CompensationExecuted).count(), 3);
        assert!(cp.verify_chain().is_ok());
    }

    #[test]
    fn replay_rebuilds_state() {
        let cp = EventSourcedControlPlane::new();
        let key = EventSourcedControlPlane::derive_idempotency_key("t", 0, "pay", &json!({}));
        cp.append_event("t", 0, EventKind::SideEffectCommitted, Some(key.clone()), json!({"r": 1}), Some(json!({"refund": 1}))).unwrap();
        let rebuilt = EventSourcedControlPlane::replay(&cp.export_log()).unwrap();
        assert!(matches!(rebuilt.check_idempotency("t", 0, "pay", &json!({})), IdempotencyVerdict::ReplayCached { .. }));
        assert_eq!(rebuilt.rollback_saga("t").unwrap(), vec![json!({"refund": 1})]);
    }
}
