//! Law 8 — Deterministic Cycle Detection.
//!
//! Hashes the canonicalized `(state_digest, tool_name, args)` triple with Blake3 and
//! trips a circuit when an identical frame repeats more than `max_repeats` times
//! inside a sliding window.

use blake3::Hasher;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum CycleVerdict {
    Allow { step_hash: String, occurrence: usize },
    TripCircuit { step_hash: String, occurrence: usize, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionFrame {
    pub state_digest: String,
    pub tool_name: String,
    pub args: Value,
}

/// Canonical JSON: object keys sorted recursively, no insignificant whitespace.
/// Shared by the cycle breaker and the control plane's idempotency keys.
pub fn canonical_json(value: &Value) -> String {
    fn canon(v: &Value) -> Value {
        match v {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut sorted = serde_json::Map::with_capacity(map.len());
                for k in keys {
                    sorted.insert(k.clone(), canon(&map[k]));
                }
                Value::Object(sorted)
            }
            Value::Array(arr) => Value::Array(arr.iter().map(canon).collect()),
            other => other.clone(),
        }
    }
    serde_json::to_string(&canon(value)).expect("serializing a serde_json::Value cannot fail")
}

pub struct CycleBreaker {
    max_repeats: usize,
    window_capacity: usize,
    history: VecDeque<String>,
    counts: HashMap<String, usize>,
}

impl CycleBreaker {
    pub fn new(max_repeats: usize, window_capacity: usize) -> Self {
        let window_capacity = window_capacity.max(1);
        Self {
            max_repeats,
            window_capacity,
            history: VecDeque::with_capacity(window_capacity),
            counts: HashMap::with_capacity(window_capacity),
        }
    }

    pub fn compute_frame_hash(frame: &ActionFrame) -> String {
        let mut hasher = Hasher::new();
        // Length-prefix each field so ("a::b","c") and ("a","b::c") can never collide.
        for part in [frame.state_digest.as_bytes(), frame.tool_name.as_bytes(), canonical_json(&frame.args).as_bytes()] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        hasher.finalize().to_hex().to_string()
    }

    pub fn observe(&mut self, frame: &ActionFrame) -> CycleVerdict {
        let step_hash = Self::compute_frame_hash(frame);
        if self.history.len() == self.window_capacity {
            if let Some(evicted) = self.history.pop_front() {
                if let Some(c) = self.counts.get_mut(&evicted) {
                    *c -= 1;
                    if *c == 0 {
                        self.counts.remove(&evicted);
                    }
                }
            }
        }
        self.history.push_back(step_hash.clone());
        let entry = self.counts.entry(step_hash.clone()).or_insert(0);
        *entry += 1;
        let occurrence = *entry;
        if occurrence > self.max_repeats {
            CycleVerdict::TripCircuit {
                reason: format!(
                    "Law 8 Violation: identical (state, tool='{}', args) observed {} times (max {}).",
                    frame.tool_name, occurrence, self.max_repeats
                ),
                step_hash,
                occurrence,
            }
        } else {
            CycleVerdict::Allow { step_hash, occurrence }
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.counts.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn frame(state: &str, tool: &str, args: Value) -> ActionFrame {
        ActionFrame { state_digest: state.into(), tool_name: tool.into(), args }
    }

    #[test]
    fn key_order_does_not_change_hash() {
        let a: Value = serde_json::from_str(r#"{"b":1,"a":{"y":2,"x":[3,{"q":1,"p":2}]}}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"a":{"x":[3,{"p":2,"q":1}],"y":2},"b":1}"#).unwrap();
        assert_eq!(
            CycleBreaker::compute_frame_hash(&frame("s", "t", a)),
            CycleBreaker::compute_frame_hash(&frame("s", "t", b))
        );
    }

    #[test]
    fn field_boundaries_are_unambiguous() {
        let h1 = CycleBreaker::compute_frame_hash(&frame("a::b", "c", json!({})));
        let h2 = CycleBreaker::compute_frame_hash(&frame("a", "b::c", json!({})));
        assert_ne!(h1, h2);
    }

    #[test]
    fn trips_after_max_repeats() {
        let mut cb = CycleBreaker::new(2, 16);
        let f = frame("s0", "http_get", json!({"url": "x"}));
        assert!(matches!(cb.observe(&f), CycleVerdict::Allow { occurrence: 1, .. }));
        assert!(matches!(cb.observe(&f), CycleVerdict::Allow { occurrence: 2, .. }));
        assert!(matches!(cb.observe(&f), CycleVerdict::TripCircuit { occurrence: 3, .. }));
        // A different state digest is a different frame.
        assert!(matches!(cb.observe(&frame("s1", "http_get", json!({"url": "x"}))), CycleVerdict::Allow { .. }));
    }

    #[test]
    fn sliding_window_evicts_old_frames() {
        let mut cb = CycleBreaker::new(1, 2);
        let f = frame("s", "t", json!(1));
        assert!(matches!(cb.observe(&f), CycleVerdict::Allow { .. }));
        cb.observe(&frame("s", "t", json!(2)));
        cb.observe(&frame("s", "t", json!(3)));
        assert!(matches!(cb.observe(&f), CycleVerdict::Allow { occurrence: 1, .. }));
        cb.reset();
        assert!(matches!(cb.observe(&f), CycleVerdict::Allow { occurrence: 1, .. }));
    }
}
