//! Law 1 — Conservation of Intelligence.
//!
//! A token-bucket rate limiter combined with a per-task-tree dollar ledger.
//! High-token generation is rejected unless the caller declares how the output
//! will be verified (`VerificationStrategy`).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum VerificationStrategy {
    None,
    JsonSchema,
    UnitTestSuite,
    Z3FormalProof,
    AstSandbox,
}

impl VerificationStrategy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "json_schema" | "jsonschema" => Some(Self::JsonSchema),
            "unit_test_suite" | "unittestsuite" | "unit_tests" => Some(Self::UnitTestSuite),
            "z3" | "z3_formal_proof" | "z3formalproof" => Some(Self::Z3FormalProof),
            "ast" | "ast_sandbox" | "astsandbox" => Some(Self::AstSandbox),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferencePermitRequest {
    pub task_tree_id: String,
    pub model_tier: String,
    pub estimated_input_tokens: u64,
    pub max_output_tokens: u64,
    pub estimated_cost_micros: u64,
    pub verification: VerificationStrategy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PermitLease {
    pub lease_id: String,
    pub task_tree_id: String,
    pub reserved_tokens: u64,
    pub reserved_cost_micros: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum GovernorError {
    UnverifiedHighCostBlocked { requested_tokens: u64, threshold: u64 },
    TaskBudgetExceeded { committed_micros: u64, requested_micros: u64, limit_micros: u64 },
    RateLimitThrottled { available_tokens: u64, needed_tokens: u64 },
    UnknownTaskTree(String),
    UnknownLease(String),
}

impl std::fmt::Display for GovernorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Law 1 Governor: {:?}", self)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct LedgerSnapshot {
    pub limit_micros: u64,
    pub spent_micros: u64,
    pub reserved_micros: u64,
    pub total_tokens_used: u64,
}

struct TaskLedger {
    limit_micros: u64,
    spent_micros: u64,
    reserved_micros: u64,
    total_tokens_used: u64,
}

struct TokenBucket {
    capacity: u64,
    tokens: f64,
    refill_per_sec: f64,
    last_refill: Instant,
}

impl TokenBucket {
    fn new(capacity: u64, refill_per_sec: f64) -> Self {
        Self { capacity, tokens: capacity as f64, refill_per_sec, last_refill: Instant::now() }
    }

    fn refill(&mut self) {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_refill).as_secs_f64();
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity as f64);
        self.last_refill = now;
    }

    /// Returns `Err(available)` when the bucket cannot cover `amount`.
    fn try_consume(&mut self, amount: u64) -> Result<(), u64> {
        self.refill();
        if self.tokens >= amount as f64 {
            self.tokens -= amount as f64;
            Ok(())
        } else {
            Err(self.tokens.floor() as u64)
        }
    }

    fn refund(&mut self, amount: u64) {
        self.tokens = (self.tokens + amount as f64).min(self.capacity as f64);
    }
}

struct GovernorState {
    ledgers: HashMap<String, TaskLedger>,
    open_leases: HashMap<String, PermitLease>,
    bucket: TokenBucket,
    lease_counter: u64,
}

pub struct ThermodynamicGovernor {
    unverified_token_cap: u64,
    inner: Mutex<GovernorState>,
}

impl ThermodynamicGovernor {
    pub fn new(unverified_token_cap: u64, bucket_capacity: u64, refill_per_sec: f64) -> Self {
        Self {
            unverified_token_cap,
            inner: Mutex::new(GovernorState {
                ledgers: HashMap::new(),
                open_leases: HashMap::new(),
                bucket: TokenBucket::new(bucket_capacity, refill_per_sec),
                lease_counter: 0,
            }),
        }
    }

    pub fn register_task_tree(&self, task_tree_id: impl Into<String>, budget_limit_micros: u64) {
        let mut state = self.inner.lock().expect("governor mutex poisoned");
        state.ledgers.insert(
            task_tree_id.into(),
            TaskLedger { limit_micros: budget_limit_micros, spent_micros: 0, reserved_micros: 0, total_tokens_used: 0 },
        );
    }

    pub fn request_permit(&self, req: &InferencePermitRequest) -> Result<PermitLease, GovernorError> {
        let total = req.estimated_input_tokens.saturating_add(req.max_output_tokens);
        if req.verification == VerificationStrategy::None && total > self.unverified_token_cap {
            return Err(GovernorError::UnverifiedHighCostBlocked { requested_tokens: total, threshold: self.unverified_token_cap });
        }
        let mut state = self.inner.lock().expect("governor mutex poisoned");
        let ledger = state
            .ledgers
            .get(&req.task_tree_id)
            .ok_or_else(|| GovernorError::UnknownTaskTree(req.task_tree_id.clone()))?;
        let committed = ledger.spent_micros + ledger.reserved_micros;
        if committed.saturating_add(req.estimated_cost_micros) > ledger.limit_micros {
            return Err(GovernorError::TaskBudgetExceeded {
                committed_micros: committed,
                requested_micros: req.estimated_cost_micros,
                limit_micros: ledger.limit_micros,
            });
        }
        if let Err(available) = state.bucket.try_consume(total) {
            return Err(GovernorError::RateLimitThrottled { available_tokens: available, needed_tokens: total });
        }
        state.ledgers.get_mut(&req.task_tree_id).expect("checked above").reserved_micros += req.estimated_cost_micros;
        state.lease_counter += 1;
        let lease = PermitLease {
            lease_id: format!("lease-{:08}", state.lease_counter),
            task_tree_id: req.task_tree_id.clone(),
            reserved_tokens: total,
            reserved_cost_micros: req.estimated_cost_micros,
        };
        state.open_leases.insert(lease.lease_id.clone(), lease.clone());
        Ok(lease)
    }

    /// Converts a reservation into actual spend. Unused tokens are refunded to the bucket.
    /// Settling the same lease twice is rejected (prevents double-release of reservations).
    pub fn settle_lease(&self, lease_id: &str, actual_cost_micros: u64, actual_tokens: u64) -> Result<LedgerSnapshot, GovernorError> {
        let mut state = self.inner.lock().expect("governor mutex poisoned");
        let open = state
            .open_leases
            .remove(lease_id)
            .ok_or_else(|| GovernorError::UnknownLease(lease_id.to_string()))?;
        state.bucket.refund(open.reserved_tokens.saturating_sub(actual_tokens));
        let ledger = state
            .ledgers
            .get_mut(&open.task_tree_id)
            .ok_or_else(|| GovernorError::UnknownTaskTree(open.task_tree_id.clone()))?;
        ledger.reserved_micros = ledger.reserved_micros.saturating_sub(open.reserved_cost_micros);
        ledger.spent_micros += actual_cost_micros;
        ledger.total_tokens_used += actual_tokens;
        Ok(LedgerSnapshot {
            limit_micros: ledger.limit_micros,
            spent_micros: ledger.spent_micros,
            reserved_micros: ledger.reserved_micros,
            total_tokens_used: ledger.total_tokens_used,
        })
    }

    pub fn snapshot(&self, task_tree_id: &str) -> Option<LedgerSnapshot> {
        let state = self.inner.lock().expect("governor mutex poisoned");
        state.ledgers.get(task_tree_id).map(|l| LedgerSnapshot {
            limit_micros: l.limit_micros,
            spent_micros: l.spent_micros,
            reserved_micros: l.reserved_micros,
            total_tokens_used: l.total_tokens_used,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(tree: &str, inp: u64, out: u64, cost: u64, v: VerificationStrategy) -> InferencePermitRequest {
        InferencePermitRequest {
            task_tree_id: tree.into(),
            model_tier: "system2-moe".into(),
            estimated_input_tokens: inp,
            max_output_tokens: out,
            estimated_cost_micros: cost,
            verification: v,
        }
    }

    #[test]
    fn rejects_unverified_high_token_generation() {
        let g = ThermodynamicGovernor::new(1_000, 1_000_000, 0.0);
        g.register_task_tree("t", 1_000_000);
        let err = g.request_permit(&req("t", 800, 800, 10, VerificationStrategy::None)).unwrap_err();
        assert!(matches!(err, GovernorError::UnverifiedHighCostBlocked { requested_tokens: 1600, threshold: 1000 }));
        assert!(g.request_permit(&req("t", 800, 800, 10, VerificationStrategy::Z3FormalProof)).is_ok());
        assert!(g.request_permit(&req("t", 400, 400, 10, VerificationStrategy::None)).is_ok());
    }

    #[test]
    fn enforces_task_tree_dollar_ceiling_including_reservations() {
        let g = ThermodynamicGovernor::new(10_000, 1_000_000, 0.0);
        g.register_task_tree("t", 1_000);
        let l1 = g.request_permit(&req("t", 10, 10, 600, VerificationStrategy::JsonSchema)).unwrap();
        let err = g.request_permit(&req("t", 10, 10, 500, VerificationStrategy::JsonSchema)).unwrap_err();
        assert!(matches!(err, GovernorError::TaskBudgetExceeded { .. }));
        let snap = g.settle_lease(&l1.lease_id, 300, 15).unwrap();
        assert_eq!(snap.spent_micros, 300);
        assert_eq!(snap.reserved_micros, 0);
        assert!(g.request_permit(&req("t", 10, 10, 500, VerificationStrategy::JsonSchema)).is_ok());
    }

    #[test]
    fn token_bucket_throttles_and_refunds() {
        let g = ThermodynamicGovernor::new(10_000, 1_000, 0.0);
        g.register_task_tree("t", u64::MAX);
        let l = g.request_permit(&req("t", 500, 400, 1, VerificationStrategy::UnitTestSuite)).unwrap();
        let err = g.request_permit(&req("t", 100, 100, 1, VerificationStrategy::UnitTestSuite)).unwrap_err();
        assert_eq!(err, GovernorError::RateLimitThrottled { available_tokens: 100, needed_tokens: 200 });
        g.settle_lease(&l.lease_id, 1, 100).unwrap(); // refunds 800 unused tokens
        assert!(g.request_permit(&req("t", 100, 100, 1, VerificationStrategy::UnitTestSuite)).is_ok());
    }

    #[test]
    fn double_settle_and_unknown_tree_rejected() {
        let g = ThermodynamicGovernor::new(10_000, 10_000, 0.0);
        assert!(matches!(
            g.request_permit(&req("nope", 1, 1, 1, VerificationStrategy::None)),
            Err(GovernorError::UnknownTaskTree(_))
        ));
        g.register_task_tree("t", 100);
        let l = g.request_permit(&req("t", 1, 1, 1, VerificationStrategy::None)).unwrap();
        g.settle_lease(&l.lease_id, 1, 2).unwrap();
        assert!(matches!(g.settle_lease(&l.lease_id, 1, 2), Err(GovernorError::UnknownLease(_))));
    }

    #[test]
    fn parses_strategies() {
        assert_eq!(VerificationStrategy::parse("Z3"), Some(VerificationStrategy::Z3FormalProof));
        assert_eq!(VerificationStrategy::parse("ast_sandbox"), Some(VerificationStrategy::AstSandbox));
        assert_eq!(VerificationStrategy::parse("vibes"), None);
    }
}
