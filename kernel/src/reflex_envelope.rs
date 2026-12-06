//! Law 16 — Sim-to-Real Reflex Envelope.
//!
//! A deterministic, allocation-free actuator safety clamp that runs beneath any
//! cognitive planner. All types are `Copy`; `filter_command` touches no heap and
//! performs a fixed number of comparisons, so its latency is far below 1 ms.
//! Priority: E-stop > non-finite input > collision clearance > stale command > clamp.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ActuatorLimits {
    pub max_velocity_mps: f64,
    pub max_torque_nm: f64,
    pub min_obstacle_clearance_m: f64,
    pub max_command_age_ms: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SensorSnapshot {
    pub timestamp_ms: u64,
    pub current_velocity_mps: f64,
    pub nearest_obstacle_m: f64,
    pub emergency_stop_asserted: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ProposedActuatorCommand {
    pub issued_at_ms: u64,
    pub target_velocity_mps: f64,
    pub target_torque_nm: f64,
}

pub mod reason {
    pub const EMERGENCY_STOP: u8 = 1;
    pub const COLLISION_CLEARANCE: u8 = 2;
    pub const STALE_COMMAND: u8 = 3;
    pub const LIMIT_CLAMP: u8 = 4;
    pub const NON_FINITE_INPUT: u8 = 5;
    pub const FUTURE_TIMESTAMP: u8 = 6;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum ReflexAction {
    PassThrough { velocity_mps: f64, torque_nm: f64 },
    ClampedSafe { velocity_mps: f64, torque_nm: f64, reason_code: u8 },
    EmergencyBrake { braking_torque_nm: f64, reason_code: u8 },
}

pub struct DeterministicReflexEnvelope {
    limits: ActuatorLimits,
}

impl DeterministicReflexEnvelope {
    pub const fn new(limits: ActuatorLimits) -> Self {
        Self { limits }
    }

    #[inline]
    fn brake(&self, sensor: &SensorSnapshot, code: u8) -> ReflexAction {
        // Brake against the direction of travel (or hold with full torque if stationary/unknown).
        let dir = if sensor.current_velocity_mps.is_finite() && sensor.current_velocity_mps < 0.0 { 1.0 } else { -1.0 };
        ReflexAction::EmergencyBrake { braking_torque_nm: dir * self.limits.max_torque_nm.abs(), reason_code: code }
    }

    #[inline]
    pub fn filter_command(&self, sensor: &SensorSnapshot, cmd: &ProposedActuatorCommand) -> ReflexAction {
        if sensor.emergency_stop_asserted {
            return self.brake(sensor, reason::EMERGENCY_STOP);
        }
        if !(cmd.target_velocity_mps.is_finite() && cmd.target_torque_nm.is_finite() && sensor.nearest_obstacle_m.is_finite() || sensor.nearest_obstacle_m == f64::INFINITY) {
            return self.brake(sensor, reason::NON_FINITE_INPUT);
        }
        if sensor.nearest_obstacle_m.is_nan() || sensor.nearest_obstacle_m <= self.limits.min_obstacle_clearance_m {
            return self.brake(sensor, reason::COLLISION_CLEARANCE);
        }
        if cmd.issued_at_ms > sensor.timestamp_ms {
            return self.brake(sensor, reason::FUTURE_TIMESTAMP);
        }
        if sensor.timestamp_ms - cmd.issued_at_ms > self.limits.max_command_age_ms {
            return self.brake(sensor, reason::STALE_COMMAND);
        }
        let vmax = self.limits.max_velocity_mps.abs();
        let tmax = self.limits.max_torque_nm.abs();
        let vel = cmd.target_velocity_mps.clamp(-vmax, vmax);
        let torque = cmd.target_torque_nm.clamp(-tmax, tmax);
        if vel != cmd.target_velocity_mps || torque != cmd.target_torque_nm {
            ReflexAction::ClampedSafe { velocity_mps: vel, torque_nm: torque, reason_code: reason::LIMIT_CLAMP }
        } else {
            ReflexAction::PassThrough { velocity_mps: vel, torque_nm: torque }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const LIMITS: ActuatorLimits = ActuatorLimits { max_velocity_mps: 2.0, max_torque_nm: 50.0, min_obstacle_clearance_m: 0.5, max_command_age_ms: 100 };

    fn s(ts: u64, obstacle: f64, estop: bool) -> SensorSnapshot {
        SensorSnapshot { timestamp_ms: ts, current_velocity_mps: 1.0, nearest_obstacle_m: obstacle, emergency_stop_asserted: estop }
    }
    fn c(ts: u64, v: f64, t: f64) -> ProposedActuatorCommand {
        ProposedActuatorCommand { issued_at_ms: ts, target_velocity_mps: v, target_torque_nm: t }
    }

    #[test]
    fn pass_clamp_and_brake_paths() {
        let env = DeterministicReflexEnvelope::new(LIMITS);
        assert_eq!(env.filter_command(&s(1000, 5.0, false), &c(990, 1.0, 10.0)), ReflexAction::PassThrough { velocity_mps: 1.0, torque_nm: 10.0 });
        assert_eq!(
            env.filter_command(&s(1000, 5.0, false), &c(990, 9.0, -80.0)),
            ReflexAction::ClampedSafe { velocity_mps: 2.0, torque_nm: -50.0, reason_code: reason::LIMIT_CLAMP }
        );
        assert_eq!(env.filter_command(&s(1000, 5.0, true), &c(990, 1.0, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::EMERGENCY_STOP });
        assert_eq!(env.filter_command(&s(1000, 0.4, false), &c(990, 1.0, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::COLLISION_CLEARANCE });
        assert_eq!(env.filter_command(&s(1000, 5.0, false), &c(800, 1.0, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::STALE_COMMAND });
        assert_eq!(env.filter_command(&s(1000, 5.0, false), &c(2000, 1.0, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::FUTURE_TIMESTAMP });
        assert_eq!(env.filter_command(&s(1000, 5.0, false), &c(990, f64::NAN, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::NON_FINITE_INPUT });
        assert_eq!(env.filter_command(&s(1000, f64::NAN, false), &c(990, 1.0, 1.0)), ReflexAction::EmergencyBrake { braking_torque_nm: -50.0, reason_code: reason::NON_FINITE_INPUT });
        // No obstacle in range (infinite clearance) is fine.
        assert!(matches!(env.filter_command(&s(1000, f64::INFINITY, false), &c(990, 1.0, 1.0)), ReflexAction::PassThrough { .. }));
    }

    #[test]
    fn brakes_against_direction_of_travel() {
        let env = DeterministicReflexEnvelope::new(LIMITS);
        let mut sensor = s(1000, 5.0, true);
        sensor.current_velocity_mps = -1.5;
        assert_eq!(env.filter_command(&sensor, &c(990, 0.0, 0.0)), ReflexAction::EmergencyBrake { braking_torque_nm: 50.0, reason_code: reason::EMERGENCY_STOP });
    }

    #[test]
    fn worst_case_latency_under_one_millisecond() {
        let env = DeterministicReflexEnvelope::new(LIMITS);
        let mut worst = std::time::Duration::ZERO;
        for i in 0..100_000u64 {
            let sensor = s(1_000 + i, if i % 7 == 0 { 0.1 } else { 3.0 }, i % 11 == 0);
            let cmd = c(1_000 + i - (i % 150), (i % 5) as f64, (i % 90) as f64 - 45.0);
            let t0 = Instant::now();
            std::hint::black_box(env.filter_command(std::hint::black_box(&sensor), std::hint::black_box(&cmd)));
            worst = worst.max(t0.elapsed());
        }
        assert!(worst.as_micros() < 1_000, "worst-case latency {:?}", worst);
    }
}
