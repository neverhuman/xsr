//! Rejection rules.  Fixed before any run and never based on the latency being measured, so a
//! slow trial cannot be discarded for being slow.  Rejected trials stay in the raw log.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// A trial is rejected when it waited on the run queue longer than
    /// `max(runq_wait_frac * wall, runq_wait_floor_ms)`.
    pub runq_wait_frac: f64,
    pub runq_wait_floor_ms: f64,
    /// SMT sibling busy fraction over the block.
    pub sibling_busy_max: f64,
    /// Hard + soft interrupt share of the pinned CPU over the block.
    pub irq_share_max: f64,
    /// Relative deviation of the block's effective frequency from the session median.
    pub freq_dev_max: f64,
    /// Relative deviation of the block's canary time from the session median.
    pub canary_dev_max: f64,
    /// CPU time over wall above this marks the engine as not single-threaded (a flag, not a
    /// rejection).
    pub multi_thread_ratio: f64,
    /// A session with a larger rejected share is invalid and must be rescheduled.
    pub session_reject_max: f64,
}

impl Rules {
    pub const V1: Rules = Rules {
        runq_wait_frac: 0.01,
        runq_wait_floor_ms: 0.2,
        sibling_busy_max: 0.02,
        irq_share_max: 0.005,
        freq_dev_max: 0.03,
        canary_dev_max: 0.03,
        multi_thread_ratio: 1.05,
        session_reject_max: 0.30,
    };

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "runq_wait_frac": self.runq_wait_frac,
            "runq_wait_floor_ms": self.runq_wait_floor_ms,
            "sibling_busy_max": self.sibling_busy_max,
            "irq_share_max": self.irq_share_max,
            "freq_dev_max": self.freq_dev_max,
            "canary_dev_max": self.canary_dev_max,
            "multi_thread_ratio": self.multi_thread_ratio,
            "session_reject_max": self.session_reject_max,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    RunQueueWait,
    SiblingBusy,
    IrqLoad,
    FrequencyDrift,
    CanaryDrift,
}

impl Reason {
    pub fn label(&self) -> &'static str {
        match self {
            Reason::RunQueueWait => "run_queue_wait",
            Reason::SiblingBusy => "sibling_busy",
            Reason::IrqLoad => "irq_load",
            Reason::FrequencyDrift => "frequency_drift",
            Reason::CanaryDrift => "canary_drift",
        }
    }
}

/// Per-trial rule.  `wait_ms` is run-queue wait of the adapter process during the trial.
pub fn trial_reasons(rules: &Rules, wall_ms: f64, wait_ms: Option<f64>) -> Vec<Reason> {
    let mut out = Vec::new();
    if let Some(w) = wait_ms {
        if w > (rules.runq_wait_frac * wall_ms).max(rules.runq_wait_floor_ms) {
            out.push(Reason::RunQueueWait);
        }
    }
    out
}

/// What was observed over one block of back-to-back trials.  `None` = could not be observed on
/// this platform; an unobserved signal never rejects, and the receipt says it was unobserved.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BlockSignals {
    pub sibling_busy: Option<f64>,
    pub irq_share: Option<f64>,
    /// Effective frequency of the pinned CPU, as a ratio to its nominal (APERF/MPERF).
    pub freq_ratio: Option<f64>,
    /// Wall time of the fixed canary workload, milliseconds.
    pub canary_ms: Option<f64>,
}

/// Block rules that need no session context.
pub fn block_reasons(rules: &Rules, s: &BlockSignals) -> Vec<Reason> {
    let mut out = Vec::new();
    if s.sibling_busy.is_some_and(|v| v > rules.sibling_busy_max) {
        out.push(Reason::SiblingBusy);
    }
    if s.irq_share.is_some_and(|v| v > rules.irq_share_max) {
        out.push(Reason::IrqLoad);
    }
    out
}

/// Block rules relative to the session medians (applied after the session, before summarising).
pub fn drift_reasons(
    rules: &Rules,
    s: &BlockSignals,
    session_freq_median: Option<f64>,
    session_canary_median: Option<f64>,
) -> Vec<Reason> {
    let mut out = Vec::new();
    if let (Some(v), Some(m)) = (s.freq_ratio, session_freq_median) {
        if m > 0.0 && ((v - m) / m).abs() > rules.freq_dev_max {
            out.push(Reason::FrequencyDrift);
        }
    }
    if let (Some(v), Some(m)) = (s.canary_ms, session_canary_median) {
        if m > 0.0 && ((v - m) / m).abs() > rules.canary_dev_max {
            out.push(Reason::CanaryDrift);
        }
    }
    out
}

/// True when the session must be thrown away and rescheduled.
pub fn session_invalid(rules: &Rules, attempted: usize, rejected: usize) -> bool {
    attempted > 0 && rejected as f64 / attempted as f64 > rules.session_reject_max
}

/// True when the adapter used more CPU time than one thread could.
pub fn not_single_thread(rules: &Rules, cpu_ms: f64, wall_ms: f64) -> bool {
    wall_ms > 0.0 && cpu_ms / wall_ms > rules.multi_thread_ratio
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: Rules = Rules::V1;

    #[test]
    fn run_queue_rule_uses_the_larger_of_fraction_and_floor() {
        // 10 ms trial: the floor (0.2 ms) dominates 1 % (0.1 ms).
        assert!(trial_reasons(&R, 10.0, Some(0.15)).is_empty());
        assert_eq!(
            trial_reasons(&R, 10.0, Some(0.25)),
            vec![Reason::RunQueueWait]
        );
        // 1 s trial: 1 % (10 ms) dominates.
        assert!(trial_reasons(&R, 1000.0, Some(9.0)).is_empty());
        assert_eq!(
            trial_reasons(&R, 1000.0, Some(11.0)),
            vec![Reason::RunQueueWait]
        );
        // Unobserved never rejects.
        assert!(trial_reasons(&R, 10.0, None).is_empty());
    }

    #[test]
    fn a_slow_but_clean_trial_is_kept() {
        // Rules never look at how long the trial took relative to others.
        assert!(trial_reasons(&R, 50_000.0, Some(0.0)).is_empty());
    }

    #[test]
    fn block_rules() {
        let clean = BlockSignals {
            sibling_busy: Some(0.0),
            irq_share: Some(0.001),
            ..Default::default()
        };
        assert!(block_reasons(&R, &clean).is_empty());
        let busy = BlockSignals {
            sibling_busy: Some(0.05),
            irq_share: Some(0.02),
            ..Default::default()
        };
        assert_eq!(
            block_reasons(&R, &busy),
            vec![Reason::SiblingBusy, Reason::IrqLoad]
        );
        assert!(block_reasons(&R, &BlockSignals::default()).is_empty());
        // Boundary is exclusive.
        let edge = BlockSignals {
            sibling_busy: Some(0.02),
            irq_share: Some(0.005),
            ..Default::default()
        };
        assert!(block_reasons(&R, &edge).is_empty());
    }

    #[test]
    fn drift_rules_compare_with_session_medians() {
        let s = BlockSignals {
            freq_ratio: Some(1.50),
            canary_ms: Some(104.0),
            ..Default::default()
        };
        assert!(drift_reasons(&R, &s, Some(1.52), Some(102.0)).is_empty());
        assert_eq!(
            drift_reasons(&R, &s, Some(1.60), Some(100.0)),
            vec![Reason::FrequencyDrift, Reason::CanaryDrift]
        );
        assert!(drift_reasons(&R, &s, None, None).is_empty());
    }

    #[test]
    fn session_validity_and_thread_flag() {
        assert!(!session_invalid(&R, 100, 30));
        assert!(session_invalid(&R, 100, 31));
        assert!(!session_invalid(&R, 0, 0));
        assert!(!not_single_thread(&R, 100.0, 100.0));
        assert!(not_single_thread(&R, 180.0, 100.0));
    }
}
