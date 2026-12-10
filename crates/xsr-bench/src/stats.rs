//! Summary statistics.  Medians are true medians; tail percentiles are withheld when the sample
//! cannot support them; confidence intervals resample whole prompts, not single trials.

/// Median of an unsorted slice (mean of the two middle values for even `n`).
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    Some(quantile_sorted(&v, 0.5))
}

/// Linear-interpolation quantile of a sorted, non-empty slice (numpy's default method).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let q = q.clamp(0.0, 1.0);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Minimum sample sizes for tail percentiles.
pub const MIN_N_P05_P95: usize = 20;
pub const MIN_N_P99: usize = 200;

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub n_groups: usize,
    pub median: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    /// Present at `n >= 20`.
    pub p05: Option<f64>,
    pub p95: Option<f64>,
    /// Present at `n >= 200`.
    pub p99: Option<f64>,
    /// 95 % interval of the median from a prompt-level bootstrap (needs >= 2 prompts).
    pub median_ci95: Option<(f64, f64)>,
}

impl Summary {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "n": self.n, "n_prompts": self.n_groups,
            "median": self.median, "mean": self.mean, "min": self.min, "max": self.max,
            "p05": self.p05, "p95": self.p95, "p99": self.p99,
            "median_ci95": self.median_ci95.map(|(a, b)| vec![a, b]),
        })
    }
}

/// SplitMix64: tiny, deterministic, good enough for resampling indices.
#[derive(Debug, Clone)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform index in `0..n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}

pub const BOOTSTRAP_RESAMPLES: usize = 2000;
pub const BOOTSTRAP_SEED: u64 = 20_261_209;

/// Group `(prompt, value)` observations by prompt, preserving first-seen order.
fn group(obs: &[(usize, f64)]) -> Vec<Vec<f64>> {
    let mut keys: Vec<usize> = Vec::new();
    let mut groups: Vec<Vec<f64>> = Vec::new();
    for &(k, v) in obs {
        match keys.iter().position(|&x| x == k) {
            Some(i) => groups[i].push(v),
            None => {
                keys.push(k);
                groups.push(vec![v]);
            }
        }
    }
    groups
}

/// 95 % interval of `stat` under resampling of whole prompts with replacement.
pub fn bootstrap_ci_by_prompt(
    obs: &[(usize, f64)],
    stat: impl Fn(&[f64]) -> Option<f64>,
    seed: u64,
) -> Option<(f64, f64)> {
    let groups = group(obs);
    if groups.len() < 2 {
        return None;
    }
    let mut rng = SplitMix64(seed);
    let mut stats = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    let mut pool = Vec::with_capacity(obs.len() * 2);
    for _ in 0..BOOTSTRAP_RESAMPLES {
        pool.clear();
        for _ in 0..groups.len() {
            pool.extend_from_slice(&groups[rng.below(groups.len())]);
        }
        if let Some(s) = stat(&pool) {
            stats.push(s);
        }
    }
    if stats.is_empty() {
        return None;
    }
    stats.sort_by(f64::total_cmp);
    Some((
        quantile_sorted(&stats, 0.025),
        quantile_sorted(&stats, 0.975),
    ))
}

/// 95 % interval of a pooled ratio `sum(num) / sum(den)` under prompt-level resampling.
pub fn bootstrap_ratio_ci_by_prompt(obs: &[(usize, f64, f64)], seed: u64) -> Option<(f64, f64)> {
    let mut keys: Vec<usize> = Vec::new();
    let mut sums: Vec<(f64, f64)> = Vec::new();
    for &(k, num, den) in obs {
        match keys.iter().position(|&x| x == k) {
            Some(i) => {
                sums[i].0 += num;
                sums[i].1 += den;
            }
            None => {
                keys.push(k);
                sums.push((num, den));
            }
        }
    }
    if sums.len() < 2 {
        return None;
    }
    let mut rng = SplitMix64(seed);
    let mut stats = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    for _ in 0..BOOTSTRAP_RESAMPLES {
        let (mut n, mut d) = (0.0, 0.0);
        for _ in 0..sums.len() {
            let (a, b) = sums[rng.below(sums.len())];
            n += a;
            d += b;
        }
        if d > 0.0 {
            stats.push(n / d);
        }
    }
    if stats.is_empty() {
        return None;
    }
    stats.sort_by(f64::total_cmp);
    Some((
        quantile_sorted(&stats, 0.025),
        quantile_sorted(&stats, 0.975),
    ))
}

/// Summarise `(prompt, value)` observations.
pub fn summarize(obs: &[(usize, f64)]) -> Option<Summary> {
    if obs.is_empty() {
        return None;
    }
    let mut v: Vec<f64> = obs.iter().map(|&(_, x)| x).collect();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(Summary {
        n,
        n_groups: group(obs).len(),
        median: quantile_sorted(&v, 0.5),
        mean: v.iter().sum::<f64>() / n as f64,
        min: v[0],
        max: v[n - 1],
        p05: (n >= MIN_N_P05_P95).then(|| quantile_sorted(&v, 0.05)),
        p95: (n >= MIN_N_P05_P95).then(|| quantile_sorted(&v, 0.95)),
        p99: (n >= MIN_N_P99).then(|| quantile_sorted(&v, 0.99)),
        median_ci95: bootstrap_ci_by_prompt(obs, median, BOOTSTRAP_SEED),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn true_median_even_and_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        // The old `v[n/2]` shortcut returned 3.0 here.
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[7.0]), Some(7.0));
    }

    #[test]
    fn quantiles_interpolate_linearly() {
        let v: Vec<f64> = (0..=100).map(f64::from).collect();
        assert_eq!(quantile_sorted(&v, 0.05), 5.0);
        assert_eq!(quantile_sorted(&v, 0.99), 99.0);
        let w = [10.0, 20.0];
        assert_eq!(quantile_sorted(&w, 0.25), 12.5);
        assert_eq!(quantile_sorted(&w, 0.0), 10.0);
        assert_eq!(quantile_sorted(&w, 1.0), 20.0);
    }

    #[test]
    fn tail_percentiles_need_enough_trials() {
        let small: Vec<(usize, f64)> = (0..19).map(|i| (i % 5, i as f64)).collect();
        let s = summarize(&small).expect("summary");
        assert_eq!((s.p05, s.p95, s.p99), (None, None, None));
        let mid: Vec<(usize, f64)> = (0..60).map(|i| (i % 20, i as f64)).collect();
        let s = summarize(&mid).expect("summary");
        assert!(s.p05.is_some() && s.p95.is_some());
        assert_eq!(s.p99, None);
        let big: Vec<(usize, f64)> = (0..200).map(|i| (i % 20, i as f64)).collect();
        let s = summarize(&big).expect("summary");
        assert!(s.p99.is_some());
        assert_eq!(s.n_groups, 20);
    }

    #[test]
    fn bootstrap_is_deterministic_and_brackets_the_median() {
        let obs: Vec<(usize, f64)> = (0..200)
            .map(|i| (i % 20, 50.0 + (i % 20) as f64 + (i % 7) as f64 * 0.1))
            .collect();
        let a = bootstrap_ci_by_prompt(&obs, median, 1).expect("ci");
        let b = bootstrap_ci_by_prompt(&obs, median, 1).expect("ci");
        assert_eq!(a, b);
        let m = median(&obs.iter().map(|x| x.1).collect::<Vec<_>>()).expect("median");
        assert!(a.0 <= m && m <= a.1, "{a:?} vs {m}");
        assert!(a.1 - a.0 > 0.5, "prompt-level spread must show up: {a:?}");
    }

    #[test]
    fn bootstrap_resamples_prompts_not_trials() {
        // Two prompts, 100 identical trials each.  A trial-level bootstrap would give a
        // near-zero interval; a prompt-level one must span both prompts.
        let mut obs = Vec::new();
        for _ in 0..100 {
            obs.push((0usize, 10.0));
            obs.push((1usize, 20.0));
        }
        let ci = bootstrap_ci_by_prompt(&obs, median, 7).expect("ci");
        assert_eq!(ci, (10.0, 20.0));
        assert_eq!(bootstrap_ci_by_prompt(&obs[..1], median, 7), None);
    }

    #[test]
    fn ratio_bootstrap() {
        let obs: Vec<(usize, f64, f64)> = (0..40)
            .map(|i| (i % 10, 2.0 + (i % 10) as f64, 1.0))
            .collect();
        let ci = bootstrap_ratio_ci_by_prompt(&obs, 3).expect("ci");
        let pooled = obs.iter().map(|x| x.1).sum::<f64>() / obs.iter().map(|x| x.2).sum::<f64>();
        assert!(ci.0 < pooled && pooled < ci.1);
    }

    #[test]
    fn rng_index_stays_in_range() {
        let mut r = SplitMix64(9);
        for n in [1usize, 2, 3, 17, 1000] {
            for _ in 0..200 {
                assert!(r.below(n) < n);
            }
        }
    }
}
