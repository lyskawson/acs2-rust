pub const ADAPTIVE_ARM: &str = "acs2tuher_random_goal_adaptive";
pub const SCHEDULED_ARM: &str = "acs2tuher_random_goal_scheduled";

#[derive(Clone, Debug, PartialEq)]
pub enum SharePolicy {
    Adaptive,
    Scheduled(Vec<f64>),
    Constant(f64),
}

impl SharePolicy {
    pub fn arm(&self) -> Option<&'static str> {
        match self {
            Self::Adaptive => Some(ADAPTIVE_ARM),
            Self::Scheduled(_) => Some(SCHEDULED_ARM),
            Self::Constant(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawWeight {
    pub draws: u64,
    pub sum: f64,
    compensation: f64,
}

impl DrawWeight {
    fn add(&mut self, draws: u64, share: f64) {
        self.draws += draws;
        let value = draws as f64 * share - self.compensation;
        let next = self.sum + value;
        self.compensation = (next - self.sum) - value;
        self.sum = next;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShareMeasurements {
    pub episodes: u64,
    pub successes: u64,
    pub smoothed_success: f64,
    pub lambda: f64,
    pub cumulative: DrawWeight,
    pub nominal_intervals: Vec<DrawWeight>,
}

#[derive(Debug)]
pub(super) struct ShareControl {
    pub policy: SharePolicy,
    checkpoints: Vec<u64>,
    interval: usize,
    pub stats: ShareMeasurements,
}

impl ShareControl {
    pub fn new(policy: SharePolicy, checkpoints: &[u64]) -> Self {
        assert!(!checkpoints.is_empty() && checkpoints[0] > 0);
        assert!(checkpoints.windows(2).all(|pair| pair[0] < pair[1]));
        let lambda = match &policy {
            SharePolicy::Adaptive => 0.1,
            SharePolicy::Scheduled(shares) => {
                assert_eq!(shares.len(), checkpoints.len());
                assert!(shares.iter().all(|share| (0.1..=0.9).contains(share)));
                shares[0]
            }
            SharePolicy::Constant(share) => {
                assert!((0.0..=1.0).contains(share));
                *share
            }
        };
        Self {
            policy,
            checkpoints: checkpoints.to_vec(),
            interval: 0,
            stats: ShareMeasurements {
                episodes: 0,
                successes: 0,
                smoothed_success: 0.0,
                lambda,
                cumulative: DrawWeight::default(),
                nominal_intervals: vec![DrawWeight::default(); checkpoints.len()],
            },
        }
    }

    pub fn episode(&mut self, steps: u64, reached: bool) {
        self.stats.episodes += 1;
        self.stats.successes += u64::from(reached);
        self.stats.smoothed_success =
            0.99 * self.stats.smoothed_success + 0.01 * f64::from(u8::from(reached));
        self.interval = self.checkpoints.partition_point(|&point| point < steps);
        self.stats.lambda = match &self.policy {
            SharePolicy::Adaptive => self.stats.smoothed_success.clamp(0.1, 0.9),
            SharePolicy::Scheduled(shares) => shares[self.interval.min(shares.len() - 1)],
            SharePolicy::Constant(share) => *share,
        };
    }

    pub fn draws(&mut self, draws: usize) {
        let draws = draws as u64;
        self.stats.cumulative.add(draws, self.stats.lambda);
        if let Some(interval) = self.stats.nominal_intervals.get_mut(self.interval) {
            interval.add(draws, self.stats.lambda);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_share_uses_the_current_outcome_before_weighting_draws() {
        let mut control = ShareControl::new(SharePolicy::Adaptive, &[1_000]);
        let sequence = [false; 3]
            .into_iter()
            .chain([true; 300])
            .chain([false; 300]);
        let mut success = 0;
        let mut draws = 0;
        let mut sum = 0.0;
        let decay = |count| (0..count).fold(1.0, |value, _| 0.99 * value);
        for (index, reached) in sequence.enumerate() {
            let episodes = (index + 1) as u64;
            success += u64::from(reached);
            let expected = if episodes <= 303 {
                1.0 - decay(success)
            } else {
                (1.0 - decay(300)) * decay(episodes - 303)
            };
            control.episode(episodes, reached);
            assert_eq!(control.stats.episodes, episodes);
            assert_eq!(control.stats.successes, success);
            assert!((control.stats.smoothed_success - expected).abs() < 1e-14);
            let lambda = expected.clamp(0.1, 0.9);
            assert!((control.stats.lambda - lambda).abs() < 1e-14);
            if index >= 3 {
                let size = index % 4 + 1;
                draws += size as u64;
                sum += size as f64 * lambda;
                control.draws(size);
            }
            assert_eq!(control.stats.cumulative.draws, draws);
            assert!((control.stats.cumulative.sum - sum).abs() < 1e-10);
        }
        assert_eq!(control.stats.lambda, 0.1);
    }

    #[test]
    fn schedule_is_independent_of_outcomes_and_uses_inclusive_nominal_endpoints() {
        let mut reaches = ShareControl::new(SharePolicy::Scheduled(vec![0.2, 0.7]), &[10, 20]);
        let mut caps = ShareControl::new(SharePolicy::Scheduled(vec![0.2, 0.7]), &[10, 20]);
        for (steps, expected) in [(7, 0.2), (10, 0.2), (11, 0.7), (20, 0.7), (22, 0.7)] {
            reaches.episode(steps, true);
            caps.episode(steps, false);
            reaches.draws(steps as usize);
            caps.draws(steps as usize);
            assert_eq!(reaches.stats.lambda, expected);
            assert_eq!(caps.stats.lambda, expected);
            assert_ne!(reaches.stats.smoothed_success, caps.stats.smoothed_success);
        }
        let stats = reaches.stats;
        assert_eq!(stats.nominal_intervals, caps.stats.nominal_intervals);
        assert_eq!(stats.nominal_intervals[0].draws, 17);
        assert_eq!(stats.nominal_intervals[1].draws, 31);
        assert_eq!(stats.cumulative.draws, 70);
    }
}
