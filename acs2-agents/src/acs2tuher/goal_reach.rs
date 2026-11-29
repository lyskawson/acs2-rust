use std::collections::BTreeMap;

use acs2_core::ports::goal::Goal;
use acs2_trajectory::{DrawRoute, DrawnSample, GoalStrategy, StoredEpisode};

use super::{realized_route, ByRoute, UtilityConfiguration};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReachFilter {
    #[default]
    None,
    Unreached,
    Reached,
}

impl ReachFilter {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Unreached => "unreached",
            Self::Reached => "reached",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyFirstReach {
    pub lookahead: [u64; 5],
    pub unreached: u64,
}

impl CopyFirstReach {
    fn record(&mut self, lookahead: Option<usize>) {
        let bin = match lookahead {
            None => {
                self.unreached += 1;
                return;
            }
            Some(1) => 0,
            Some(2) => 1,
            Some(3..=4) => 2,
            Some(5..=8) => 3,
            Some(9..) => 4,
            Some(0) => unreachable!("a copy precedes the first reach of its goal"),
        };
        self.lookahead[bin] += 1;
    }
}

#[derive(Debug, PartialEq)]
pub struct GoalReachCounters<const G: usize> {
    pub(super) configuration: UtilityConfiguration,
    pub value_updates_per_goal: BTreeMap<Goal<G>, ByRoute>,
    pub reward_carrying_updates: ByRoute,
    pub realized_draws: ByRoute,
    pub tu_fallbacks: u64,
    pub forced_tu_fallbacks: u64,
    pub hindsight: CopyFirstReach,
    pub trajectory_utility: CopyFirstReach,
}

impl<const G: usize> GoalReachCounters<G> {
    pub(super) fn new(configuration: UtilityConfiguration, goals: &[Goal<G>]) -> Self {
        Self {
            configuration,
            value_updates_per_goal: goals
                .iter()
                .map(|&goal| (goal, ByRoute::default()))
                .collect(),
            reward_carrying_updates: ByRoute::default(),
            realized_draws: ByRoute::default(),
            tu_fallbacks: 0,
            forced_tu_fallbacks: 0,
            hindsight: CopyFirstReach::default(),
            trajectory_utility: CopyFirstReach::default(),
        }
    }

    pub fn reach_filter(&self) -> ReachFilter {
        self.configuration.reach_filter
    }

    pub fn tu_share(&self) -> f64 {
        self.configuration.tu_share
    }

    pub(super) fn record<const S: usize, const M: usize>(
        &mut self,
        episode: &StoredEpisode<S, G>,
        sample: &DrawnSample<G, M>,
        writes: u64,
        forced: bool,
    ) {
        let route = realized_route(sample);
        self.value_updates_per_goal
            .get_mut(&sample.goal)
            .expect("registered write goal")
            .record(route, writes);
        self.realized_draws.record(route, 1);
        let entered = episode.achieved(sample.transition) != &sample.goal
            && episode.achieved(sample.transition + 1) == &sample.goal;
        self.reward_carrying_updates
            .record(route, writes * u64::from(entered));
        let copies = match route {
            DrawRoute::Original => {
                let tu_fallback = sample.provenance.fallback
                    && sample.provenance.requested_strategy == GoalStrategy::TrajectoryUtility;
                debug_assert!(!forced || tu_fallback);
                self.tu_fallbacks += u64::from(tu_fallback);
                self.forced_tu_fallbacks += u64::from(forced);
                return;
            }
            DrawRoute::Hindsight => &mut self.hindsight,
            DrawRoute::TrajectoryUtility(_) => &mut self.trajectory_utility,
        };
        let lookahead = (1..=episode.len())
            .find(|&state| episode.achieved(state) == &sample.goal)
            .map(|state| {
                state
                    .checked_sub(sample.transition)
                    .expect("copy lies in its admissible prefix")
            });
        copies.record(lookahead);
    }
}
