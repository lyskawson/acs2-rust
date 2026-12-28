use acs2_core::representation::population::Population;
use acs2_trajectory::DrawRoute;

use crate::acs2her::goal_rules::specifies_goal;

pub use crate::per_goal_reward::learning::AlpOutcomes;

pub const VALUES_ONLY_ARM: &str = "acs2tuher_random_goal_values_only";
pub const EPISODE_GOAL_ALP_ARM: &str = "acs2tuher_random_goal_episode_goal_alp";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TuCopyUpdate {
    #[default]
    Full,
    ValuesOnly,
    EpisodeGoalAlp,
}

impl TuCopyUpdate {
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::ValuesOnly => "values_only",
            Self::EpisodeGoalAlp => "episode_goal_alp",
        }
    }

    pub(super) fn arm(self) -> Option<&'static str> {
        match self {
            Self::Full => None,
            Self::ValuesOnly => Some(VALUES_ONLY_ARM),
            Self::EpisodeGoalAlp => Some(EPISODE_GOAL_ALP_ARM),
        }
    }

    pub(super) fn for_route<const G: usize>(self, realized: DrawRoute<G>) -> Self {
        match realized {
            DrawRoute::TrajectoryUtility(_) => self,
            DrawRoute::Original | DrawRoute::Hindsight => Self::Full,
        }
    }
}

pub(crate) enum CopyLearning {
    Full(AlpOutcomes),
    ValuesOnly { empty: bool },
    EpisodeGoalAlp(AlpOutcomes),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LearningSteps {
    pub full: u64,
    pub values_only: u64,
    pub values_only_empty_action_set: u64,
    pub episode_goal_alp: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlpByRoute {
    pub original: AlpOutcomes,
    pub hindsight: AlpOutcomes,
    pub trajectory_utility: AlpOutcomes,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PopulationCounts {
    pub classifiers: u64,
    pub numerosity: u64,
    pub goal_classifiers: u64,
    pub goal_numerosity: u64,
}

impl PopulationCounts {
    fn new<const S: usize, const M: usize>(population: &Population<M>) -> Self {
        let mut counts = Self::default();
        for classifier in population.classifiers() {
            counts.classifiers += 1;
            counts.numerosity += u64::from(classifier.num);
            if specifies_goal::<S, M>(classifier) {
                counts.goal_classifiers += 1;
                counts.goal_numerosity += u64::from(classifier.num);
            }
        }
        counts
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AlpDiagnostics {
    learning_steps: LearningSteps,
    alp: AlpByRoute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlpMeasurements {
    pub learning_steps: LearningSteps,
    pub alp: AlpByRoute,
    pub population: PopulationCounts,
}

impl AlpDiagnostics {
    pub(super) fn record<const G: usize>(&mut self, route: DrawRoute<G>, learning: CopyLearning) {
        let outcomes = match learning {
            CopyLearning::Full(outcomes) => {
                self.learning_steps.full += 1;
                outcomes
            }
            CopyLearning::EpisodeGoalAlp(outcomes) => {
                self.learning_steps.episode_goal_alp += 1;
                outcomes
            }
            CopyLearning::ValuesOnly { empty } => {
                self.learning_steps.values_only += 1;
                self.learning_steps.values_only_empty_action_set += u64::from(empty);
                return;
            }
        };
        let bucket = match route {
            DrawRoute::Original => &mut self.alp.original,
            DrawRoute::Hindsight => &mut self.alp.hindsight,
            DrawRoute::TrajectoryUtility(_) => &mut self.alp.trajectory_utility,
        };
        bucket.steps += outcomes.steps;
        bucket.expected += outcomes.expected;
        bucket.unexpected += outcomes.unexpected;
        bucket.children_inserted += outcomes.children_inserted;
        bucket.covering_inserted += outcomes.covering_inserted;
        bucket.numerosity_added_to_existing += outcomes.numerosity_added_to_existing;
        bucket.removed += outcomes.removed;
    }

    pub(super) fn measurements<const S: usize, const M: usize>(
        self,
        population: &Population<M>,
    ) -> AlpMeasurements {
        AlpMeasurements {
            learning_steps: self.learning_steps,
            alp: self.alp,
            population: PopulationCounts::new::<S, M>(population),
        }
    }
}
