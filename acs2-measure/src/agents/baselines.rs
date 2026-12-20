use super::{
    anticipation_fraction, json, Classifier, EpisodeAdapter, GoalAgent, MeasuredEnvironment,
    Perception, Preset, RandomSource, Transition, Value,
};
use acs2_agents::{acs_svl, q_learning};
use acs2_core::representation::population::Population;

pub(crate) enum Baseline<const S: usize, const G: usize, const M: usize, R> {
    Table(q_learning::Agent<S, G, M, R>),
    List(acs_svl::Agent<M, R>),
}
impl<const S: usize, const G: usize, const M: usize, R: RandomSource> Baseline<S, G, M, R> {
    fn model(&self) -> Option<&Population<M>> {
        match self {
            Self::Table(_) => None,
            Self::List(a) => Some(a.population()),
        }
    }
    pub fn snapshot(&self) -> (String, String) {
        match self {
            Self::Table(a) => (String::new(), a.snapshot()),
            Self::List(a) => (format!("{:?}", a.population().classifiers()), a.snapshot()),
        }
    }
}
impl<const S: usize, const G: usize, const M: usize, R: RandomSource> GoalAgent<S, G, M>
    for Baseline<S, G, M, R>
{
    fn name(&self) -> &'static str {
        match self {
            Self::Table(a) => crate::runner::AgentKind::Table(a.parameters()).name(),
            Self::List(_) => "acs_svl",
        }
    }
    fn train_episode<E: MeasuredEnvironment<S, G, M>>(&mut self, env: &mut E, time: u64) {
        match self {
            Self::Table(a) => a.train_episode(&mut EpisodeAdapter::<_, M>(env)),
            Self::List(a) => a.train_episode(env, time),
        }
    }
    fn declared_policy(&self) -> &'static str {
        match self {
            Self::Table(_) => "greedy_q",
            Self::List(_) => "greedy_predicted_state_value",
        }
    }
    fn eval_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        match self {
            Self::Table(a) => a.greedy_action(state, rng),
            Self::List(a) => a.greedy_action(state, rng),
        }
    }
    fn online_updates(&self) -> u64 {
        match self {
            Self::Table(a) => a.updates(),
            Self::List(a) => a.updates(),
        }
    }
    fn value_store(&self) -> Option<Value> {
        let (stored, updated, bytes) = match self {
            Self::Table(a) => (a.stored(), a.updated(), a.logical_bytes()),
            Self::List(a) => (a.stored(), a.stored(), a.logical_bytes()),
        };
        Some(
            json!({"updates":self.online_updates(),"stored":stored,"ever_updated":updated,"logical_bytes":bytes}),
        )
    }
    fn replay_updates(&self) -> u64 {
        0
    }
    fn replay_samples(&self) -> usize {
        0
    }
    fn replay_logical_bytes(&self) -> usize {
        0
    }
    fn population_classifiers(&self) -> usize {
        self.model().map_or(0, Population::len)
    }
    fn population_numerosity(&self) -> u32 {
        self.model().map_or(0, Population::numerosity)
    }
    fn population_logical_bytes(&self) -> usize {
        self.population_classifiers() * size_of::<Classifier<M>>()
    }
    fn population_mark_entries(&self) -> usize {
        self.model().map_or(0, |p| {
            p.classifiers()
                .iter()
                .flat_map(|c| &c.mark.attributes)
                .map(|a| a.len())
                .sum()
        })
    }
    fn knowledge(&self, t: &[Transition<M>]) -> Option<f64> {
        self.model().map(|p| {
            anticipation_fraction(
                p,
                Preset::thesis().config(8).theta_r,
                t.iter().map(|x| Transition::new(x.p0, x.action, x.p1)),
            )
        })
    }
    fn agent_parameters(&self) -> Value {
        match self {
            Self::Table(a) => {
                json!({"replay":false,"genetic_algorithm":false,"alpha":a.parameters().alpha,"all_goals":a.parameters().all_goals})
            }
            Self::List(_) => {
                json!({"replay":false,"genetic_algorithm":false,"reward_values":"entered_perception","prediction":"max_quality_lowest_index"})
            }
        }
    }
}
