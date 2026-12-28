use super::*;

pub(super) struct Driver {
    pub agent: Model,
    pub steps: u64,
}

impl GoalAgent<8, 2, 10> for Driver {
    fn name(&self) -> &'static str {
        match self.agent.arm() {
            Arm::Shared => "acs2",
            Arm::Goal => "acs2_per_goal_reward",
        }
    }
    fn train_episode<E: MeasuredEnvironment<8, 2, 10>>(&mut self, env: &mut E, time: u64) {
        self.agent.train_episode(env, time);
        self.steps = env.measured_steps();
    }
    fn declared_policy(&self) -> &'static str {
        "greedy_change_anticipating_population"
    }
    fn eval_action(&self, state: &State, rng: &mut dyn RandomSource) -> (usize, f64) {
        self.agent.greedy(state, rng)
    }
    fn first_decision(&self, head: usize, state: &State, action: usize) -> Option<Value> {
        assert_eq!(head, 0);
        let pop = self.agent.population();
        let g = Layout::split(state).1;
        Some(crate::first_decision::profile_with_rewards::<8, 2, 10>(
            pop,
            state,
            action,
            |i| match self.agent.arm() {
                Arm::Shared => pop.get(i).r,
                Arm::Goal => self.agent.goals().entry(i, &g).r,
            },
        ))
    }
    fn online_updates(&self) -> u64 {
        self.steps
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
        self.agent.population().len()
    }
    fn population_numerosity(&self) -> u32 {
        self.agent.population().numerosity()
    }
    fn population_logical_bytes(&self) -> usize {
        self.population_classifiers() * size_of::<Classifier<10>>()
            + if self.agent.arm() == Arm::Goal {
                self.agent.goals().logical_bytes()
            } else {
                0
            }
    }
    fn population_mark_entries(&self) -> usize {
        self.agent
            .population()
            .classifiers()
            .iter()
            .flat_map(|c| &c.mark.attributes)
            .map(|a| a.len())
            .sum()
    }
    fn knowledge(&self, t: &[Transition<10>]) -> Option<f64> {
        Some(anticipation_fraction(
            self.agent.population(),
            Preset::thesis().config(8).theta_r,
            t.iter().map(|x| Transition::new(x.p0, x.action, x.p1)),
        ))
    }
    fn replay_diagnostics(&self) -> Option<Value> {
        let r = self.agent.goals();
        (self.agent.arm()==Arm::Goal).then(||json!({"per_goal_rewards":{
            "goals":r.goals().len(),"existing_pairs":r.existing_pairs(),"updated_entries":r.updated_entries(),
            "reward_updates":{"original":r.updates().original,"relabeled":r.updates().relabeled}
        }}))
    }
    fn agent_parameters(&self) -> Value {
        let p = Preset::thesis();
        let mut v = json!({"replay":false,"replay_capacity":p.replay_capacity,"replay_warmup":p.replay_warmup,"replay_updates_per_step":p.replay_updates_per_step});
        if self.agent.arm() == Arm::Goal {
            v.as_object_mut().unwrap().extend(json!({"reward_values":"per_classifier_per_goal","reward_goal_count":self.agent.goals().goals().len(),
            "reward_initialization":"base_creation_values_alp_parent_inheritance","genetic_algorithm":false,"restore_supported":false}).as_object().unwrap().clone());
        }
        v
    }
}
