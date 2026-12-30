use super::*;
use acs2_core::learning::alp::{add_classifier, cover, expected_case, unexpected_case};
use acs2_core::representation::population::remap_after_removal;

impl<R: RandomSource> Agent<R> {
    fn inherit(&mut self, parent: Option<usize>) {
        let (values, extra) = match parent {
            Some(i) => {
                let mut values = self.goals.entries[i].clone();
                for entry in &mut values {
                    entry.updated = false;
                }
                (values, self.extra[i].clone())
            }
            None => (
                self.goals.start_values(0., self.config.initial_ir),
                Extra::default(),
            ),
        };
        self.goals.entries.push(values);
        self.extra.push(extra);
        if let Some(values) = &mut self.observation {
            values.insert(parent);
        }
    }

    pub(super) fn alp(&mut self, s: &Step, set: &mut Vec<usize>, time: u64) {
        let mut children = Vec::new();
        let mut parents = Vec::new();
        let mut removed = Vec::new();
        let mut any_expected = false;
        for &i in set.iter() {
            let c = self.population.get_mut(i);
            c.increase_experience();
            c.update_application_average(time, self.config.beta);
            let child = if c.does_anticipate_correctly(&s.state, &s.next_state) {
                any_expected = true;
                expected_case(c, &s.state, time, &self.config, &mut self.rng)
            } else {
                let child = unexpected_case(c, &s.state, &s.next_state, time, &self.config);
                if c.is_inadequate(self.config.theta_i) {
                    removed.push(i);
                }
                child
            };
            if let Some(mut child) = child {
                child.tga = time;
                add_classifier(
                    child,
                    &mut self.population,
                    set,
                    &mut children,
                    &self.config,
                );
                if children.len() > parents.len() {
                    parents.push(Some(i));
                }
            }
        }
        if !any_expected {
            let c = cover(&s.state, s.action, &s.next_state, time, &self.config);
            add_classifier(c, &mut self.population, set, &mut children, &self.config);
            if children.len() > parents.len() {
                parents.push(None);
            }
        }
        assert_eq!(children.len(), parents.len());
        for (child, parent) in children.into_iter().zip(parents) {
            self.inherit(parent);
            set.push(self.population.insert(child));
        }
        if !removed.is_empty() {
            removed.sort_unstable();
            remap_after_removal(set, &removed);
            self.population.remove_many(&removed);
            for &i in removed.iter().rev() {
                self.extra.remove(i);
                self.goals.entries.remove(i);
                if let Some(values) = &mut self.observation {
                    values.remove(i);
                }
            }
        }
        assert_eq!(self.extra.len(), self.population.len());
        assert_eq!(self.goals.entries.len(), self.population.len());
    }
}
