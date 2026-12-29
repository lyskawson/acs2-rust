use super::storage::Rule;

pub fn right<const W: usize>(r: &mut Rule<W>, beta: f64) -> bool {
    r.q += beta * (1. - r.q);
    r.wrong >= 4
}

pub fn wrong<const W: usize>(r: &mut Rule<W>) -> bool {
    r.wrong += 1;
    r.wrong >= 4
}
