use std::collections::BTreeSet;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::{Command, Stdio};

type Bytes<R> = std::io::Bytes<BufReader<R>>;

fn number<R: Read>(bytes: &mut Bytes<R>) -> u64 {
    let mut x = 0;
    for shift in (0..64).step_by(7) {
        let byte = bytes.next().unwrap().unwrap();
        x |= ((byte & 127) as u64) << shift;
        if byte < 128 {
            return x;
        }
    }
    panic!("long varint")
}

fn event<R: Read>(bytes: &mut Bytes<R>) -> Option<(usize, u64, u64, [u64; 5])> {
    let tag = bytes.next()?.unwrap() as usize;
    let t = number(bytes);
    let id = number(bytes);
    let count = match tag {
        0..=3 => 5,
        4..=7 | 9 | 10 | 12 => 1,
        11 => 2,
        13 => 0,
        _ => panic!("unknown lineage event {tag}"),
    };
    let mut data = [0; 5];
    for x in &mut data[..count] {
        *x = number(bytes)
    }
    Some((tag, t, id, data))
}

fn ancestors(roots: &[u64], parents: &[[u64; 2]]) -> BTreeSet<u64> {
    let mut stack = roots.to_vec();
    let mut wanted = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if id != 0 && wanted.insert(id) {
            stack.extend(parents[id as usize])
        }
    }
    wanted
}

fn trace<R: Read>(bytes: &mut Bytes<R>, wanted: &BTreeSet<u64>, mut out: impl Write) -> [u64; 14] {
    let mut family = BTreeSet::new();
    let mut counts = [0; 14];
    let mut issued = 0;
    let mut pending = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut last = 0;
    while let Some((tag, t, id, data)) = event(bytes) {
        assert!(t >= last && id > 0);
        last = t;
        counts[tag] += 1;
        if tag < 4 {
            issued += 1;
            assert_eq!(id, issued);
            assert!(data[0] < id && data[1] < id);
            if tag != 0 {
                assert!(data[0] > 0)
            }
            assert!(pending.insert(id));
            if wanted.contains(&id) || wanted.contains(&data[0]) || wanted.contains(&data[1]) {
                family.insert(id);
            }
        }
        let absorption = matches!(tag, 4 | 5 | 10);
        if absorption {
            assert!(live.contains(&data[0]) || pending.contains(&data[0]))
        }
        if family.contains(&id) || (absorption && wanted.contains(&data[0])) {
            writeln!(
                out,
                "{tag},{t},{id},{},{},{},{},{}",
                data[0], data[1], data[2], data[3], data[4]
            )
            .unwrap();
        }
        match tag {
            13 => {
                assert!(pending.remove(&id) && live.insert(id))
            }
            4 | 5 | 9 | 10 => {
                assert!(pending.remove(&id));
                family.remove(&id);
            }
            6 | 7 => {
                assert!(live.remove(&id));
                family.remove(&id);
            }
            11 | 12 => assert!(live.contains(&id)),
            _ => (),
        }
    }
    assert!(pending.is_empty());
    assert_eq!(live.len() as u64, counts[13] - counts[6] - counts[7]);
    counts
}

fn turnover<R: Read>(bytes: &mut Bytes<R>, points: &[u64]) {
    let mut previous = 0;
    for &end in points {
        assert!(end > previous);
        let mut counts = [0u64; 11];
        let mut applications = [0u64; 2];
        for _ in previous..end {
            let trial: [u64; 11] = std::array::from_fn(|_| number(bytes));
            for (c, n) in counts.iter_mut().zip(trial) {
                *c += n
            }
            let mut deaths = [0u64; 2];
            for _ in 0..trial[6] + trial[7] {
                let x = number(bytes);
                let j = (x & 1) as usize;
                applications[j] += x / 2;
                deaths[j] += 1;
            }
            assert_eq!(deaths, trial[6..8]);
        }
        println!("[{end},{counts:?},{applications:?}]");
        previous = end;
    }
    assert!(bytes.next().is_none());
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let open = || {
        let mut child = Command::new("zstd")
            .args(["-qdc", &path])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let data = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap()).bytes();
        (child, data)
    };
    let (mut child, mut bytes) = open();
    if let Some(grid) = std::env::args().nth(2) {
        let points: Vec<u64> = grid.split(',').map(|x| x.parse().unwrap()).collect();
        turnover(&mut bytes, &points);
        assert!(child.wait().unwrap().success());
        return;
    }
    let mut roots = vec![];
    let mut parents = vec![[0, 0]];
    while let Some((tag, _, id, data)) = event(&mut bytes) {
        if tag < 4 {
            assert_eq!(parents.len() as u64, id);
            parents.push([data[0], data[1]]);
        }
        if tag == 12 {
            roots.push(id)
        }
        if roots.len() == 50 {
            break;
        }
    }
    assert_eq!(roots.len(), 50);
    drop(bytes);
    child.wait().unwrap();
    let wanted = ancestors(&roots, &parents);
    drop(parents);
    let (mut child, mut bytes) = open();
    let mut writer = BufWriter::new(std::io::stdout().lock());
    writeln!(writer, "event,t,id,p1,p2,pre,mutated,post").unwrap();
    let counts = trace(&mut bytes, &wanted, &mut writer);
    assert!(child.wait().unwrap().success());
    writer.flush().unwrap();
    eprintln!("{counts:?}");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_parents_absorbed_and_siblings() {
        let parents = [[0, 0], [0, 0], [0, 0], [1, 0], [1, 2], [2, 0], [0, 0]];
        let wanted = ancestors(&[4], &parents);
        assert_eq!(wanted, BTreeSet::from([1, 2, 4]));
        let mut raw = vec![];
        for (i, p) in parents.iter().enumerate().skip(1) {
            let j = i as u8;
            raw.extend([
                if p[0] == 0 { 0 } else { 3 },
                j,
                j,
                p[0] as u8,
                p[1] as u8,
                0,
                0,
                1,
            ]);
            if i == 3 {
                raw.extend([4, j, j, 1])
            } else {
                raw.extend([13, j, j])
            }
        }
        raw.extend([7, 7, 5, 129, 1]);
        let mut out = vec![];
        let counts = trace(&mut BufReader::new(&raw[..]).bytes(), &wanted, &mut out);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("4,3,3,1,") && text.contains("7,7,5,129,") && !text.contains("0,6,6,")
        );
        assert_eq!(counts[13], 5);
    }
}
