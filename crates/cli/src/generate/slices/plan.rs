//! Compile YAML into independent pawn-file jobs. A file pair shares one
//! codebook, so changing any of its ranks requires rebuilding that pair.
use super::{Family, Segment, build, codec, roots};
use crate::{
    config::{Plan, Slices},
    generate::{Target, cache::Cache},
};
use shakmaty::Square;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io,
    sync::Mutex,
};
use tablebase_probe::{
    Tablebase,
    format::{self, Kind},
    material::Material,
};

type Pair = [Square; 2];
struct Class {
    m: Material<4>,
    family: Family,
    groups: BTreeMap<String, Vec<Pair>>,
    distances: HashMap<Pair, bool>,
}
fn classes(plan: &Plan) -> io::Result<Vec<Class>> {
    let mut out = BTreeMap::new();
    let materials = Material::<4>::classes();
    for tier in plan.tiers() {
        for name in tier.slice_dtz.keys() {
            if !tier.slices.contains_key(name) {
                return Err(io::Error::other(format!(
                    "slice_dtz requires slices for {name} in the same tier"
                )));
            }
        }
        for (name, spec) in &tier.slices {
            let invalid =
                || io::Error::other(format!("invalid or duplicate slices for {name}: {spec:?}"));
            let m = *materials
                .iter()
                .find(|m| m.name() == *name)
                .ok_or_else(invalid)?;
            let family = Family::new(m).ok_or_else(invalid)?;
            let mut groups = BTreeMap::new();
            let mut add = |key: &str, starts: &str, all: bool| -> io::Result<()> {
                let valid = |s: &str, range: std::ops::RangeInclusive<u8>| {
                    s.len() == 2 && s.bytes().all(|v| range.contains(&v))
                };
                if !valid(key, b'a'..=b'h')
                    || (starts != "all"
                        && !starts.split_whitespace().all(|s| valid(s, b'2'..=b'7')))
                {
                    return Err(invalid());
                }
                let files = [key.as_bytes()[0], key.as_bytes()[1]].map(|c| (c - b'a') as usize);
                let mut positions = roots(family, files);
                if all && positions.is_empty() {
                    return Ok(());
                }
                if starts != "all" {
                    positions.retain(|&[a, b]| {
                        let first = a.rank() as u8 + 1;
                        let second = b.rank() as u8 + 1;
                        if family.opposed && files[0] == files[1] && first >= second {
                            return false;
                        }
                        let second = if family.opposed { 9 - second } else { second };
                        starts.split_whitespace().any(|pair| {
                            first >= pair.as_bytes()[0] - b'0'
                                && second >= pair.as_bytes()[1] - b'0'
                        })
                    });
                }
                if positions.is_empty() || groups.insert(key.to_owned(), positions).is_some() {
                    return Err(invalid());
                }
                Ok(())
            };
            match spec {
                Slices::All(s) if s == "all" => {
                    for a in 'a'..='h' {
                        for b in 'a'..='h' {
                            add(&format!("{a}{b}"), "all", true)?
                        }
                    }
                }
                Slices::Files(spec) => {
                    for (keys, starts) in spec {
                        if keys.trim().is_empty() {
                            return Err(invalid());
                        }
                        for k in keys.split_whitespace() {
                            add(k, starts, false)?
                        }
                    }
                }
                _ => return Err(invalid()),
            }
            let mut distances = HashMap::new();
            if let Some(d) = tier.slice_dtz.get(name) {
                if family.mobile[1] != shakmaty::Role::Bishop {
                    return Err(io::Error::other(format!(
                        "{name} requires a bishop as second mobile piece for slice_dtz"
                    )));
                }

                for (dark, keys) in [(true, &d.dark), (false, &d.light)] {
                    for k in keys.split_whitespace() {
                        if k.len() != 4 || !k.is_ascii() {
                            return Err(invalid());
                        }
                        let pair = [
                            k[..2].parse().map_err(|_| invalid())?,
                            k[2..].parse().map_err(|_| invalid())?,
                        ];
                        if !groups.values().any(|g| g.contains(&pair))
                            || distances.insert(pair, dark).is_some()
                        {
                            return Err(invalid());
                        }
                    }
                }
            }
            if groups.is_empty()
                || out
                    .insert(
                        m.key(),
                        Class {
                            m,
                            family,
                            groups,
                            distances,
                        },
                    )
                    .is_some()
            {
                return Err(invalid());
            }
        }
    }
    Ok(out.into_values().collect())
}

impl Plan {
    /// Repacking can move existing records but cannot solve additional ranks.
    /// A placement-only plan without slice specifications keeps all slices.
    pub fn check_slices(&self, tb: &Tablebase) -> io::Result<()> {
        use std::collections::BTreeSet;
        let mut expected = BTreeMap::new();
        for c in classes(self)? {
            expected.insert(
                (c.m.key(), false),
                c.groups.into_values().flatten().collect::<BTreeSet<_>>(),
            );
            if !c.distances.is_empty() {
                expected.insert((c.m.key(), true), c.distances.into_keys().collect());
            }
        }
        if expected.is_empty() {
            return Ok(());
        }
        for stream in tb.streams() {
            for r in format::records(stream) {
                let r = r?;
                if r.key >= format::first_key(4) && matches!(r.kind, Kind::Slices | Kind::Distances)
                {
                    let positions = codec::segments(&stream[r.payload])
                        .map(|(p, _)| p)
                        .collect();
                    if expected.remove(&(r.key, r.kind == Kind::Distances)) != Some(positions) {
                        return Err(io::Error::other(format!(
                            "{} placements differ from config, regenerate with --six",
                            tablebase_probe::material_name(&tablebase_probe::sparse::pieces(
                                r.key
                            )?)
                        )));
                    }
                }
            }
        }
        if !expected.is_empty() {
            return Err(io::Error::other(
                "missing configured placements, regenerate with --six",
            ));
        }
        Ok(())
    }
}

fn solve(
    tb: &Tablebase,
    classes: &[Class],
    jobs: usize,
    cache: &Cache,
) -> io::Result<Vec<Vec<Segment>>> {
    let mut deps = BTreeMap::<usize, blake3::Hasher>::new();
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.key < format::first_key(4) {
                deps.entry(r.key).or_default().update(&stream[r.whole]);
            }
        }
    }
    let mut work = Vec::new();
    for (i, c) in classes.iter().enumerate() {
        let t = Target::Quad(c.m);
        t.check_deps(tb)?;
        let mut order = Vec::new();
        t.plan(&mut order);
        let mut version = blake3::Hasher::new();
        version.update(c.m.name().as_bytes());
        for dep in order {
            if let Some(hash) = deps.get(&dep.key()) {
                version.update(hash.finalize().as_bytes());
            }
        }
        for (files, positions) in &c.groups {
            let mut h = version.clone();
            for p in positions {
                h.update(&[
                    p[0] as u8,
                    p[1] as u8,
                    c.distances.get(p).map_or(2, |&d| d as u8),
                ]);
            }
            work.push((
                i,
                format!("{}-{files}", c.m.name()),
                positions,
                h.finalize(),
            ));
        }
    }
    work.sort_by_key(|(_, _, p, _)| p.len());
    let workers = jobs.min(work.len());
    let queue = Mutex::new(work);
    let output: Vec<_> = classes.iter().map(|_| Mutex::new(Vec::new())).collect();
    let worker = || -> io::Result<()> {
        loop {
            let Some((i, label, positions, key)) = queue.lock().unwrap().pop() else {
                return Ok(());
            };
            let c = &classes[i];
            let data = cache.get(&label, key, || {
                encode(c.m, build(tb, c.family, positions, &c.distances)?)
            })?;
            let mut segments = BTreeMap::new();
            for r in format::records(&data) {
                let r = r?;
                for (pawns, bytes) in codec::segments(&data[r.payload]) {
                    let s = segments.entry(pawns).or_insert_with(|| Segment {
                        pawns,
                        wdl: Vec::new(),
                        dtz: None,
                    });
                    if r.kind == Kind::Slices {
                        s.wdl = bytes.to_vec()
                    } else {
                        s.dtz = Some(bytes.to_vec())
                    }
                }
            }
            output[i].lock().unwrap().extend(segments.into_values());
        }
    };
    std::thread::scope(|scope| -> io::Result<()> {
        let tasks: Vec<_> = (0..workers).map(|_| scope.spawn(worker)).collect();
        for t in tasks {
            t.join().unwrap()?;
        }
        Ok(())
    })?;
    Ok(output
        .into_iter()
        .map(|o| o.into_inner().unwrap())
        .collect())
}
fn encode(m: Material<4>, segments: Vec<Segment>) -> io::Result<Vec<u8>> {
    let mut dtz = Vec::new();
    let mut wdl = Vec::new();
    for segment in segments {
        wdl.push((segment.pawns, segment.wdl));
        if let Some(data) = segment.dtz {
            dtz.push((segment.pawns, data));
        }
    }
    let mut records = format::record(m.key(), Kind::Slices, &super::codec::pack(wdl)?);
    if !dtz.is_empty() {
        records.extend(format::record(
            m.key(),
            Kind::Distances,
            &super::codec::pack(dtz)?,
        ));
    }
    Ok(records)
}

pub(crate) fn record(m: Material<4>, tb: &Tablebase) -> io::Result<Vec<u8>> {
    let plan = Plan::workspace()?;
    let c = classes(&plan)?
        .into_iter()
        .find(|c| c.m == m)
        .ok_or_else(|| io::Error::other("no slices configured"))?;
    let mut segments = Vec::new();
    for positions in c.groups.values() {
        segments.extend(build(tb, c.family, positions, &c.distances)?)
    }
    encode(m, segments)
}

pub(in crate::generate) fn append(
    tb: &Tablebase,
    plan: &Plan,
    cache: &Cache,
    jobs: usize,
    out: &mut format::Writer<File>,
    mut bytes: u64,
) -> io::Result<()> {
    let limit = format::LIMIT;
    let classes = classes(plan)?;
    eprintln!(
        "Solving {} partial six-piece classes using {jobs} jobs",
        classes.len()
    );
    let layers = solve(tb, &classes, jobs, cache)?;
    for (Class { m, .. }, segments) in classes.into_iter().zip(layers) {
        let n = segments.len();
        let section = encode(m, segments)?;
        bytes += section.len() as u64;
        if bytes > limit {
            return Err(io::Error::other(format!(
                "generated tiers exceed {limit} bytes. If reusing older files, rebuild with generate --six --fresh"
            )));
        }
        eprintln!("{}: {n} pawn placements, {} bytes", m.name(), section.len());
        out.append(&section)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_malformed_overlapping_or_noncanonical_groups() {
        for files in [
            "a: '22'",
            "ab: '12'",
            "hh: '22'",
            "aa: '77'",
            "aa: '22', 'aa bb': '32'",
        ] {
            let plan:Plan=serde_yaml_ng::from_str(&format!("move_dependencies_forward: true\nsmall: {{}}\nmedium: {{}}\nlarge: {{slices: {{KRPvKRP: {{{files}}}}}}}")).unwrap();
            assert!(classes(&plan).is_err(), "{files}");
        }
    }

    #[test]
    fn configured_pairs_are_unique_and_canonical() {
        let plan = Plan::workspace().unwrap();
        let classes = classes(&plan).unwrap();
        let mut count = 0;
        for c in classes {
            let family = c.family;
            for roots in c.groups.values() {
                count += roots.len();
                for &p in roots {
                    assert_eq!(p, family.canonical(p).0);
                    for (child, _) in super::super::children(super::super::layout(family, p)) {
                        if !child
                            .iter()
                            .any(|s| shakmaty::Bitboard::BACKRANKS.contains(*s))
                        {
                            assert!(roots.contains(&family.canonical(child).0));
                        }
                    }
                }
            }
        }
        assert!(count > 0);
    }
}
