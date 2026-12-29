//! Compile YAML into independent pawn-file jobs. A file pair shares one
//! codebook, so changing any of its ranks requires rebuilding that pair.
use super::{Family, Segment, build, codec, roots};
use crate::{
    config::{Plan, Slices},
    generate::{Target, cache::Cache},
};
use shakmaty::{Role::Queen, Square};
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
    layers: BTreeMap<Pair, usize>,
    distances: HashMap<Pair, bool>,
}
fn classes(plan: &Plan) -> io::Result<Vec<Class>> {
    let mut out = BTreeMap::new();
    let materials = Material::<4>::classes();
    for (name, class) in &plan.classes {
        if class.slices.is_empty() {
            continue;
        }
        let spec = &class.slices;
        let invalid =
            || io::Error::other(format!("invalid or duplicate slices for {name}: {spec:?}"));
        let m = *materials
            .iter()
            .find(|m| m.name() == *name)
            .ok_or_else(invalid)?;
        let family = Family::new(m).ok_or_else(invalid)?;
        let mut groups = BTreeMap::new();
        let mut layers = BTreeMap::new();
        for (&layer, spec) in &class.slices {
            let before = groups.len();
            let mut add = |key: &str, starts: &str, implicit: bool| -> io::Result<()> {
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
                if implicit && (positions.is_empty() || groups.contains_key(key)) {
                    return Ok(());
                }
                if starts != "all" {
                    positions.retain(|&[a, b]| {
                        let first = a.rank() as u8 + 1;
                        let second = b.rank() as u8 + 1;
                        if family.white_pawns == 1 && files[0] == files[1] && first >= second {
                            return false;
                        }
                        let second = if family.white_pawns == 1 {
                            9 - second
                        } else {
                            second
                        };
                        starts.split_whitespace().any(|pair| {
                            first >= pair.as_bytes()[0] - b'0'
                                && second >= pair.as_bytes()[1] - b'0'
                        })
                    });
                }
                layers.extend(positions.iter().map(|&p| (p, layer)));
                if positions.is_empty() || groups.insert(key.to_owned(), positions).is_some() {
                    return Err(invalid());
                }
                Ok(())
            };
            match spec {
                // Keep earlier file groups intact, including their rank
                // limits. No later layer may replace a shared codebook.
                Slices::All(s)
                    if (s == "all" && before == 0) || (s == "remaining_files" && before != 0) =>
                {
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
            if groups.len() == before {
                return Err(invalid());
            }
        }
        let mut distances = HashMap::new();
        if let Some(d) = &class.colors {
            if family.pawn_count() != 2 || family.mobile[1] != Some(shakmaty::Role::Bishop) {
                return Err(io::Error::other(format!(
                    "{name} requires a bishop as second mobile piece for targeted DTZ"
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
                    if layers.get(&pair).is_none_or(|&tier| Some(tier) > class.dtz)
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
                        layers,
                        distances,
                    },
                )
                .is_some()
        {
            return Err(invalid());
        }
    }
    Ok(out.into_values().collect())
}

impl Plan {
    /// Repacking can move whole file groups without solving any ranks.
    /// Check the union of all input layers before redistributing their bytes.
    pub fn slice_layers(&self, tb: &Tablebase) -> io::Result<BTreeMap<(usize, Pair), usize>> {
        let mut layers = BTreeMap::new();
        let mut distances = std::collections::BTreeSet::new();
        for c in classes(self)? {
            let key = c.m.key();
            layers.extend(c.layers.into_iter().map(|(p, tier)| ((key, p), tier)));
            distances.extend(c.distances.into_keys().map(|p| (key, p)));
        }
        if layers.is_empty() {
            return Ok(layers);
        }
        let mut count = 0;
        for stream in tb.streams() {
            for r in format::records(stream) {
                let r = r?;
                if r.key < format::first_key(4) || !matches!(r.kind, Kind::Slices | Kind::Distances)
                {
                    continue;
                }
                for (pair, _) in codec::segments(&stream[r.payload]) {
                    let key = (r.key, pair);
                    let found = if r.kind == Kind::Distances {
                        distances.remove(&key)
                    } else {
                        count += 1;
                        layers.contains_key(&key)
                    };
                    if !found {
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
        if count != layers.len() || !distances.is_empty() {
            return Err(io::Error::other(
                "missing configured placements, regenerate with --six",
            ));
        }
        Ok(layers)
    }
}

// Every four-pawn class here has at least one pawn of either color.
// Promoting the first and last pawn enumerates the two queen exits.
fn promotions(m: Material<4>) -> [usize; 2] {
    [0, 3].map(|i| {
        let mut p = m.pieces();
        p[i].role = Queen;
        Material::new(p).key()
    })
}

fn solve(
    tb: &Tablebase,
    classes: &[Class],
    jobs: usize,
    cache: &Cache,
) -> io::Result<Vec<Vec<Segment>>> {
    let mut deps = BTreeMap::<usize, blake3::Hasher>::new();
    let queen_keys: Vec<_> = classes
        .iter()
        .filter(|c| c.m.pawns() == 4)
        .flat_map(|c| promotions(c.m))
        .collect();
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.key < format::first_key(4) || queen_keys.contains(&r.key) {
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
        if c.m.pawns() == 4 {
            for key in promotions(c.m) {
                if let Some(hash) = deps.get(&key) {
                    version.update(hash.finalize().as_bytes());
                }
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
    let (ordinary, races): (Vec<_>, Vec<_>) = classes.into_iter().partition(|c| c.m.pawns() < 4);
    let mut write = |base: &Tablebase, batch: Vec<Class>| -> io::Result<Vec<u8>> {
        let mut queen = Vec::new();
        let layers = solve(base, &batch, jobs, cache)?;
        for (Class { m, .. }, segments) in batch.into_iter().zip(layers) {
            let n = segments.len();
            let section = encode(m, segments)?;
            bytes += section.len() as u64;
            // Each additional WDL layer needs its own header and directory.
            let extra = plan.classes[&m.name()].slices.len() - 1;
            if extra != 0 {
                bytes += (extra * encode(m, Vec::new())?.len()) as u64;
            }
            if bytes > limit {
                return Err(io::Error::other(format!(
                    "generated tiers exceed {limit} bytes. If reusing older files, rebuild with generate --six --fresh"
                )));
            }
            eprintln!("{}: {n} pawn placements, {} bytes", m.name(), section.len());
            out.append(&section)?;
            if m.pawns() == 3 && m.pieces()[3].role == Queen {
                queen.extend(section);
            }
        }
        Ok(queen)
    };
    let queen = write(tb, ordinary)?;
    if !races.is_empty() {
        // Only use freshly generated queen endings. An old six-piece class
        // in --base must never change the result of a clean generation.
        let mut records = Vec::new();
        for stream in tb.streams() {
            for r in format::records(stream) {
                let r = r?;
                if r.key < format::first_key(4) {
                    records.extend_from_slice(&stream[r.whole]);
                }
            }
        }
        records.extend(queen);
        write(&Tablebase::from_records(records)?, races)?;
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
            let plan:Plan=serde_yaml_ng::from_str(&format!("small: {{}}\nmedium: {{}}\nlarge:\n  classes:\n    KRPvKRP:\n      wdl: {{{files}}}")).unwrap();
            assert!(classes(&plan).is_err(), "{files}");
        }
    }

    #[test]
    fn split_groups_are_disjoint_and_distances_follow_wdl() {
        fn split(mid: &str, large: &str) -> io::Result<Class> {
            let plan: Plan = serde_yaml_ng::from_str(&format!(
                "small: {{}}
medium:
  classes:
    KRPvKBP: {{{mid}}}
large:
  classes:
    KRPvKBP: {{{large}}}"
            ))
            .unwrap();
            Ok(classes(&plan)?.remove(0))
        }
        let a = "wdl: {ab: all}";
        let b = "wdl: {ac: all}";
        let c = split(a, b).unwrap();
        assert_eq!(c.layers[&[Square::A2, Square::B7]], 1);
        assert_eq!(c.layers[&[Square::A2, Square::C7]], 2);
        assert!(split(a, a).is_err());
        assert!(split(a, "wdl: all").is_err());
        let rest = split(a, "wdl: remaining_files").unwrap();
        assert_eq!(rest.groups.len(), 32);
        assert_eq!(rest.layers[&[Square::A2, Square::B7]], 1);
        assert_eq!(rest.layers[&[Square::A2, Square::C7]], 2);
        assert!(split(a, "wdl: {ab: '33'}").is_err());
        assert!(split("wdl: {ab: all}, dtz: {dark: a2c7}", b).is_err());
        assert!(split(a, "wdl: {ac: all}, dtz: {dark: a2b7 a2c7}").is_ok());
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
                    if family.white_pawns == 3 {
                        // The third pawn can block an otherwise legal push.
                        for triple in super::super::thirds(family, p) {
                            let fixed = super::super::layout(family, triple);
                            for ([a, b, c], _) in super::super::children(fixed) {
                                if ![a, b, c]
                                    .iter()
                                    .any(|&s| shakmaty::Bitboard::BACKRANKS.contains(s))
                                {
                                    assert!(roots.contains(&[a, b]));
                                }
                            }
                        }
                        continue;
                    }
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
