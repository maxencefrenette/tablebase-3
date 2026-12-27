//! Six-piece space allocation by material, pawn files and advancement.
//! Every retained region is closed under quiet moves and pawn pushes up
//! to promotion. Captures use the usual dependencies in Target.
use super::{Family, Segment, build, roots};
use crate::generate::Target;
use std::{fs::File, io, path::Path, sync::Mutex};
use tablebase_probe::{
    Tablebase,
    format::{self, Kind},
    material::Material,
};

// The number is the minimum sum of ranks from each pawn's perspective.
// Four includes both pawns on their starting rank. On a shared file
// with opposing pawns, keep only positions where they face each other.
// File pairs are canonical under reflection and, when valid, color swap.
const SELECTION: &[(&str, &[(&str, u8)])] = &[
    (
        "KQPPvKQ",
        &[
            ("ab ac ag bc", 4),
            ("af ah bd bg cc cf", 6),
            ("ae be bf", 7),
            ("cd", 9),
        ],
    ),
    (
        "KRPPvKR",
        &[
            ("ab bc", 4),
            ("ac ag ah bb bf bg", 6),
            ("af cc cd", 7),
            ("ad bd cf", 8),
            ("ae be de", 9),
        ],
    ),
    ("KRPvKRP", &[("aa bb cc dd", 4), ("ag ah", 7)]),
    ("KRPvKBP", &[("aa ab ba bb cc dd", 4)]),
    ("KQPvKQP", &[("aa bb", 7)]),
    ("KBPvKBP", &[("aa bb cc dd", 4)]),
    ("KNPvKNP", &[("aa bb cc dd", 4)]),
    ("KQPvKRP", &[("aa", 4), ("bb", 6)]),
];

fn files(m: Material<4>) -> Option<&'static [(&'static str, u8)]> {
    let name = m.name();
    SELECTION
        .iter()
        .find_map(|&(class, pairs)| (name == class).then_some(pairs))
}

pub(crate) fn selected(m: Material<4>) -> bool {
    files(m).is_some()
}

fn groups(
    m: Material<4>,
) -> io::Result<impl Iterator<Item = (Family, Vec<[shakmaty::Square; 2]>)>> {
    let choices = files(m).ok_or_else(|| io::Error::other("unsupported six-piece material"))?;
    let family = Family::new(m)
        .ok_or_else(|| io::Error::other("expected two pawns and two mobile pieces"))?;
    Ok(choices.iter().flat_map(move |&(pairs, minimum)| {
        pairs.split_ascii_whitespace().map(move |name| {
            let files = [name.as_bytes()[0], name.as_bytes()[1]].map(|f| (f - b'a') as usize);
            let mut positions = roots(family, files);
            positions.retain(|&[a, b]| {
                let first = a.rank() as u8 + 1;
                let second = b.rank() as u8 + 1;
                if family.opposed {
                    (files[0] != files[1] || first < second) && first + 9 - second >= minimum
                } else {
                    first + second >= minimum
                }
            });
            (family, positions)
        })
    }))
}

// Distribute independent file pairs across workers, starting with large
// groups. pack() sorts the resulting segments, so scheduling never changes
// the archive. A targeted rebuild runs the same code with a single class.
fn solve(tb: &Tablebase, classes: &[Material<4>], jobs: usize) -> io::Result<Vec<Vec<Segment>>> {
    let mut work = Vec::new();
    for (i, &m) in classes.iter().enumerate() {
        Target::Quad(m).check_deps(tb)?;
        for (family, positions) in groups(m)? {
            work.push((i, family, positions));
        }
    }
    work.sort_by_key(|(_, _, p)| p.len());
    let workers = jobs.min(work.len());
    let queue = Mutex::new(work);
    let output: Vec<_> = classes.iter().map(|_| Mutex::new(Vec::new())).collect();
    let worker = || -> io::Result<()> {
        loop {
            let Some((i, family, positions)) = queue.lock().unwrap().pop() else {
                return Ok(());
            };
            let segments = build(tb, family, &positions)?;
            output[i].lock().unwrap().extend(segments);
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
    encode(m, solve(tb, &[m], 1)?.pop().unwrap())
}

/// Replace the optional six-piece layer, preserving the smaller records.
/// Existing five-piece probes provide the capture oracle for all slices.
pub fn generate_six(base: &Path, path: &Path, jobs: usize, limit: u64) -> io::Result<()> {
    if jobs == 0 {
        return Err(io::Error::other("jobs must be positive"));
    }
    let tb = Tablebase::load(base)?;
    let mut out = format::Writer::new(File::create_new(path)?)?;
    let mut bytes = format::OVERHEAD as u64;
    let mut partial = Vec::new();
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.kind == Kind::Slices {
                partial.push(r.key);
            } else if !partial.contains(&r.key) {
                bytes += r.whole.len() as u64;
                out.append(&stream[r.whole])?;
            }
        }
    }
    let classes: Vec<_> = Material::<4>::classes()
        .into_iter()
        .filter(|&m| selected(m))
        .collect();
    eprintln!(
        "Solving {} partial six-piece classes using {jobs} jobs",
        classes.len()
    );
    let layers = solve(&tb, &classes, jobs)?;
    for (m, segments) in classes.into_iter().zip(layers) {
        let n = segments.len();
        let section = encode(m, segments)?;
        bytes += section.len() as u64;
        if bytes >= limit {
            return Err(io::Error::other(
                "generated tables would reach 1 GB. If reusing older files, rebuild with generate --six --fresh",
            ));
        }
        eprintln!("{}: {n} pawn placements, {} bytes", m.name(), section.len());
        out.append(&section)?;
    }
    out.finish()?;
    drop(tb);
    Tablebase::load(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configured_pairs_are_unique_and_canonical() {
        let mut seen = std::collections::HashSet::new();
        for m in Material::<4>::classes()
            .into_iter()
            .filter(|&m| selected(m))
        {
            assert!(seen.insert(m.name()));
            let mut pairs = std::collections::HashSet::new();
            for (family, roots) in groups(m).unwrap() {
                assert!(!roots.is_empty());
                assert!(pairs.insert(roots[0].map(|s| s.file())));
                for &p in &roots {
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
        assert_eq!(seen.len(), SELECTION.len());
    }
}
