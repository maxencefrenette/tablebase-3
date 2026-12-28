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

// Each file pair has one or more starting rank pairs. Ranks are measured
// from each pawn's own side. For example ("ab ac", "24 42") requires the
// a-pawn or its partner to have reached at least its fourth rank. A pawn
// may keep advancing, so a stored position never needs an omitted push.
// File pairs are canonical under reflection and, when valid, color swap.
type Groups = &'static [(&'static str, &'static str)];
const SELECTION: &[(&str, Groups)] = &[
    (
        "KBPvKBP",
        &[("aa", "23"), ("bb", "26 34"), ("cc", "24"), ("dd", "34")],
    ),
    (
        "KBPvKNP",
        &[
            ("aa", "22"),
            ("bb", "34 43 52"),
            ("cc", "34 43"),
            ("dd", "35 44 53"),
        ],
    ),
    ("KNPPvKN", &[("ab", "32"), ("ag", "66")]),
    ("KNPvKNP", &[("aa cc", "22"), ("bb", "23"), ("dd", "34")]),
    ("KQPPvKB", &[("ab bc", "33 42")]),
    ("KQPPvKN", &[("ab", "33 42"), ("bc", "34")]),
    ("KQPPvKQ", &[("ab", "32"), ("bc", "34 43")]),
    ("KQPPvKR", &[("ab ac bc", "33 42"), ("ag", "43")]),
    (
        "KQPvKBP",
        &[
            ("aa", "22"),
            ("bb", "25 34 43 52"),
            ("cc", "24 43 52"),
            ("dd", "35 43"),
        ],
    ),
    (
        "KQPvKNP",
        &[
            ("aa", "32"),
            ("bb", "24 43"),
            ("cc", "34 43 62"),
            ("dd", "35 44 53"),
        ],
    ),
    ("KQPvKQP", &[("aa", "26 34"), ("bb", "34")]),
    (
        "KQPvKRP",
        &[("aa", "26 33 42"), ("bb cc", "34 43"), ("dd", "35 44 53")],
    ),
    (
        "KRPPvKB",
        &[
            ("ab ac bc", "24 33 42"),
            ("ad", "26 34 43"),
            ("ae", "35 44"),
            ("af", "24 43"),
            ("ag", "24 42"),
            ("ah", "24"),
            ("bd bf", "24 33"),
            ("bg", "27 34"),
            ("cd", "34 43"),
        ],
    ),
    (
        "KRPPvKN",
        &[
            ("ab ac ag bc bf", "24 33 42"),
            ("ad bd", "33"),
            ("ae", "43"),
            ("af", "24 42"),
            ("ah bg", "24 33"),
            ("cd", "34"),
        ],
    ),
    (
        "KRPPvKR",
        &[
            ("aa cc ce", "34"),
            ("ab bc", "22"),
            ("ac ag bf", "24 33 42"),
            ("ad bd", "35 44 53"),
            ("ae cd", "34 43"),
            ("af", "25 34 43 52"),
            ("ah bg", "24 33"),
            ("bb", "24"),
            ("be", "45 54"),
            ("cf", "27 35 44"),
            ("de", "45"),
        ],
    ),
    (
        "KRPvKBP",
        &[
            ("aa", "26 34 43 62"),
            ("ab", "43"),
            ("ba", "23"),
            ("bb", "26 34 52"),
            ("cc dd", "35 44 53"),
        ],
    ),
    (
        "KRPvKNP",
        &[("aa", "26 34 43"), ("bb", "35 43"), ("cc", "35 44 53")],
    ),
    (
        "KRPvKRP",
        &[
            ("aa ab", "22"),
            ("ac af ag", "34 43 52"),
            ("ad ae", "34 43"),
            ("ah bg", "25 34"),
            ("bb", "24"),
            ("bc bf", "25 34 43 52"),
            ("cc", "23"),
            ("cf dd", "34"),
        ],
    ),
];

fn files(m: Material<4>) -> Option<Groups> {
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
    Ok(choices.iter().flat_map(move |&(pairs, starts)| {
        pairs.split_ascii_whitespace().map(move |name| {
            let files = [name.as_bytes()[0], name.as_bytes()[1]].map(|f| (f - b'a') as usize);
            let mut positions = roots(family, files);
            positions.retain(|&[a, b]| {
                let first = a.rank() as u8 + 1;
                let second = b.rank() as u8 + 1;
                if family.opposed && files[0] == files[1] && first >= second {
                    return false;
                }
                let second = if family.opposed { 9 - second } else { second };
                starts.split_ascii_whitespace().any(|pair| {
                    let ranks = pair.as_bytes();
                    first >= ranks[0] - b'0' && second >= ranks[1] - b'0'
                })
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
            for &(files, starts) in files(m).unwrap() {
                for (pairs, range) in [(files, b'a'..=b'h'), (starts, b'2'..=b'7')] {
                    for pair in pairs.split_ascii_whitespace() {
                        assert!(pair.len() == 2 && pair.bytes().all(|c| range.contains(&c)));
                    }
                }
            }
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
