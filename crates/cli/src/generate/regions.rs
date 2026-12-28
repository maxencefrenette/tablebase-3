//! Sparse solver for arbitrary material. A region is a Cartesian product
//! of allowed squares in material-name order. Outside the region, unknown
//! children have both possible extremes. Only coincident bounds are stored.
use super::cache::Cache;
use crate::config::{Plan, material};
use shakmaty::{CastlingMode, Chess, Color::*, Piece, Position, Setup, Square};
use std::{
    collections::{BTreeMap, HashMap},
    fs, io,
    path::Path,
};
use tablebase_probe::{Tablebase, Wdl, format, material_name, sparse};

type Bounds = [i8; 2];
const UNKNOWN: Bounds = [-1, 1];

fn enumerate(
    setup: &mut Setup,
    pieces: &[Piece],
    domains: &[Vec<Square>],
    out: &mut BTreeMap<u64, Chess>,
) {
    if pieces.is_empty() {
        for turn in [White, Black] {
            setup.turn = turn;
            if let Ok(p) = setup.clone().position::<Chess>(CastlingMode::Standard) {
                let (_, id) = sparse::address(p.board(), turn).unwrap();
                out.insert(id, p);
            }
        }
        return;
    }
    for &sq in &domains[0] {
        if !setup.board.occupied().contains(sq) {
            setup.board.set_piece_at(sq, pieces[0]);
            enumerate(setup, &pieces[1..], &domains[1..], out);
            setup.board.discard_piece_at(sq);
        }
    }
}

fn terminal(p: &Chess) -> Option<Bounds> {
    if p.is_checkmate() {
        Some([-1, -1])
    } else if p.is_stalemate() || p.is_insufficient_material() {
        Some([0, 0])
    } else {
        None
    }
}

fn improve(best: &mut Bounds, child: Bounds) {
    best[0] = best[0].max(-child[1]);
    best[1] = best[1].max(-child[0]);
}

// A quiet move decrements the clock. Zeroing moves use the child's
// full 100-ply result, solved earlier by material or pawn advancement.
fn solve(
    tb: &Tablebase,
    prior: &BTreeMap<usize, Vec<u8>>,
    key: usize,
    positions: BTreeMap<u64, Chess>,
) -> Vec<u8> {
    let mut groups = BTreeMap::<usize, Vec<_>>::new();
    for (id, p) in positions {
        let b = p.board();
        let remaining = b
            .pawns()
            .into_iter()
            .map(|s| {
                if b.white().contains(s) {
                    7 - s.rank().to_usize()
                } else {
                    s.rank().to_usize()
                }
            })
            .sum();
        groups.entry(remaining).or_default().push((id, p));
    }
    let mut solved = BTreeMap::<u64, Bounds>::new();
    for group in groups.into_values() {
        let local: HashMap<_, _> = group
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();
        let mut edges = vec![Vec::new(); group.len()];
        let mut base = vec![[-1, -1]; group.len()];
        let mut previous = vec![[0, 0]; group.len()];
        for (i, (_, p)) in group.iter().enumerate() {
            if let Some(v) = terminal(p) {
                base[i] = v;
                previous[i] = v;
                continue;
            }
            for mv in p.legal_moves() {
                let mut child = p.clone();
                child.play_unchecked(mv);
                let mut value = UNKNOWN;
                if let Some(v) = terminal(&child) {
                    value = v
                } else if child.legal_ep_square().is_none()
                    && let Some((k, id)) = sparse::address(child.board(), child.turn())
                    && k == key
                {
                    if mv.is_zeroing() {
                        value = solved.get(&id).copied().unwrap_or(UNKNOWN)
                    } else if let Some(&j) = local.get(&id) {
                        edges[i].push(j);
                        continue;
                    }
                } else if mv.is_zeroing() {
                    let known = tb.probe_wdl(&child).ok().or_else(|| {
                        if child.legal_ep_square().is_some() {
                            return None;
                        }
                        let (k, id) = sparse::address(child.board(), child.turn())?;
                        sparse::lookup(prior.get(&k)?, id)
                    });
                    if let Some(v) = known {
                        value = [match v {
                            Wdl::Win => 1,
                            Wdl::Loss => -1,
                            Wdl::Draw => 0,
                        }; 2]
                    }
                }
                improve(&mut base[i], value);
                if base[i][0] == 1 {
                    break;
                }
            }
        }
        for _ in 0..100 {
            let mut next = base.clone();
            for (v, children) in next.iter_mut().zip(&edges) {
                for &j in children {
                    improve(v, previous[j])
                }
            }
            if next == previous {
                break;
            }
            previous = next;
        }
        for ((id, _), v) in group.into_iter().zip(previous) {
            solved.insert(id, v);
        }
    }
    solved
        .into_iter()
        .filter(|(_, v)| v[0] == v[1])
        .flat_map(|(id, v)| {
            sparse::word(
                id,
                match v[0] {
                    1 => Wdl::Win,
                    -1 => Wdl::Loss,
                    _ => Wdl::Draw,
                },
            )
        })
        .collect()
}

pub(super) fn append(
    plan: &Plan,
    max: usize,
    cache: &Cache,
    tb: &Tablebase,
    path: &Path,
) -> io::Result<()> {
    let mut work = BTreeMap::new();
    for tier in plan.tiers() {
        for (name, regions) in &tier.regions {
            let pieces = material(name).map_err(io::Error::other)?;
            let n = pieces.len();
            if !(6..=10).contains(&n) || material_name(&pieces) != *name || regions.is_empty() {
                return Err(io::Error::other(format!("invalid region material {name}")));
            }
            if n > max {
                continue;
            }
            let order = (n, name.matches('P').count(), name);
            if work.insert(order, (pieces, regions)).is_some() {
                return Err(io::Error::other(format!("duplicate regions for {name}")));
            }
        }
    }
    if work.is_empty() {
        return Ok(());
    }
    let mut version = blake3::Hasher::new();
    for data in tb.streams() {
        version.update(data);
    }
    let mut prior = BTreeMap::new();
    for ((_, _, name), (pieces, regions)) in work {
        let mut group = version.clone();
        group
            .update(name.as_bytes())
            .update(&serde_json::to_vec(regions)?);
        let record = cache.get(name, group.finalize(), || {
            let mut positions = BTreeMap::new();
            for region in regions {
                if region.len() != pieces.len() {
                    return Err(io::Error::other(format!(
                        "expected one square list per piece in {name}"
                    )));
                }
                let domains = region
                    .iter()
                    .map(|s| {
                        if s == "*" {
                            return Ok(Square::ALL.to_vec());
                        }
                        if s.trim().is_empty() {
                            return Err(io::Error::other("empty square list"));
                        }
                        s.split_whitespace()
                            .map(|sq| sq.parse().map_err(io::Error::other))
                            .collect()
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                enumerate(&mut Setup::empty(), &pieces, &domains, &mut positions);
            }
            let p = positions
                .values()
                .next()
                .ok_or_else(|| io::Error::other(format!("no legal positions for {name}")))?;
            let (key, _) = sparse::address(p.board(), p.turn()).unwrap();
            if tb.has_dtz(key).is_some() {
                return Err(io::Error::other(format!(
                    "cannot mix regions and slices for {name}"
                )));
            }
            let data = solve(tb, &prior, key, positions);
            if data.is_empty() {
                return Err(io::Error::other(format!(
                    "no proven outcomes for {name}, expand the region"
                )));
            }
            Ok(format::record(key, format::Kind::Sparse, &data))
        })?;
        version.update(&record);
        let r = format::records(&record).next().unwrap()?;
        eprintln!("{name}: {} proven outcomes", r.payload.len() / 8);
        prior.insert(r.key, record[r.payload].to_vec());
    }
    let tmp = path.with_extension("regions");
    let mut out = format::Writer::new(fs::File::create_new(&tmp)?)?;
    for stream in tb.streams() {
        out.append(stream)?
    }
    for (key, data) in prior {
        out.append(&format::record(key, format::Kind::Sparse, &data))?
    }
    out.finish()?;
    Tablebase::load(&tmp)?;
    fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    #[test]
    fn arbitrary_material_round_trips_through_ten_men() {
        let tb = Tablebase::from_sliders(&[0; tablebase_probe::BYTES], None);
        for n in 6..=10 {
            let name = format!("KQ{}vK", "P".repeat(n - 3));
            let pieces = material(&name).unwrap();
            let mut domains = vec![vec![Square::F6], vec![Square::G6, Square::G7]];
            for i in 0..n - 3 {
                domains.push(vec![Square::new(8 + i as u32)])
            }
            domains.push(vec![Square::H8]);
            let mut positions = BTreeMap::new();
            enumerate(&mut Setup::empty(), &pieces, &domains, &mut positions);
            let p = positions.values().next().unwrap();
            let key = sparse::address(p.board(), p.turn()).unwrap().0;
            assert_eq!(material_name(&sparse::pieces(key).unwrap()), name);
            let data = solve(&tb, &BTreeMap::new(), key, positions);
            let mut records = tb.records().to_vec();
            records.extend(format::record(key, format::Kind::Sparse, &data));
            let result = Tablebase::from_records(records).unwrap();
            assert_eq!(result.max_pieces(), n);
            let pawns = format!("{}{}", "P".repeat(n - 3), 11 - n);
            let pos = |top: &str, side: &str| {
                format!("{top}/8/8/8/{pawns}/8 {side} - - 0 1")
                    .parse::<Fen>()
                    .unwrap()
                    .into_position::<Chess>(CastlingMode::Standard)
                    .unwrap()
            };
            let win = pos("7k/8/5KQ1", "w");
            assert_eq!(result.probe_wdl(&win), Ok(Wdl::Win));
            assert_eq!(result.probe_dtz(&win), None);
            assert_eq!(result.probe_wdl(&pos("7k/8/5KQ1", "b")), Ok(Wdl::Draw));
            assert_eq!(result.probe_wdl(&pos("7k/6Q1/5K2", "b")), Ok(Wdl::Loss));
            assert!(result.probe_wdl(&pos("7k/8/4QK2", "w")).is_err());
            let flipped = format!("8/{}/8/8/8/5kq1/8/7K b - - 0 1", pawns.to_lowercase())
                .parse::<Fen>()
                .unwrap()
                .into_position::<Chess>(CastlingMode::Standard)
                .unwrap();
            assert_eq!(result.probe_wdl(&flipped), Ok(Wdl::Win));
        }
    }

    #[test]
    fn missing_quiet_continuations_do_not_imply_draws() {
        let tb = Tablebase::from_sliders(&[0; tablebase_probe::BYTES], None);
        let p = "7k/8/8/8/8/8/PPPPPPPP/K7 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position::<Chess>(CastlingMode::Standard)
            .unwrap();
        let (key, id) = sparse::address(p.board(), p.turn()).unwrap();
        assert_eq!(material_name(&sparse::pieces(key).unwrap()), "KPPPPPPPPvK");
        assert!(solve(&tb, &BTreeMap::new(), key, BTreeMap::from([(id, p)])).is_empty());
    }
}
