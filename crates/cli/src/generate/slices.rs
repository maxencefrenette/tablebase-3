mod plan;
pub(super) use plan::append;
pub(crate) use plan::record;
mod check;
mod distance;
use distance::Distances;
mod solve;

use codec::Family;
use shakmaty::{Bitboard, Color::*, Role::*, Square, attacks};
use solve::{Fixed, Oracle, Push, Slice, solve};
use std::{
    collections::{HashMap, HashSet},
    io,
};
use tablebase_probe::Tablebase;

// Push and promotion children form an acyclic graph. Resolve them in
// decreasing order of advancement, retaining just the rows still needed.
fn moves<const N: usize>(fixed: Fixed<N>) -> Vec<(usize, Square)> {
    let mut out = Vec::new();
    for j in 0..N {
        let p = fixed.pieces[j];
        if p.role != Pawn {
            continue;
        }
        let from = fixed.squares[j];
        let step = if p.color == White { 8 } else { -8 };
        let to = from.offset(step).unwrap();
        if fixed.squares.contains(&to) {
            continue;
        }
        out.push((j, to));
        if from.rank().to_usize() == if p.color == White { 1 } else { 6 } {
            let double = to.offset(step).unwrap();
            if !fixed.squares.contains(&double) {
                out.push((j, double))
            }
        }
    }
    out
}
type Map<const N: usize> = HashMap<[Square; N], Slice>;

// Either (or both) of the adjacent pawns can use the same en passant
// square. Legality can still differ for individual black king locations.
fn ep_pawns<const N: usize>(fixed: Fixed<N>, j: usize, sq: Square) -> Bitboard {
    let color = fixed.pieces[j].color;
    let attackers = attacks::pawn_attacks(color, sq);
    let mut pawns = Bitboard::EMPTY;
    for (&from, &piece) in fixed.squares.iter().zip(&fixed.pieces) {
        if piece == Pawn.of(!color) && attackers.contains(from) {
            pawns |= from;
        }
    }
    pawns
}

fn generate<const N: usize>(
    tb: &Tablebase,
    oracle: &mut Oracle,
    fixed: Fixed<N>,
    prior: &Map<N>,
    dark: Option<bool>,
) -> (Slice, Option<Distances>) {
    let mut pushes = Vec::new();
    for (j, to) in moves(fixed) {
        let from = fixed.squares[j];
        let mut squares = fixed.squares;
        squares[j] = to;
        let color = fixed.pieces[j].color;
        let side = usize::from(color == Black);
        let between = attacks::between(from, to);
        let ep = between
            .single_square()
            .map(|sq| (ep_pawns(fixed, j, sq), sq));
        let child = prior.get(&squares).map(|s| s[1 - side].as_slice());
        assert!(child.is_some() || Bitboard::BACKRANKS.contains(to));
        pushes.push(Push {
            from,
            to,
            side,
            between: between.0,
            ep,
            child,
        });
    }
    let mut distances = dark.map(Distances::new);
    let (mut data, boundary) = solve(oracle, fixed, &pushes, distances.as_mut());
    check::sample(tb, fixed, prior, &data, &boundary);
    solve::refine_promotion(tb, fixed, &mut data);
    (data, distances)
}

use tablebase_probe::compression::slices as codec;
fn packet(data: &Slice, i: usize) -> [codec::Row; 64] {
    std::array::from_fn(|j| {
        let r = &data[i & 1][(i >> 1) * 64 + j];
        let [w, b] = r.value;
        let win = w.win & b.win;
        let loss = w.loss & b.loss;
        let draw = r.valid & !(w.win | b.win | w.loss | b.loss);
        codec::Row {
            valid: r.valid,
            win,
            loss,
            draw,
            winning_capture: r.captures.win,
            drawing_capture: r.captures.loss,
        }
    })
}
fn layout<const N: usize>(family: Family, squares: [Square; N]) -> Fixed<N> {
    let mut pieces = std::array::from_fn(|j| family.pawn(j));
    for (p, sq) in pieces.iter_mut().zip(squares) {
        if Bitboard::BACKRANKS.contains(sq) {
            p.role = Queen
        }
    }
    Fixed {
        pieces,
        squares,
        mobile: family.mobile,
    }
}

fn children<const N: usize>(fixed: Fixed<N>) -> impl Iterator<Item = ([Square; N], usize)> {
    moves(fixed).into_iter().filter_map(move |(j, to)| {
        let mut p = fixed.squares;
        p[j] = to;
        if Bitboard::BACKRANKS.contains(to)
            && fixed
                .squares
                .iter()
                .any(|&s| Bitboard::BACKRANKS.contains(s))
        {
            return None;
        }
        Some((p, usize::from(fixed.pieces[j].color == White)))
    })
}

fn schedule<const N: usize>(
    family: Family,
    starts: impl Iterator<Item = [Square; N]>,
) -> Vec<Fixed<N>> {
    let mut seen = HashSet::new();
    let mut plan = Vec::new();
    for p in starts {
        if seen.insert(p) {
            plan.push(layout(family, p));
        }
    }
    let mut i = 0;
    while i < plan.len() {
        for (p, _) in children(plan[i]) {
            if seen.insert(p) {
                plan.push(layout(family, p));
            }
        }
        i += 1;
    }
    // A pawn push advances exactly one of these coordinates. Keep each
    // directory entry together so we can emit it as soon as it is solved.
    plan.sort_unstable_by_key(|f| {
        std::array::from_fn::<_, N, _>(|i| {
            let sq = f.squares[i];
            if i < family.white_pawns {
                sq.flip_vertical()
            } else {
                sq
            }
        })
    });
    plan
}

struct Segment {
    pawns: [Square; 2],
    wdl: Vec<u8>,
    dtz: Option<Vec<u8>>,
}

fn thirds(family: Family, [a, b]: [Square; 2]) -> impl Iterator<Item = [Square; 3]> {
    (8..56).map(Square::new).filter_map(move |c| {
        let triple = [a, b, c];
        (c != a && c != b && (family.white_pawns != 3 || Family::triple(triple).0 == triple))
            .then_some(triple)
    })
}

fn build(
    tb: &Tablebase,
    family: Family,
    roots: &[[Square; 2]],
    distances: &HashMap<[Square; 2], bool>,
) -> io::Result<Vec<Segment>> {
    let thirds = roots.iter().flat_map(|&pair| thirds(family, pair));
    match family.pawn_count() {
        2 => build_groups(tb, family, roots, distances, roots.iter().copied()),
        3 => build_groups(tb, family, roots, distances, thirds),
        4 => {
            let starts = thirds.flat_map(|[a, b, c]| {
                (8..56).map(Square::new).filter_map(move |d| {
                    // Order same-color pawns by file then rank, and fold
                    // color symmetry using the same file rule as probing.
                    (d != a
                        && d != b
                        && d != c
                        && (family.white_pawns == 3
                            || ((c.file(), c.rank()) < (d.file(), d.rank())
                                && family.canonical([c, d]).0.map(Square::file)
                                    >= [a.file(), b.file()])))
                    .then_some([a, b, c, d])
                })
            });
            build_groups(tb, family, roots, distances, starts)
        }
        _ => unreachable!(),
    }
}

fn build_groups<const N: usize>(
    tb: &Tablebase,
    family: Family,
    roots: &[[Square; 2]],
    distances: &HashMap<[Square; 2], bool>,
    starts: impl Iterator<Item = [Square; N]>,
) -> io::Result<Vec<Segment>> {
    let mut staged = Vec::new();
    let mut prior = Map::new();
    let mut oracle = Oracle::new(tb);
    let plan = schedule(family, starts);
    let mut refs = HashMap::new();
    for &fixed in &plan {
        for key in children(fixed) {
            *refs.entry(key).or_insert(0u32) += 1;
        }
    }
    for group in plan.chunk_by(|a, b| a.squares[..2] == b.squares[..2]) {
        let pair = [group[0].squares[0], group[0].squares[1]];
        let mut dtz = None;
        for &fixed in group {
            let (slice, d) = generate(
                tb,
                &mut oracle,
                fixed,
                &prior,
                distances.get(&pair).copied(),
            );
            if let Some(d) = d {
                dtz = Some(d.encode(&slice)?);
            }
            prior.insert(fixed.squares, slice);
        }
        if roots.contains(&pair) {
            // Additional pawns occupy the high packet axes, then the
            // mobile pieces and turn. Promotion slices bound the solve
            // but are never stored as ordinary pawn positions.
            let packets = 2 * solve::rows::<N>() / 64;
            let mut forms = vec![None; family.packets() / packets];
            for f in group {
                if !f.squares.iter().any(|&s| Bitboard::BACKRANKS.contains(s)) {
                    let index = family.pawn_index(&f.squares[2..]).unwrap();
                    assert!(forms[index].replace(&prior[&f.squares]).is_none());
                }
            }
            let payload = family.encode(|i| match forms[i / packets] {
                Some(slice) => packet(slice, i % packets),
                None => [codec::Row::default(); 64],
            })?;
            staged.push((pair, payload, dtz));
        }
        for &fixed in group {
            for (child, s) in children(fixed) {
                let n = refs.get_mut(&(child, s)).unwrap();
                *n -= 1;
                if *n == 0 {
                    prior.get_mut(&child).unwrap()[s] = Vec::new();
                }
            }
            for (s, side) in prior
                .get_mut(&fixed.squares)
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                if !refs.contains_key(&(fixed.squares, s)) {
                    *side = Vec::new()
                }
            }
        }
    }
    drop(prior);
    staged.sort_unstable_by_key(|s| codec::id(s.0));
    let encoder = codec::Codebook::train(staged.iter().map(|v| &v.1))?;
    staged
        .into_iter()
        .enumerate()
        .map(|(i, (pawns, layer, dtz))| {
            Ok(Segment {
                pawns,
                wdl: encoder.write(&layer, i == 0)?,
                dtz,
            })
        })
        .collect()
}

fn roots(family: Family, files: [usize; 2]) -> Vec<[Square; 2]> {
    let mut roots = Vec::new();
    for a in 1..=6 {
        for b in 1..=6 {
            let p = [
                Square::new((a * 8 + files[0]) as u32),
                Square::new((b * 8 + files[1]) as u32),
            ];
            if p[0] != p[1]
                && family.canonical(p).0 == p
                && (family.white_pawns != 3 || thirds(family, p).next().is_some())
            {
                roots.push(p);
            }
        }
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Square::*;
    use tablebase_probe::material::Material;

    #[test]
    fn three_pawns_on_one_side_have_one_group_per_mirror_pair() {
        let family = Family::new(Material::new([
            Pawn.of(White),
            Pawn.of(White),
            Pawn.of(White),
            Pawn.of(Black),
        ]))
        .unwrap();
        let mut groups = HashSet::new();
        for a in 0..8 {
            for b in 0..8 {
                for pair in roots(family, [a, b]) {
                    for triple in thirds(family, pair) {
                        assert!(groups.insert(triple));
                        for (child, _) in children(layout(family, triple)) {
                            if !child.iter().any(|&p| Bitboard::BACKRANKS.contains(p)) {
                                assert_eq!(Family::triple(child).0, child);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(groups.len(), 48 * 47 * 46 / 6 / 2);
        for triple in &groups {
            let [a, b, c] = triple.map(Square::flip_horizontal);
            assert_eq!(Family::triple([c, a, b]), (*triple, 7));
        }
    }

    #[test]
    fn double_push_can_offer_two_en_passant_captures() {
        let family = Family::new(Material::new([
            Pawn.of(White),
            Pawn.of(White),
            Pawn.of(Black),
            Knight.of(Black),
        ]))
        .unwrap();
        let fixed = layout(family, [C5, E5, D7]);
        assert!(moves(fixed).contains(&(2, D5)));
        assert_eq!(ep_pawns(fixed, 2, D6), Bitboard::from_square(C5) | E5);
        let blocked = layout(family, [C5, D6, D7]);
        assert!(!moves(blocked).contains(&(2, D5)));
    }

    #[test]
    fn four_pawns_advance_in_dependency_order() {
        let family = Family::new(Material::new([
            Pawn.of(White),
            Pawn.of(White),
            Pawn.of(Black),
            Pawn.of(Black),
        ]))
        .unwrap();
        let root = [A6, B6, C3, D3];
        let plan = schedule(family, std::iter::once(root));
        let mut seen = HashSet::new();
        for f in plan {
            assert!(children(f).all(|(p, _)| seen.contains(&p)));
            assert!(f.pieces.iter().filter(|p| p.role == Queen).count() <= 1);
            assert!(seen.insert(f.squares));
        }
        assert!(seen.contains(&[A7, B7, C2, D1]));
    }
}
