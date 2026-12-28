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
use std::{collections::HashMap, io};
use tablebase_probe::Tablebase;

// Push and promotion children form an acyclic graph. Resolve them in
// decreasing order of advancement, retaining just the rows still needed.
fn moves(fixed: Fixed) -> Vec<(usize, Square)> {
    let mut out = Vec::new();
    for j in 0..2 {
        let p = fixed.pieces[j];
        if p.role != Pawn {
            continue;
        }
        let from = fixed.squares[j];
        let step = if p.color == White { 8 } else { -8 };
        let to = from.offset(step).unwrap();
        if to == fixed.squares[1 - j] {
            continue;
        }
        out.push((j, to));
        if from.rank().to_usize() == if p.color == White { 1 } else { 6 } {
            let double = to.offset(step).unwrap();
            if double != fixed.squares[1 - j] {
                out.push((j, double))
            }
        }
    }
    out
}
type Map = HashMap<[Square; 2], Slice>;

fn generate(
    tb: &Tablebase,
    oracle: &mut Oracle,
    fixed: Fixed,
    prior: &Map,
    dark: Option<bool>,
) -> (Slice, Option<Distances>) {
    let mut pushes = Vec::new();
    for (j, to) in moves(fixed) {
        let from = fixed.squares[j];
        let other = fixed.squares[1 - j];
        let mut squares = fixed.squares;
        squares[j] = to;
        let color = fixed.pieces[j].color;
        let side = usize::from(color == Black);
        let between = attacks::between(from, to);
        let ep = between
            .single_square()
            .filter(|&sq| {
                fixed.pieces[1 - j] == Pawn.of(!color)
                    && attacks::pawn_attacks(!color, other).contains(sq)
            })
            .map(|sq| (other, sq));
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
    let (data, boundary) = solve(oracle, fixed, &pushes, distances.as_mut());
    check::sample(tb, fixed, prior, &data, &boundary);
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
fn layout(family: Family, squares: [Square; 2]) -> Fixed {
    let mut pieces = family.pawns();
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

fn children(fixed: Fixed) -> impl Iterator<Item = ([Square; 2], usize)> {
    moves(fixed).into_iter().filter_map(move |(j, to)| {
        let mut p = fixed.squares;
        p[j] = to;
        if p.iter().all(|&s| Bitboard::BACKRANKS.contains(s)) {
            return None;
        }
        Some((p, usize::from(fixed.pieces[j].color == White)))
    })
}

fn schedule(family: Family, roots: &[[Square; 2]]) -> Vec<Fixed> {
    fn visit(family: Family, squares: [Square; 2], out: &mut Vec<Fixed>) {
        if out.iter().any(|f| f.squares == squares) {
            return;
        }
        let fixed = layout(family, squares);
        for (child, _) in children(fixed) {
            visit(family, child, out)
        }
        out.push(fixed)
    }
    let mut out = Vec::new();
    for &p in roots {
        visit(family, p, &mut out)
    }
    out.sort_by_key(|f| {
        let a = f.squares[0].rank().to_usize();
        let b = f.squares[1].rank().to_usize();
        (7 - a, if family.opposed { b } else { 7 - b })
    });
    out
}

struct Segment {
    pawns: [Square; 2],
    wdl: Vec<u8>,
    dtz: Option<Vec<u8>>,
}

fn build(
    tb: &Tablebase,
    family: Family,
    roots: &[[Square; 2]],
    distances: &HashMap<[Square; 2], bool>,
) -> io::Result<Vec<Segment>> {
    let mut staged = Vec::new();
    let mut prior = Map::new();
    let mut oracle = Oracle::new(tb);
    let plan = schedule(family, roots);
    let mut refs = HashMap::new();
    for &fixed in &plan {
        for key in children(fixed) {
            *refs.entry(key).or_insert(0u32) += 1;
        }
    }
    for fixed in plan {
        let p = fixed.squares;
        let (mut slice, distances) =
            generate(tb, &mut oracle, fixed, &prior, distances.get(&p).copied());
        for (child, s) in children(fixed) {
            let n = refs.get_mut(&(child, s)).unwrap();
            *n -= 1;
            if *n == 0 {
                prior.get_mut(&child).unwrap()[s] = Vec::new();
            }
        }
        if roots.contains(&p) {
            let payload = codec::encode(|i| packet(&slice, i))?;

            let dtz = distances.map(|d| d.encode(&slice)).transpose()?;
            staged.push((p, payload, dtz));
        }
        for (s, side) in slice.iter_mut().enumerate() {
            if !refs.contains_key(&(p, s)) {
                *side = Vec::new()
            }
        }
        prior.insert(p, slice);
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
            if p[0] != p[1] && family.canonical(p).0 == p {
                roots.push(p);
            }
        }
    }
    roots
}
