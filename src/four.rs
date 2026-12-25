//! Four-man indexing and retrograde analysis. Each material class has
//! one representative per symmetry orbit of the two non-king squares.
use super::*;
use shakmaty::{CastlingMode, Color, Setup};
use std::{collections::VecDeque, sync::LazyLock};

const PLANE: usize = 64 * 64 * 2;
const ROLES: [Role; 5] = [Pawn, Knight, Bishop, Rook, Queen];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Material {
    first: Role,
    second: Role,
    split: bool,
}

#[derive(Clone, Copy, Default)]
struct Mapping {
    plane: usize,
    symmetry: u8,
}

// The first piece is always white. Pawn moves increase progress, so
// processing high progress first leaves only reversible moves in each graph.
struct Layout {
    material: Material,
    pairs: Vec<[Square; 2]>,
    map: Vec<Mapping>,
}

fn transform(mut sq: Square, symmetry: u8) -> Square {
    if symmetry & 1 != 0 {
        sq = sq.flip_horizontal();
    }
    if symmetry & 2 != 0 {
        sq = sq.flip_vertical();
    }
    if symmetry & 4 != 0 {
        sq = sq.flip_diagonal();
    }
    sq
}

fn key([a, b]: [Square; 2]) -> usize {
    a.to_usize() * 64 + b.to_usize()
}

impl Material {
    fn progress(self, [a, b]: [Square; 2]) -> usize {
        if self.first != Pawn {
            return 0;
        }
        let mut n = a.rank().to_usize();
        if self.second == Pawn {
            n += if self.split {
                7 - b.rank().to_usize()
            } else {
                b.rank().to_usize()
            };
        }
        n
    }

    fn canonical(self, pair: [Square; 2]) -> ([Square; 2], u8) {
        let symmetries = if self.first == Pawn { 2 } else { 8 };
        (0..symmetries)
            .map(|s| {
                let mut p = pair.map(|sq| transform(sq, s));
                if !self.split && self.first == self.second {
                    p.sort();
                }
                (p, s)
            })
            .min()
            .unwrap()
    }
}

impl Layout {
    fn new(material: Material) -> Self {
        let mut pairs = Vec::new();
        for a in Square::ALL {
            for b in Square::ALL {
                let valid =
                    |role, sq: Square| role != Pawn || (1..7).contains(&sq.rank().to_usize());
                if a != b
                    && valid(material.first, a)
                    && valid(material.second, b)
                    && material.canonical([a, b]).0 == [a, b]
                {
                    pairs.push([a, b]);
                }
            }
        }
        pairs.sort_by_key(|&p| std::cmp::Reverse(material.progress(p)));
        let mut ids = [usize::MAX; 4096];
        for (i, &pair) in pairs.iter().enumerate() {
            ids[key(pair)] = i;
        }
        let mut map = vec![Mapping::default(); 4096];
        for a in Square::ALL {
            for b in Square::ALL {
                let (p, symmetry) = material.canonical([a, b]);
                map[key([a, b])] = Mapping {
                    plane: ids[key(p)],
                    symmetry,
                };
            }
        }
        Self {
            material,
            pairs,
            map,
        }
    }

    fn index(&self, pair: [Square; 2], kings: [Square; 2], turn: Color) -> usize {
        let Mapping { plane, symmetry } = self.map[key(pair)];
        let kings = kings.map(|sq| transform(sq, symmetry));
        plane * PLANE + key(kings) * 2 + usize::from(turn == Black)
    }

    fn size(&self) -> usize {
        self.pairs.len() * PLANE / 4
    }
}

// File order is also dependency order: no pawns, one pawn, two pawns.
static LAYOUTS: LazyLock<Vec<Layout>> = LazyLock::new(|| {
    let mut layouts = Vec::new();
    for &first in ROLES.iter().rev() {
        for &second in ROLES.iter().rev().filter(|&&r| r >= first) {
            for split in [false, true] {
                layouts.push(Layout::new(Material {
                    first,
                    second,
                    split,
                }));
            }
        }
    }
    layouts
});

#[derive(Default)]
pub(super) struct Four(Vec<Vec<u8>>);

fn read(bits: &[u8], i: usize) -> Wdl {
    match (bits[i / 4] >> (2 * (i % 4))) & 3 {
        1 => Wdl::Win,
        2 => Wdl::Loss,
        _ => Wdl::Draw,
    }
}

impl Four {
    pub(super) fn write(&self, dest: &mut Vec<u8>) {
        for table in &self.0 {
            dest.extend_from_slice(table);
        }
    }

    pub(super) fn load(mut bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != LAYOUTS.iter().map(Layout::size).sum::<usize>() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid four-man table size",
            ));
        }
        Ok(Self(
            LAYOUTS
                .iter()
                .map(|l| {
                    let (table, rest) = bytes.split_at(l.size());
                    bytes = rest;
                    table.to_vec()
                })
                .collect(),
        ))
    }

    fn address(pos: &Chess) -> (usize, usize) {
        let board = pos.board();
        let mut extras = (board.occupied() ^ board.kings()).into_iter();
        let mut pair = [extras.next().unwrap(), extras.next().unwrap()];
        let mut pieces = pair.map(|sq| board.piece_at(sq).unwrap());
        // Lower role comes first, with White breaking ties for opposing pieces.
        if (pieces[0].role, pieces[0].color == Black) > (pieces[1].role, pieces[1].color == Black) {
            pieces.reverse();
            pair.reverse();
        }
        let [a, b] = pieces;
        let material = Material {
            first: a.role,
            second: b.role,
            split: a.color != b.color,
        };
        let id = LAYOUTS.iter().position(|l| l.material == material).unwrap();

        let mut kings = [
            board.king_of(a.color).unwrap(),
            board.king_of(!a.color).unwrap(),
        ];
        let mut turn = pos.turn();
        if a.color == Black {
            pair = pair.map(Square::flip_vertical);
            kings = kings.map(Square::flip_vertical);
            turn = !turn;
        }
        (id, LAYOUTS[id].index(pair, kings, turn))
    }
}

impl Layout {
    fn positions(&self, pair: [Square; 2], mut visit: impl FnMut([Square; 2], Chess)) {
        let mat = self.material;
        let mut base = Setup::empty();
        base.board.set_piece_at(pair[0], mat.first.of(White));
        base.board.set_piece_at(
            pair[1],
            mat.second.of(if mat.split { Black } else { White }),
        );
        for wk in Square::ALL {
            if pair.contains(&wk) {
                continue;
            }
            for bk in Square::ALL {
                if pair.contains(&bk) || wk.distance(bk) <= 1 {
                    continue;
                }
                let mut setup = base.clone();
                setup.board.set_piece_at(wk, King.of(White));
                setup.board.set_piece_at(bk, King.of(Black));
                for turn in [White, Black] {
                    setup.turn = turn;
                    if let Ok(pos) = setup.clone().position(CastlingMode::Standard) {
                        visit([wk, bk], pos);
                    }
                }
            }
        }
    }

    fn solve(&self, tb: &Tablebase) -> Vec<u8> {
        let mut bits = vec![0; self.size()];
        let mut start = 0;
        let progress = |&p: &[Square; 2]| self.material.progress(p);
        for group in self.pairs.chunk_by(|a, b| progress(a) == progress(b)) {
            let mut graph = Graph::new(group.len() * PLANE);
            // Pawn pushes within this class lead into the solved prefix.
            // Captures and promotions lead to already completed classes.
            let prefix = &bits[..start / 4];
            let lookup = |p: &Chess| {
                if p.board().occupied().count() < 4 {
                    return tb.probe(p);
                }
                let (id, j) = Four::address(p);
                if LAYOUTS[id].material == self.material {
                    Ok(read(prefix, j))
                } else {
                    Ok(read(&tb.four.0[id], j))
                }
            };
            for (plane, &pair) in group.iter().enumerate() {
                self.positions(pair, |kings, pos| {
                    let turn = pos.turn();
                    let i = plane * PLANE + key(kings) * 2 + usize::from(turn == Black);
                    let moves = pos.legal_moves();
                    if moves.is_empty() {
                        if pos.is_check() {
                            graph.mark(i, Wdl::Loss);
                        }
                        return;
                    }
                    graph.remaining[i] = moves.len() as u8;
                    for m in moves {
                        if m.is_capture() || m.role() == Pawn {
                            let mut child = pos.clone();
                            child.play_unchecked(m);
                            graph.visit(i, with_ep(&child, lookup).unwrap());
                            if graph.result[i] == Wdl::Win {
                                break;
                            }
                        } else {
                            // Only reversible moves need edges in the current graph.
                            let mut next = pair;
                            let mut next_kings = kings;
                            if m.role() == King {
                                next_kings[usize::from(turn == Black)] = m.to();
                            } else {
                                next[usize::from(m.from() != Some(pair[0]))] = m.to();
                            }
                            let j = self.index(next, next_kings, !turn) - start;
                            graph.parents[j].push(i as u32);
                        }
                    }
                });
            }
            graph.finish(&mut bits[start / 4..]);
            start += group.len() * PLANE;
        }
        bits
    }
}

// With two pawns on the fourth/fifth rank, every reply clears en passant
// and neither pawn can double push. Evaluate the full move list, including
// positions where the en passant capture is the only legal move.
fn with_ep(
    pos: &Chess,
    lookup: impl Fn(&Chess) -> Result<Wdl, &'static str>,
) -> Result<Wdl, &'static str> {
    if pos.legal_ep_square().is_none() {
        return lookup(pos);
    }
    let mut best = Wdl::Loss;
    for m in pos.legal_moves() {
        let mut child = pos.clone();
        child.play_unchecked(m);
        match lookup(&child)? {
            Wdl::Loss => return Ok(Wdl::Win),
            Wdl::Draw => best = Wdl::Draw,
            Wdl::Win => (),
        }
    }
    Ok(best)
}

struct Graph {
    parents: Vec<Vec<u32>>,
    remaining: Vec<u8>,
    result: Vec<Wdl>,
    queue: VecDeque<usize>,
}

impl Graph {
    fn new(n: usize) -> Self {
        Self {
            parents: vec![Vec::new(); n],
            remaining: vec![0; n],
            result: vec![Wdl::Draw; n],
            queue: VecDeque::new(),
        }
    }
    fn mark(&mut self, i: usize, w: Wdl) {
        self.result[i] = w;
        self.queue.push_back(i);
    }
    fn visit(&mut self, i: usize, child: Wdl) {
        if self.result[i] != Wdl::Draw {
            return;
        }
        match child {
            Wdl::Loss => self.mark(i, Wdl::Win),
            Wdl::Win => {
                self.remaining[i] -= 1;
                if self.remaining[i] == 0 {
                    self.mark(i, Wdl::Loss);
                }
            }
            Wdl::Draw => (),
        }
    }
    fn finish(mut self, bits: &mut [u8]) {
        while let Some(i) = self.queue.pop_front() {
            let w = self.result[i];
            bits[i / 4] |= (if w == Wdl::Win { 1 } else { 2 }) << (2 * (i % 4));
            for p in std::mem::take(&mut self.parents[i]) {
                self.visit(p as usize, w);
            }
        }
    }
}

impl Tablebase {
    /// One representative of each supported material class, including implicit draws.
    pub fn material_classes(&self) -> Vec<Vec<shakmaty::Piece>> {
        let kings = [King.of(White), King.of(Black)];
        let mut classes = vec![kings.to_vec()];
        for role in ROLES {
            classes.push(vec![kings[0], kings[1], role.of(White)]);
        }
        for layout in LAYOUTS.iter().take(self.four.0.len()) {
            let m = layout.material;
            classes.push(vec![
                kings[0],
                kings[1],
                m.first.of(White),
                m.second.of(if m.split { Black } else { White }),
            ]);
        }
        classes
    }

    /// Generate all WDL tables through four pieces, including promotions.
    pub fn generate_four() -> Self {
        let mut tb = Self::generate();
        // Each promotion reduces the pawn count by one. Finish that entire
        // dependency layer before starting the next, limiting peak graph memory.
        let pawns = |l: &Layout| {
            usize::from(l.material.first == Pawn) + usize::from(l.material.second == Pawn)
        };
        for batch in LAYOUTS
            .chunk_by(|a, b| pawns(a) == pawns(b))
            .flat_map(|layer| layer.chunks(4))
        {
            let tables: Vec<_> = std::thread::scope(|scope| {
                let workers: Vec<_> = batch.iter().map(|l| scope.spawn(|| l.solve(&tb))).collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            tb.four.0.extend(tables);
            eprintln!(
                "Solved {}/{} four-man material classes",
                tb.four.0.len(),
                LAYOUTS.len()
            );
        }
        tb
    }

    pub(super) fn probe_four(&self, pos: &Chess) -> Result<Wdl, &'static str> {
        if self.four.0.is_empty() {
            return Err("four-man tablebase not loaded");
        }
        with_ep(pos, |child| {
            if child.board().occupied().count() == 4 {
                let (id, i) = Four::address(child);
                Ok(read(&self.four.0[id], i))
            } else {
                self.probe(child)
            }
        })
    }
}
