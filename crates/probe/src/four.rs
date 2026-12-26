//! Four-man indexing and retrograde analysis. Each material class has
//! one representative per symmetry orbit of the two non-king squares.
use super::*;
use shakmaty::Color;
use std::sync::LazyLock;

pub const PLANE: usize = 64 * 64 * 2;
pub(super) const ROLES: [Role; 5] = [Pawn, Knight, Bishop, Rook, Queen];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Material {
    pub first: Role,
    pub second: Role,
    pub split: bool,
}

#[derive(Clone, Copy, Default)]
struct Mapping {
    plane: usize,
    symmetry: u8,
}

// The first piece is always white. Pawn moves increase progress, so
// processing high progress first leaves only reversible moves in each graph.
pub struct Layout {
    pub material: Material,
    pub pairs: Vec<[Square; 2]>,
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

pub fn key([a, b]: [Square; 2]) -> usize {
    a.to_usize() * 64 + b.to_usize()
}

impl Material {
    pub fn progress(self, [a, b]: [Square; 2]) -> usize {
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

    pub fn index(&self, pair: [Square; 2], kings: [Square; 2], turn: Color) -> usize {
        let Mapping { plane, symmetry } = self.map[key(pair)];
        let kings = kings.map(|sq| transform(sq, symmetry));
        plane * PLANE + key(kings) * 2 + usize::from(turn == Black)
    }

    pub fn size(&self) -> usize {
        self.pairs.len() * PLANE / 4
    }
}

// File order is also dependency order: no pawns, one pawn, two pawns.
pub static LAYOUTS: LazyLock<Vec<Layout>> = LazyLock::new(|| {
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
pub(super) struct Four(pub(super) Vec<Vec<u8>>);

pub fn read(bits: &[u8], i: usize) -> Wdl {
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

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

pub fn address(board: &Board, mut turn: Color) -> (usize, usize) {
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

    if a.color == Black {
        pair = pair.map(Square::flip_vertical);
        kings = kings.map(Square::flip_vertical);
        turn = !turn;
    }
    (id, LAYOUTS[id].index(pair, kings, turn))
}

// The stored position covers all non-EP moves. If EP is forced, ignore
// the terminal value of the position with the right removed.
pub fn with_ep(
    pos: &Chess,
    lookup: impl Fn(&Chess) -> Result<Wdl, &'static str>,
) -> Result<Wdl, &'static str> {
    let regular = lookup(pos)?;
    if regular == Wdl::Win || pos.legal_ep_square().is_none() {
        return Ok(regular);
    }
    let moves = pos.legal_moves();
    let mut best = if moves.iter().all(|m| m.is_en_passant()) {
        Wdl::Loss
    } else {
        regular
    };
    for m in moves.into_iter().filter(|m| m.is_en_passant()) {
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

impl Tablebase {
    pub fn with_four(mut self, tables: Vec<Vec<u8>>) -> Self {
        assert_eq!(tables.len(), LAYOUTS.len());
        assert!(
            tables
                .iter()
                .zip(LAYOUTS.iter())
                .all(|(t, l)| t.len() == l.size())
        );
        self.archive = None;
        self.four = Four(tables);
        self.distances = None;
        self
    }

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
        if let Some(a) = &self.archive {
            for mat in a.classes() {
                let mut pieces = kings.to_vec();
                pieces.extend(mat.0);
                classes.push(pieces);
            }
        }
        classes
    }

    pub(super) fn probe_four(&self, board: &Board, turn: Color) -> Result<Wdl, &'static str> {
        if self.four.0.is_empty() {
            return Err("four-man tablebase not loaded");
        }
        let (id, i) = address(board, turn);
        Ok(read(&self.four.0[id], i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{CastlingMode, fen::Fen};

    #[test]
    fn optional_en_passant_cannot_replace_a_better_result() {
        let pos = "8/8/8/8/2pP4/8/8/K5k1 b - d3 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position::<Chess>(CastlingMode::Standard)
            .unwrap();
        let lookup = |p: &Chess| {
            Ok(if p.board().occupied().count() == 4 {
                Wdl::Win
            } else {
                Wdl::Draw
            })
        };
        assert_eq!(with_ep(&pos, lookup), Ok(Wdl::Win));
    }
}
