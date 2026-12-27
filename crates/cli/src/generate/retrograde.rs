//! Solve a material class one reversible pawn arrangement at a time.
//! Captures use the base, promotions the previous layer, and pushes the solved prefix.
use super::*;
use shakmaty::{
    Bitboard, CastlingMode, Chess,
    Color::*,
    Position,
    Role::{King, Pawn},
    Setup, Square, attacks,
};
use tablebase_probe::{
    Wdl,
    index::{Layout, Plane, address, canonical, offset, transform},
};

// 0 draw, 1 mate, 2*n win in n, 2*n+1 loss in n. Unreachable squares
// remain available as don't-cares to the final encoder.
pub(super) const ILLEGAL: u8 = 255;
const DRAW_ESCAPE: u8 = 255;

fn code_wdl(v: u8) -> Wdl {
    match v {
        0 => Wdl::Draw,
        ILLEGAL => panic!("queried illegal successor"),
        n if n & 1 == 1 => Wdl::Loss,
        _ => Wdl::Win,
    }
}

struct Exits<'a, const N: usize> {
    tb: &'a Tablebase,
    prefix: &'a [u8],
    mat: Material<N>,
    promotions: &'a [Vec<u8>],
}

impl<const N: usize> Exits<'_, N>
where
    Material<N>: Indexed<N>,
{
    fn child(&self, pos: &Chess) -> Wdl {
        tablebase_probe::rules::with_ep(pos, |child| {
            if child.board().occupied().count() < N + 2 {
                return self.tb.probe_wdl(child);
            }
            let (mat, i) = address(child.board(), child.turn());
            Ok(if mat == self.mat {
                code_wdl(self.prefix[i])
            } else {
                dense::read(&self.promotions[mat.id()], i)
            })
        })
        .unwrap()
    }
}

// Under D4, a position fixed by a diagonal reflection has four distinct
// copies. All others have eight. A reverse edge from orbit B to orbit A
// removes |B|/4 replies out of |A|/4 times the forward degree. This also
// accounts for several different moves that reach the same canonical child.
fn weight<const N: usize>(plane: Plane<N>, kings: [Square; 2]) -> u8 {
    if [4, 7]
        .into_iter()
        .any(|t| plane.symmetries & (1 << t) != 0 && kings == kings.map(|s| transform(s, t)))
    {
        1
    } else {
        2
    }
}

struct Graph<'a> {
    values: &'a mut [u8],
    resets: &'a mut [u64],
    pushes: bool,
    pending: Vec<u8>,
    current: Vec<u32>,
    next: Vec<u32>,
}

impl Graph<'_> {
    fn seed<const N: usize>(&mut self, i: usize, exits: &Exits<N>, pos: &Chess, weight: u8)
    where
        Material<N>: Indexed<N>,
    {
        let moves = pos.legal_moves();
        if moves.is_empty() {
            if pos.is_check() {
                self.values[i] = 1;
                self.current.push(i as u32);
            } else {
                self.values[i] = 0;
            }
            return;
        }
        let mut left = moves.len() as u8;
        let mut escape = false;
        let mut win = false;
        let mut by_reset = false;
        for mv in moves {
            if !mv.is_zeroing() {
                continue;
            }
            let shortcut =
                mv.is_capture() || (self.pushes && tablebase_probe::rules::single_push(mv));
            if win && !shortcut {
                continue;
            }
            let mut child = pos.clone();
            child.play_unchecked(mv);
            match exits.child(&child) {
                Wdl::Loss => {
                    win = true;
                    by_reset = shortcut;
                    if by_reset {
                        break;
                    }
                }
                Wdl::Draw if !win => {
                    escape = true;
                    by_reset |= mv.is_capture();
                }
                Wdl::Draw => (),
                Wdl::Win => left -= 1,
            }
        }
        // Only a reset achieving the final outcome can replace a value.
        if by_reset {
            self.resets[i / 64] |= 1 << (i % 64);
        }
        if win {
            self.values[i] = 2;
            self.next.push(i as u32);
        } else if left == 0 {
            self.values[i] = 3;
            self.next.push(i as u32);
        } else {
            self.values[i] = 0;
            self.pending[i] = if escape { DRAW_ESCAPE } else { weight * left };
        }
    }

    #[inline]
    fn visit(&mut self, i: usize, child: u8, weight: u8) {
        let left = &mut self.pending[i];
        if *left == 0 {
            return;
        }
        if child & 1 == 0 {
            if *left == DRAW_ESCAPE {
                return;
            }
            *left = left.checked_sub(weight).unwrap();
            if *left != 0 {
                return;
            }
        } else {
            // A quiet winning move beats a drawing capture.
            if *left == DRAW_ESCAPE {
                self.resets[i / 64] &= !(1 << (i % 64));
            }
            *left = 0;
        }
        self.values[i] = if child & 1 == 1 { child + 1 } else { child + 3 };
        self.next.push(i as u32);
    }

    fn solve<const N: usize>(
        &mut self,
        mat: Material<N>,
        layout: &Layout<N>,
        start: usize,
        group: &[Plane<N>],
    ) {
        // The first reversible wave propagates mates. Unresolved positions
        // after 100 plies cannot force a reset or mate before the claim.
        for _ in 0..100 {
            for k in 0..self.current.len() {
                let i = self.current[k] as usize;
                let plane = group[i / PLANE];
                let child = self.values[i];
                let side = if i & 4096 == 0 { Black } else { White };
                let kings = [
                    Square::new(((i >> 6) & 63) as u32),
                    Square::new((i & 63) as u32),
                ];
                let weight = weight(plane, kings);
                let mut occ = Bitboard::from_square(kings[0]) | kings[1];
                for sq in plane.extra {
                    occ |= sq;
                }
                let king = usize::from(side == Black);
                for from in attacks::king_attacks(kings[king]) & !occ {
                    let mut prev = kings;
                    prev[king] = from;
                    let j = i / PLANE * PLANE + offset(prev, side, plane.symmetries);
                    self.visit(j, child, weight);
                }
                for (j, piece) in mat.pieces().into_iter().enumerate() {
                    if piece.role == Pawn || piece.color != side {
                        continue;
                    }
                    for from in attacks::attacks(plane.extra[j], piece, occ) & !occ {
                        let mut prev = plane.extra;
                        prev[j] = from;
                        let p = layout.index(prev, kings, side) - start;
                        self.visit(p, child, weight);
                    }
                }
            }
            self.current.clear();
            std::mem::swap(&mut self.current, &mut self.next);
            if self.current.is_empty() {
                break;
            }
        }
    }
}

fn positions<const N: usize>(
    mat: Material<N>,
    plane: Plane<N>,
    mut f: impl FnMut(usize, [Square; 2], Chess),
) {
    let mut setup = Setup::empty();
    for (s, p) in plane.extra.into_iter().zip(mat.pieces()) {
        setup.board.set_piece_at(s, p);
    }
    for white in Square::ALL {
        if plane.extra.contains(&white) {
            continue;
        }
        setup.board.set_piece_at(white, King.of(White));
        for black in Square::ALL {
            if plane.extra.contains(&black) || white.distance(black) <= 1 {
                continue;
            }
            let kings = [white, black];
            if kings != canonical(kings, plane.symmetries) {
                continue;
            }
            setup.board.set_piece_at(black, King.of(Black));
            for side in [White, Black] {
                setup.turn = side;
                if let Ok(pos) = setup.clone().position(CastlingMode::Standard) {
                    f(offset(kings, side, 0), kings, pos);
                }
            }
            let _ = setup.board.remove_piece_at(black);
        }
        let _ = setup.board.remove_piece_at(white);
    }
}

pub(super) fn solve<const N: usize>(
    mat: Material<N>,
    tb: &Tablebase,
    promotions: &[Vec<u8>],
    pushes: bool,
) -> (Vec<u8>, Vec<u64>)
where
    Material<N>: Indexed<N>,
{
    let layout = mat.layout();
    let np = mat.pawns();
    let mut data = vec![ILLEGAL; layout.len()];
    let mut resets = vec![0; layout.len() / 64];
    let mut start = 0;
    for group in layout
        .planes
        .chunk_by(|a, b| a.extra[..np] == b.extra[..np])
    {
        let len = group.len() * PLANE;
        let (prefix, suffix) = data.split_at_mut(start);
        let exits = Exits {
            tb,
            prefix,
            mat,
            promotions,
        };
        let mut graph = Graph {
            values: &mut suffix[..len],
            pushes,
            resets: &mut resets[start / 64..(start + len) / 64],
            pending: vec![0; len],
            current: Vec::new(),
            next: Vec::new(),
        };
        for (i, &plane) in group.iter().enumerate() {
            positions(mat, plane, |j, kings, pos| {
                debug_assert_eq!(
                    address(pos.board(), pos.turn()),
                    (mat, start + i * PLANE + j)
                );
                graph.seed(i * PLANE + j, &exits, &pos, weight(plane, kings))
            });
        }
        graph.solve(mat, layout, start, group);
        start += len;
    }
    (data, resets)
}

// Check forward moves independently of the predecessor enumeration, wave
// order and symmetry weights. A finite win/loss must descend to a terminal
// or a zeroing move; at the horizon, a further reversible ply is a draw.
pub(super) fn check<const N: usize>(
    data: &[u8],
    mat: Material<N>,
    tb: &Tablebase,
    promotions: &[Vec<u8>],
) where
    Material<N>: Indexed<N>,
{
    let exits = Exits {
        tb,
        mat,
        prefix: data,
        promotions,
    };
    for (i, &plane) in mat.layout().planes.iter().enumerate().step_by(149) {
        let mut valid = 0;
        positions(mat, plane, |j, _, pos| {
            let slot = i * PLANE + j;
            assert_eq!(address(pos.board(), pos.turn()), (mat, slot));
            let moves = pos.legal_moves();
            let mut win = usize::MAX;
            let mut loss = 0;
            let mut draw = moves.is_empty() && !pos.is_check();
            for mv in moves {
                let mut child = pos.clone();
                child.play_unchecked(mv);
                let (wdl, d) = if mv.is_zeroing() {
                    (exits.child(&child), 1)
                } else {
                    let (m, k) = address(child.board(), child.turn());
                    assert_eq!(m, mat);
                    (code_wdl(data[k]), 1 + data[k] as usize / 2)
                };
                match wdl {
                    Wdl::Loss => win = win.min(d),
                    Wdl::Win => loss = loss.max(d),
                    Wdl::Draw => draw = true,
                }
            }
            let expected = if win <= 100 {
                2 * win
            } else if draw || loss > 100 || win != usize::MAX {
                0
            } else {
                2 * loss + 1
            };
            assert_eq!(
                data[slot] as usize,
                expected,
                "{}",
                shakmaty::fen::Fen::from_position(&pos, shakmaty::EnPassantMode::Legal)
            );
            valid += 1;
        });
        assert_eq!(
            valid,
            data[i * PLANE..][..PLANE]
                .iter()
                .filter(|&&c| c != ILLEGAL)
                .count()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quiet_win_cancels_a_drawing_capture_shortcut() {
        let mut graph = Graph {
            values: &mut [0],
            resets: &mut [1],
            pushes: false,
            pending: vec![DRAW_ESCAPE],
            current: vec![],
            next: vec![],
        };
        graph.visit(0, 2, 1);
        assert_eq!(graph.resets[0], 1);
        graph.visit(0, 5, 1);
        assert_eq!(graph.resets[0], 0);
        assert_eq!(graph.values[0], 6);
    }

    #[test]
    #[ignore = "encodes classes twice to compare storage strategies, run in release mode"]
    fn dense_and_packets_agree() {
        use crate::generate::{
            encode,
            policy::{Encoding, Policy},
            sliders,
        };
        let base = sliders::sliders(true);
        for mat in [
            Material::new([Queen.of(White), Rook.of(Black)]),
            Material::new([Bishop.of(White); 2]),
        ] {
            let policy = Policy::for_material(mat);
            let (data, resets) = solve(mat, &base, &[], policy.pawn_rule);
            let build = |encoding| {
                let mut records = base.records().to_vec();
                records.extend(encode::class(encoding, mat, &data, &resets).unwrap());
                Tablebase::from_records(records).unwrap()
            };
            let dense = build(Encoding::Dense);
            let packets = build(Encoding::Packets(policy));
            for plane in mat.layout().planes.iter().step_by(41) {
                positions(mat, *plane, |_, _, pos| {
                    assert_eq!(packets.probe_wdl(&pos), dense.probe_wdl(&pos), "{pos:?}");
                    assert_eq!(packets.probe_dtz(&pos), dense.probe_dtz(&pos), "{pos:?}");
                });
            }
        }
    }
}
