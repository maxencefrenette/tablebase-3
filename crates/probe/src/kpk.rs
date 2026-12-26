//! Exact KPvK rules, normalized to a white pawn. Only the defending king
//! can move for Black, so one pass over its destinations suffices.
use super::*;
use shakmaty::{
    Bitboard,
    attacks::{king_attacks, pawn_attacks},
};

// Geometric bands around one file or rank. These do not depend on
// piece placement or WDL. Radius zero is just the file/rank itself.
const fn bands<const N: usize>(unit: u64, stride: u32) -> [[Bitboard; 8]; N] {
    let mut masks = [[Bitboard(0); 8]; N];
    let mut center = 0;
    while center < N {
        let mut radius = 0;
        while radius < 8 {
            let mut j = 0usize;
            while j < 8 {
                if j.abs_diff(center) <= radius {
                    masks[center][radius].0 |= unit << (j as u32 * stride);
                }
                j += 1;
            }
            radius += 1;
        }
        center += 1;
    }
    masks
}
const FILES: [[Bitboard; 8]; 4] = bands(0x0101010101010101, 1);
const RANKS: [[Bitboard; 8]; 8] = bands(255, 8);

/// Evaluate KPvK directly from the color and pawn bitboards. The caller
/// supplies a legal position consisting only of kings and pawns.
/// Returns None for material other than one pawn and one king per side.
#[inline]
pub(super) fn probe_kpk(
    white: Bitboard,
    black: Bitboard,
    pawns: Bitboard,
    turn: Color,
) -> Option<Wdl> {
    let pawn = pawns.single_square()?;
    if (pawns & Bitboard::BACKRANKS).any() {
        return None;
    }
    let wk = (white & !pawns).single_square()?;
    let bk = (black & !pawns).single_square()?;
    let owner = if (white & pawns).any() { White } else { Black };
    let (strong, weak) = if owner == White { (wk, bk) } else { (bk, wk) };
    // XOR the rank and file bits to orient the pawn toward rank eight
    // and fold files e-h onto d-a.
    let flip =
        (if owner == Black { 56 } else { 0 }) | (if pawn.file().to_usize() >= 4 { 7 } else { 0 });
    let normalize = |s: Square| Square::new(s.to_u32() ^ flip);
    let p = normalize(pawn);
    let w = normalize(strong);
    let b = normalize(weak);

    // Reduce both turns to White-to-move positions. For Black, test all
    // legal destinations in parallel before examining the close races.
    let defending = turn != owner;
    let legal = king_attacks(b) & !king_attacks(w) & !pawn_attacks(White, p);
    let candidates = if defending {
        legal
    } else {
        Bitboard::from_square(b)
    };

    // Exception to the square rule: Ka8 cannot get out of its pawn's way
    // against Kc7/c8. Use bitwise booleans to avoid unpredictable branches.
    let trapped = (p == Square::A7)
        & (w == Square::A8)
        & (candidates.contains(Square::C7) | candidates.contains(Square::C8));
    let steps = (8 - rank(p)).min(5) as usize;
    let files = &FILES[p.file().to_usize()];
    let inside = candidates & files[steps] & RANKS[7][steps];
    let wf = (file(w) - file(p)).abs();
    let wr = rank(w) - rank(p);
    let w1 = dist(wf, wr - 1);
    // A defender reaching the stop square two moves ahead draws.
    // rank(p) is the zero-based index of the next rank.
    let radius = (w1 - 2).max(0) as usize;
    let blockade = inside & files[radius] & RANKS[rank(p) as usize][radius];

    // A distant defender cannot stop a supported pawn. Keep all files
    // for rook pawns and seventh-rank positions with stalemate tactics.
    let limit = if (file(p) == 0) | (rank(p) == 7) {
        7
    } else {
        w1.min(dist(wf, wr - 2))
    };
    let possible = inside & files[limit as usize];
    let drawn = candidates.is_empty()
        | candidates.contains(p)
        | trapped
        | (blockade.any() & (w1 >= 2) & (rank(p) != 7));
    let best = if defending { Wdl::Loss } else { Wdl::Win };
    // Skip the slow path without branching on the outcome.
    let check = if drawn { Bitboard(0) } else { possible };
    if check.into_iter().any(|to| !wins(p, w, to)) {
        return Some(Wdl::Draw);
    }
    Some(if drawn { Wdl::Draw } else { best })
}

fn file(s: Square) -> i8 {
    s.file().to_usize() as i8
}
fn rank(s: Square) -> i8 {
    s.rank().to_usize() as i8 + 1
}

// King distance to a square on the pawn's file.
fn dist(files: i8, ranks: i8) -> i8 {
    files.max(ranks.abs())
}

// White to move. File offsets are absolute, ranks are signed relative
// to the pawn. w1/b1 and w2/b2 measure the kings' distances to the
// first and second squares ahead of the pawn respectively.
fn wins(p: Square, w: Square, b: Square) -> bool {
    let r = rank(p);
    let rook = file(p) == 0;
    let bf = (file(b) - file(p)).abs();
    let to_promotion = dist(bf, 8 - rank(b));

    let wf = (file(w) - file(p)).abs();
    let wr = rank(w) - r;
    let br = rank(b) - r;
    let files = (file(w) - file(b)).abs();
    let opposition = files == 0 && br == wr + 2;
    let wp = dist(wf, wr);
    let bp = dist(bf, br);

    if rook {
        // Black can hold the corner or beat White to it.
        if to_promotion <= 1 || dist(wf, 8 - rank(w)) > to_promotion + 1 {
            return false;
        }
    } else {
        // On the seventh Black is either on the promotion square or
        // beside the pawn. The diagonal approach can cause stalemate.
        if r == 7 {
            return wp <= 2 && (wr + br).abs() <= 1 && !(files == 1 && br == 1 && wr == -1);
        }
        // Key squares and direct opposition.
        if wf <= 1 {
            if wr == 2 && r < 5 {
                return true;
            }
            if wr == 1 {
                return r >= 5 || !opposition;
            }
        }
    }

    // Race to the stop square and the square beyond it.
    let w1 = dist(wf, wr - 1);
    let b1 = dist(bf, br - 1);

    let w2 = dist(wf, wr - 2);
    let b2 = dist(bf, br - 2);

    // Close races. These inequalities were derived from the retrograde
    // oracle and are valid only after the cases above have been removed.
    let lead = wr - br;
    let span = wf + bf;
    let advance = wr + br;
    let separation = dist(files, lead);
    // Distance to the nearest seventh-rank square one file off the pawn.
    let shoulder = dist((wf - 1).abs(), 7 - rank(w));
    if rook {
        if b2 <= wf {
            if rank(b) <= 3 {
                return lead <= 3 && (w2 <= b1 || r == 2);
            }
            if br <= 0 {
                return w1 <= bp && lead <= 3;
            }
            return r >= 6 && shoulder < to_promotion;
        }
        if shoulder + 2 <= to_promotion {
            if wp <= bp + 1 {
                return span > 2 || br <= 0 || to_promotion > 4;
            }
            return r == 2 && (span > 2 || rank(b) <= 3);
        }
        if lead <= -2 {
            return r >= 6 && advance > 1;
        }
        if span <= 2 {
            return br <= 0 && wr > 0 && span == 2;
        }
        return wp <= b2 + 1;
    }

    if w2 > b2 + 1 {
        if r <= 5 {
            return br <= 0 && advance > -3 && (bf <= files || bf > wf);
        }
        return w1 <= bf + 1 && (separation > 2 || span <= 3);
    }
    // Kings approaching on separate files.
    if files >= 2 {
        if w2 <= bf + 1 {
            if lead > 2 {
                return r == 2 || wp <= b1 + 1;
            }
            // A b-pawn can stalemate the defender in the corner.
            if p == Square::B6 && b == Square::A8 && w == Square::C6 {
                return false;
            }
            return r <= 5 || advance <= 3 || w1 <= b1 || file(p) > 1;
        }
        if b2 < wf {
            return r >= 5 && lead < 0;
        }
        if advance <= 4 {
            return w2 > bp;
        }
        return w1 + 2 <= bp || bf + 1 >= wf;
    }

    // Kings on the same or adjacent files.
    if advance > 4 {
        return lead <= 0
            || if bf <= wf {
                rank(w) <= 6 && separation > 2
            } else {
                r == 2 || lead <= 2
            };
    }
    if separation > 3 {
        return r >= 5 && w2 <= b1;
    }
    if br > 2 {
        return !opposition || r >= 5;
    }
    if shoulder > to_promotion {
        return false;
    }
    if w1 <= bp {
        if rank(w) <= 4 {
            return rank(b) >= 7;
        }
        if advance <= 3 {
            return w1 == bp;
        }
        return r == 2;
    }
    if r == 2 {
        return wr + 4 > bp;
    }
    rank(b) >= 7 && r >= 6
}

// WDL remains entirely rule-based. To choose moves, solve just the king
// maneuvers for the current pawn square, once in memory. A winning push
// terminates this graph, so no other pawn square's distances are needed.
pub(super) fn distance_key(board: &Board, turn: Color) -> Option<(Square, usize)> {
    let pawn = board.pawns().single_square()?;
    let side = board.color_at(pawn)?;
    let flip =
        (if side == Black { 56 } else { 0 }) | (if pawn.file().to_usize() >= 4 { 7 } else { 0 });
    let norm = |sq: Square| Square::new(sq.to_u32() ^ flip);
    let king = |c| norm(board.king_of(c).unwrap()).to_usize();
    Some((
        norm(pawn),
        (king(side) * 64 + king(!side)) * 2 + usize::from(turn != side),
    ))
}

fn distance_index(pos: &Chess) -> usize {
    let k = |c| pos.board().king_of(c).unwrap().to_usize();
    (k(White) * 64 + k(Black)) * 2 + usize::from(pos.turn() == Black)
}

pub(super) fn distances(tb: &Tablebase, pawn: Square) -> Vec<u8> {
    use shakmaty::{CastlingMode, Setup};
    use std::collections::VecDeque;
    const N: usize = 64 * 64 * 2;
    let mut plies = vec![0; N];
    let mut queue = VecDeque::new();
    let mut remaining = vec![0u8; N];
    let mut parents = vec![Vec::<u16>::new(); N];
    // The caller normalizes to an upward-moving pawn.
    for w in Square::ALL {
        for b in Square::ALL {
            if w == pawn || b == pawn || w.distance(b) <= 1 {
                continue;
            }
            let mut setup = Setup::empty();
            setup.board.set_piece_at(w, King.of(White));
            setup.board.set_piece_at(b, King.of(Black));
            setup.board.set_piece_at(pawn, Pawn.of(White));
            for turn in [White, Black] {
                setup.turn = turn;
                let Ok(pos) = setup.clone().position::<Chess>(CastlingMode::Standard) else {
                    continue;
                };
                if tb.probe_wdl(&pos) != Ok(if turn == White { Wdl::Win } else { Wdl::Loss }) {
                    continue;
                }
                let i = distance_index(&pos);
                let moves = pos.legal_moves();
                remaining[i] = if turn == White { 1 } else { moves.len() as u8 };
                for m in moves {
                    let mut child = pos.clone();
                    child.play_unchecked(m);
                    if m.role() == Pawn {
                        if tb.probe_wdl(&child) == Ok(Wdl::Loss) {
                            remaining[i] = 0;
                            plies[i] = 1;
                            queue.push_back(i);
                            break;
                        }
                    } else {
                        parents[distance_index(&child)].push(i as u16);
                    }
                }
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        for &p in &parents[i] {
            let p = p as usize;
            if remaining[p] != 0 {
                remaining[p] -= 1;
                if remaining[p] == 0 {
                    plies[p] = plies[i] + 1;
                    queue.push_back(p);
                }
            }
        }
    }
    plies
}
