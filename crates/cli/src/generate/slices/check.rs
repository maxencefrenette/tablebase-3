//! Independent legal-move check of the interval recurrence. Verify both
//! endpoint games, even in locations that will not be stored.
use super::*;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Position, Setup, fen::Fen};
use solve::Boundary;
use tablebase_probe::{Wdl, rules};

fn read(r: &solve::Row, w: usize, bit: u64) -> Wdl {
    assert_ne!(r.valid & bit, 0);
    if r.value[w].win & bit != 0 {
        Wdl::Win
    } else if r.value[w].loss & bit != 0 {
        Wdl::Loss
    } else {
        Wdl::Draw
    }
}
fn row<const N: usize>(fixed: Fixed<N>, pos: &Chess) -> (usize, u64) {
    let b = pos.board();
    let mut extra = b.occupied() ^ b.kings();
    for p in fixed.squares {
        extra.discard(p);
    }
    let mut index = 0;
    for side in [White, Black] {
        if let Some(sq) = (extra & b.by_color(side)).single_square() {
            index = index * 64 + sq.to_usize();
        }
    }
    (
        index * 64 + b.king_of(White).unwrap().to_usize(),
        1 << b.king_of(Black).unwrap().to_usize(),
    )
}

pub(super) fn sample<const N: usize>(
    tb: &Tablebase,
    fixed: Fixed<N>,
    prior: &Map<N>,
    data: &Slice,
    boundary: &Boundary,
) {
    let seed = fixed
        .squares
        .iter()
        .fold(0u64, |k, s| k * 64 + s.to_usize() as u64);
    let mut rng = fastrand::Rng::with_seed(0x369c1b00 + seed);
    let queen = fixed.pieces.iter().position(|p| p.role == Queen);
    for (s, turn) in [White, Black].into_iter().enumerate() {
        for line in &data[s] {
            let [better, worse] = [line.value[s], line.value[1 - s]];
            assert_eq!(
                worse.win & !better.win | better.loss & !worse.loss,
                0,
                "inverted interval"
            );
            for v in line.value {
                assert_eq!(v.win & v.loss | (v.win | v.loss) & !line.valid, 0)
            }
        }
        for _ in 0..solve::rows::<N>() / 64 {
            let i = rng.usize(..solve::rows::<N>());
            let bk = Square::new(rng.u32(..64));
            let bit = 1 << bk.to_usize();
            let mut setup = Setup::empty();
            setup.turn = turn;
            setup.board = fixed.board();
            fixed.place(&mut setup.board, i);
            setup.board.set_piece_at(bk, King.of(Black));
            if setup.board.occupied().count() != 6 {
                continue;
            }
            let Ok(pos) = setup.position::<Chess>(CastlingMode::Standard) else {
                continue;
            };
            let moves = pos.legal_moves();
            if pos.is_checkmate() {
                assert_ne!(
                    data[s][i].terminal & bit,
                    0,
                    "checkmate must be a loss at ply zero"
                );
            }
            // The optimistic promotion bound is the meet of the
            // defender's best captures after all four promotions. Check
            // each certificate even if minimax could stop at an earlier win.
            if queen.is_none() {
                for &mv in moves.iter().filter(|m| m.is_promotion() && !m.is_capture()) {
                    let mut pair = fixed.squares;
                    pair[fixed
                        .squares
                        .iter()
                        .position(|&sq| Some(sq) == mv.from())
                        .unwrap()] = mv.to();
                    let bound = read(&prior[&pair][1 - s][i], s, bit);
                    if bound == Wdl::Loss {
                        continue;
                    }
                    let mut child = pos.clone();
                    child.play_unchecked(mv);
                    let saved = child
                        .legal_moves()
                        .into_iter()
                        .filter(|m| m.is_capture())
                        .any(|reply| {
                            let mut ending = child.clone();
                            ending.play_unchecked(reply);
                            match tb.probe_wdl(&ending).unwrap() {
                                Wdl::Loss => true,
                                Wdl::Draw => bound == Wdl::Draw,
                                Wdl::Win => false,
                            }
                        });
                    assert!(
                        saved,
                        "unsupported promotion bound {}",
                        Fen::from_position(&child, EnPassantMode::Legal)
                    );
                }
            }
            for w in 0..2 {
                if queen.is_some_and(|j| fixed.pieces[j].color == [White, Black][w]) {
                    continue;
                }
                let phantom = queen.is_some_and(|j| fixed.pieces[j].color == turn);
                let mut best = if moves.is_empty() && !pos.is_check() && !phantom {
                    Wdl::Draw
                } else {
                    Wdl::Loss
                };
                for mv in &moves {
                    let mut child = pos.clone();
                    child.play_unchecked(*mv);
                    let result = if mv.is_capture() {
                        tb.probe_wdl(&child).unwrap()
                    } else if mv.role() == Pawn {
                        let mut pair = fixed.squares;
                        let j = fixed
                            .squares
                            .iter()
                            .position(|&sq| Some(sq) == mv.from())
                            .unwrap();
                        pair[j] = mv.to();
                        if let Some(next) = prior.get(&pair) {
                            rules::with_ep(&child, |c| {
                                if c.board().occupied().count() == 5 {
                                    tb.probe_wdl(c)
                                } else {
                                    Ok(read(&next[1 - s][i], w, bit))
                                }
                            })
                            .unwrap()
                        } else {
                            assert!(mv.is_promotion() && queen.is_some());
                            if w == s { Wdl::Loss } else { Wdl::Win }
                        }
                    } else if queen.is_some_and(|j| mv.from() == Some(fixed.squares[j])) {
                        continue;
                    } else {
                        let (j, mask) = row(fixed, &child);
                        if boundary[w][1 - s].get(j).is_some_and(|v| v & mask != 0) {
                            Wdl::Draw
                        } else {
                            read(&data[1 - s][j], w, mask)
                        }
                    };
                    match result {
                        Wdl::Loss => {
                            best = Wdl::Win;
                            break;
                        }
                        Wdl::Draw => best = Wdl::Draw,
                        Wdl::Win => (),
                    }
                }
                assert_eq!(
                    read(&data[s][i], w, bit),
                    best,
                    "world {w} {}",
                    Fen::from_position(&pos, EnPassantMode::Legal)
                );
            }
        }
    }
}
