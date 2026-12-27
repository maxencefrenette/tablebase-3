use shakmaty::{CastlingMode, Setup};
use shakmaty::{
    Chess,
    Color::*,
    Position,
    Role::{self, *},
    Square,
};
use std::collections::VecDeque;
use tablebase_probe::{BYTES, Tablebase, block, index, slot};

pub(super) fn positions(role: Role, mut visit: impl FnMut(usize, Chess)) {
    for extra in Square::ALL {
        let Some(b) = block(role, extra) else {
            continue;
        };
        for strong in Square::ALL {
            for weak in Square::ALL {
                if strong == weak || strong == extra || weak == extra {
                    continue;
                }
                let mut setup = Setup::empty();
                setup.board.set_piece_at(extra, role.of(White));
                setup.board.set_piece_at(strong, King.of(White));
                setup.board.set_piece_at(weak, King.of(Black));
                for turn in [White, Black] {
                    setup.turn = turn;
                    if let Ok(pos) = setup.clone().position(CastlingMode::Standard) {
                        visit(slot(b, strong, weak, turn == Black), pos);
                    }
                }
            }
        }
    }
}

/// Solve the least fixed point of positions where the stronger side can force mate.
pub fn generate() -> Tablebase {
    sliders(false)
}

pub(crate) fn sliders(distances: bool) -> Tablebase {
    let mut bits = vec![0; BYTES];
    let mut plies = vec![0; BYTES * 8];
    let mut parents = vec![Vec::<u32>::new(); BYTES * 8];
    let mut remaining = vec![0u8; BYTES * 8];
    let mut queue = VecDeque::new();

    for role in [Queen, Rook] {
        positions(role, |i, pos| {
            debug_assert_eq!(index(pos.board(), pos.turn()), Some(i));
            let moves = pos.legal_moves();
            if moves.is_empty() && pos.is_check() {
                queue.push_back(i);
            }
            // The attacker needs one winning move. The defender must
            // lose after every legal reply.
            remaining[i] = if pos.turn() == White {
                1
            } else {
                moves.len() as u8
            };
            for m in moves {
                let mut child = pos.clone();
                child.play_unchecked(m);
                // Draws still count as defensive escapes. Keep one edge per
                // move even when symmetric moves have the same destination.
                if let Some(j) = index(child.board(), child.turn()) {
                    parents[j].push(i as u32);
                }
            }
        });
    }

    while let Some(i) = queue.pop_front() {
        debug_assert!(bits[i / 8] & (1 << (i % 8)) == 0);
        bits[i / 8] |= 1 << (i % 8);
        for &parent in &parents[i] {
            let p = parent as usize;
            if remaining[p] == 0 {
                continue;
            }
            remaining[p] -= 1;
            if remaining[p] == 0 {
                plies[p] = plies[i] + 1;
                queue.push_back(p);
            }
        }
    }
    Tablebase::from_sliders(&bits, distances.then_some(&plies))
}
