use crate::{Tablebase, Wdl};
use shakmaty::{Bitboard, Board, Color, Role, attacks};
// A bare king cannot win. It draws by stalemate or by escaping into a
// draw after one move. Quiet moves stay in the same non-king formation.
pub(crate) fn bare_king(
    tb: &Tablebase,
    board: &Board,
    turn: Color,
    uniform: Option<Wdl>,
    quiet: impl Fn(&Board) -> Option<Wdl>,
) -> Option<Wdl> {
    let from = board.king_of(turn)?;
    let occupied = board.occupied() ^ from;
    let mut attacked = Bitboard::EMPTY;
    for sq in occupied {
        attacked |= attacks::attacks(sq, board.piece_at(sq)?, occupied);
    }
    let mut moves = attacks::king_attacks(from) & !attacked;
    if moves.is_empty() && !attacked.contains(from) {
        return Some(Wdl::Draw);
    }
    // If every legal strong-side turn in this formation has the
    // same result, all quiet escapes can be checked at once.
    if let Some(value) = uniform {
        if value == Wdl::Draw && (moves & !occupied).any() {
            return Some(Wdl::Draw);
        }
        moves &= occupied;
    }
    let mut child = board.clone();
    child.discard_piece_at(from);
    for to in moves {
        let capture = child.remove_piece_at(to);
        child.set_piece_at(to, Role::King.of(turn));
        let result = if capture.is_some() {
            crate::coverage::dependency(&child);
            tb.probe_board(&child, !turn).ok()?
        } else {
            quiet(&child)?
        };
        if result == Wdl::Draw {
            return Some(Wdl::Draw);
        }
        child.discard_piece_at(to);
        if let Some(p) = capture {
            child.set_piece_at(to, p);
        }
    }
    Some(Wdl::Loss)
}
