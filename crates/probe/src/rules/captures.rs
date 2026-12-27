use crate::{Tablebase, Wdl};
use shakmaty::{Bitboard, Board, Color, Role};
// A class may omit wins (and, without distances, draws) that can be
// achieved immediately by capturing into a smaller class. The stored
// answer is then a lower bound. Include every legal capture promotion.
pub(crate) fn captures(tb: &Tablebase, board: &Board, turn: Color, mut value: Wdl) -> Option<Wdl> {
    use Role::{Bishop, King, Knight, Pawn, Queen, Rook};
    let occ = board.occupied();
    for to in board.by_color(!turn) & !board.kings() {
        for from in board.attacks_to(to, turn, occ) {
            let mut child = board.clone();
            let moving = child.remove_piece_at(from)?;
            child.discard_piece_at(to);
            let king = if moving.role == King {
                to
            } else {
                board.king_of(turn)?
            };
            // The destination stays occupied. Test king safety after
            // clearing the origin, including pins and discovered attacks.
            if child.attacks_to(king, !turn, occ ^ from).any() {
                continue;
            }
            let roles = if moving.role == Pawn && Bitboard::BACKRANKS.contains(to) {
                &[Queen, Rook, Bishop, Knight][..]
            } else {
                std::slice::from_ref(&moving.role)
            };
            for &role in roles {
                child.set_piece_at(to, role.of(turn));
                crate::coverage::dependency(&child);
                match tb.probe_board(&child, !turn).ok()? {
                    Wdl::Loss => return Some(Wdl::Win),
                    Wdl::Draw => value = Wdl::Draw,
                    Wdl::Win => (),
                }
            }
        }
    }
    Some(value)
}
