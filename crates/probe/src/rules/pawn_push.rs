use shakmaty::{Bitboard, Board, Color, Move, Role};

/// Only single non-promoting pushes are recoverable from a loss mask.
pub fn single_push(mv: Move) -> bool {
    mv.role() == Role::Pawn
        && mv.promotion().is_none()
        && mv
            .from()
            .is_some_and(|sq| sq.to_u32().abs_diff(mv.to().to_u32()) == 8)
}
// An ordinary one-square pawn advance cannot create en passant rights
// or change the material. Its child has an exact stored loss mask.
// Double pushes and promotions always have explicit outcomes.
pub(crate) fn pawn_win(
    board: &Board,
    turn: Color,
    mut lost: impl FnMut(&Board) -> Option<bool>,
) -> Option<bool> {
    let step = if turn == Color::White { 8 } else { -8 };
    for from in board.by_color(turn) & board.pawns() {
        let to = from.offset(step)?;
        if (board.occupied() | Bitboard::BACKRANKS).contains(to) {
            continue;
        }
        let occ = (board.occupied() ^ from) | to;
        if board.attacks_to(board.king_of(turn)?, !turn, occ).any() {
            continue;
        }
        let mut child = board.clone();
        child.discard_piece_at(from);
        child.set_piece_at(to, Role::Pawn.of(turn));
        if lost(&child)? {
            return Some(true);
        }
    }
    Some(false)
}
