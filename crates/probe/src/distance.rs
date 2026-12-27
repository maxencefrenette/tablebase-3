//! Signed distance to zeroing. Reconstruct wins from the losing children.
use crate::{Tablebase, Wdl, storage::Representation};
use shakmaty::{Board, Chess, Color, Position};
impl Tablebase {
    /// Signed distance to a pawn move, capture or checkmate. Positive favors
    /// the side to move. Use -1 for an already checkmated side.
    /// The caller applies the current halfmove count separately. Partial
    /// classes can have a distance for just one side to move. A proven
    /// WDL without a proven distance returns None (except draws, always 0).
    pub fn probe_dtz(&self, pos: &Chess) -> Option<i32> {
        let wdl = self.probe_wdl(pos).ok()?;
        // Six-piece distances describe the board without en passant.
        // A winning extra capture supersedes even an ordinary win.
        if wdl == Wdl::Win && pos.board().occupied().count() == 6 {
            for m in pos.en_passant_moves() {
                let mut child = pos.clone();
                child.play_unchecked(m);
                crate::coverage::dependency(child.board());
                if self.probe_wdl(&child).ok()? == Wdl::Loss {
                    return Some(1);
                }
            }
        }
        // An en passant capture can be the only legal defense.
        if wdl == Wdl::Loss
            && pos.legal_ep_square().is_some()
            && self.probe_board(pos.board(), pos.turn()).ok()? != Wdl::Loss
        {
            return Some(-1);
        }
        self.dtz_from_board(pos.board(), pos.turn(), wdl, || self.winning_dtz(pos))
    }

    // Four- and five-piece wins need legal successors to reconstruct the distance.
    pub(super) fn dtz_from_board(
        &self,
        board: &Board,
        turn: Color,
        wdl: Wdl,
        winning: impl FnOnce() -> Option<i32>,
    ) -> Option<i32> {
        if wdl == Wdl::Draw {
            return Some(0);
        }
        if board.occupied().count() == 6 {
            let d = i32::from(self.slice_distance(board, turn)?);
            return Some(if wdl == Wdl::Win { d } else { -d });
        }
        let (table, i) = self.locate(board, turn)?;
        let direct = match &table.repr {
            Representation::Slider { plies, .. } => Some(self.bytes(plies.as_ref()?)[i]),
            Representation::Pawn(cache) => {
                let (pawn, slot) = crate::rules::kpk::distance_key(board, turn)?;
                if pawn.to_usize() >= 48 {
                    crate::coverage::promotions()
                }
                Some(
                    cache.as_ref()?[pawn.to_usize()]
                        .get_or_init(|| crate::rules::kpk::distances(self, pawn))[slot],
                )
            }
            _ => None,
        };
        if let Some(plies) = direct {
            return Some(if wdl == Wdl::Win {
                i32::from(plies)
            } else {
                -i32::from(plies.max(1))
            });
        }
        if wdl == Wdl::Loss {
            return Some(-i32::from(self.loss_at(table, i)?.max(1)));
        }
        winning()
    }

    pub(super) fn winning_dtz(&self, pos: &Chess) -> Option<i32> {
        let (table, i) = self.locate(pos.board(), pos.turn())?;
        if let Representation::Packets(section) = &table.repr {
            section.losses.as_ref()?;
            if pos.legal_ep_square().is_none() {
                return self
                    .wins
                    .lookup(table.key, i, || u8::try_from(self.best_distance(pos)?).ok())
                    .map(i32::from);
            }
        }
        self.best_distance(pos)
    }

    fn best_distance(&self, pos: &Chess) -> Option<i32> {
        let mut best = i32::MAX;
        // An immediate reset wins in one ply. Check those first so that
        // we need no distance packets for any preceding quiet moves.
        let mut moves = pos.legal_moves();
        moves.sort_unstable_by_key(|m| !m.is_zeroing());
        for m in moves {
            let mut child = pos.clone();
            child.play_unchecked(m);
            // All remaining candidates are quiet. A two-ply win can
            // only be improved by mating. To improve on three plies the
            // defender must have no quiet reply.
            if best <= 3 {
                if child.is_checkmate() {
                    return Some(1);
                }
                if best == 2 || child.legal_moves().iter().any(|m| !m.is_zeroing()) {
                    continue;
                }
            }
            crate::coverage::dependency(child.board());
            if self.probe_wdl(&child).ok()? == Wdl::Loss {
                if m.is_zeroing() {
                    return Some(1);
                }
                let (table, i) = self.locate(child.board(), child.turn())?;
                best = best.min(1 + i32::from(self.loss_at(table, i)?));
                if best == 1 {
                    return Some(best);
                }
            }
        }
        (best != i32::MAX).then_some(best)
    }
}
