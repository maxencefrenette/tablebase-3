//! Per-class choices for compressed sections. The reader follows the flags
//! in each section, so tuning these defaults does not change old files.
use crate::{index::Indexed, material::Material};
use shakmaty::{Color::*, Role::*};
use std::io;

/// Solver bytes are 0 for draw, 1 for mate, 2*n for win in n and
/// 2*n+1 for loss in n. Illegal slots are free for the codec to fill.
pub const ILLEGAL: u8 = 255;

/// The format is selected before solving, since omitted wins require
/// tracking which pawn advances achieve the final outcome.
#[derive(Clone, Copy)]
pub enum Encoding {
    Dense,
    Packets(Policy),
    /// Direct row dictionary with the usual packed distances.
    Rows,
    /// Quantized WDL with exact corrections and standard packed DTZ.
    Nnue,
}
impl Encoding {
    pub fn encode<const N: usize>(
        self,
        mat: Material<N>,
        data: &[u8],
        resets: &[u64],
    ) -> io::Result<Vec<u8>>
    where
        Material<N>: Indexed<N>,
    {
        match self {
            Self::Dense => super::dense::encode(mat.key(), data),
            Self::Packets(policy) => super::packets::encode::encode(policy, mat, data, resets),
            Self::Nnue => Self::encode_nnue(mat, data, None),
            Self::Rows => super::packets::encode::rows(mat, data, resets),
        }
    }

    /// Rebuild all corrections from solver labels, including for custom models.
    pub fn encode_nnue<const N: usize>(
        mat: Material<N>,
        data: &[u8],
        model: Option<&[u8]>,
    ) -> io::Result<Vec<u8>>
    where
        Material<N>: Indexed<N>,
    {
        let wdl = super::nnue::encode(mat, data, model)?;
        let mut out = crate::format::record(mat.key(), crate::format::Kind::Nnue, &wdl);
        // Reconstructing a neural loss mask evaluates the network on every
        // legal square visited. Keep these tiles smaller than mask packets.
        const NEURAL_TILE_BUDGET: u32 = 16;
        super::packets::encode::distances(data, mat, NEURAL_TILE_BUDGET, &mut out)?;
        Ok(out)
    }

    pub fn select<const N: usize>(mat: Material<N>, dtz: bool) -> Self {
        // Small classes fit in memory. Override individual materials here.
        if N <= 2 {
            Self::Dense
        } else if !dtz {
            Self::Packets(Policy::for_material(mat, false))
        } else if mat.name() == "KQPvKQ" {
            Self::Nnue
        } else if matches!(
            mat.name().as_str(),
            "KPPvKP" | "KPPvKR" | "KRPvKP" | "KRPvKR" | "KRRvKR"
        ) {
            // Direct rows cost more space. Reserve them for common pawn
            // and rook endings where the lookup avoids repeated decoding.
            Self::Rows
        } else {
            Self::Packets(Policy::for_material(mat, true))
        }
    }
    pub fn pawn_rule(self) -> bool {
        matches!(self,Self::Packets(p) if p.pawn_rule)
    }
}

#[derive(Clone, Copy)]
pub struct Policy {
    pub sides: usize,
    pub capture_rule: bool,
    pub king_rule: bool,
    pub pawn_rule: bool,
    pub dtz_tile_budget: Option<u32>,
}

impl Policy {
    pub fn for_material<const N: usize>(mat: Material<N>, dtz: bool) -> Self {
        let bare = mat.pieces().iter().all(|p| p.color == White);
        // Keep rook endings in a single lookup. In minor-piece endings a
        // pawn advance can replace a stored win with a loss-mask lookup.
        let rooks = mat.pieces().iter().filter(|p| p.role == Rook).count();
        Self {
            sides: if bare && !dtz { 1 } else { 2 },
            capture_rule: true,
            king_rule: dtz && rooks < 2,
            pawn_rule: dtz
                && mat.pawns() != 0
                && !mat.pieces().iter().any(|p| matches!(p.role, Rook | Queen)),
            dtz_tile_budget: dtz.then(|| tile_budget(mat)),
        }
    }
}

// Predict from the winning king first and distinguish adjacent squares.
// This pays for the larger model especially when either side can push a
// pawn. Keep the smaller model for sparse losses and queen exchanges.
pub(super) fn local_distances<const N: usize>(mat: Material<N>) -> bool {
    const LOCAL: &[&str] = &[
        "KBBvKN", "KBBvKP", "KBBvKQ", "KBNvKQ", "KBPvKB", "KBPvKN", "KBPvKP", "KNNvKP", "KNNvKQ",
        "KNPvKB", "KNPvKP", "KNPvKR", "KPPvKQ", "KPPvKR", "KQPvKP", "KQRvKR", "KRBvKB", "KRBvKN",
        "KRBvKQ", "KRNvKB", "KRNvKN", "KRNvKQ", "KRPvKB", "KRPvKN", "KRPvKP", "KRPvKQ", "KRPvKR",
        "KRRvKR",
    ];
    LOCAL.contains(&mat.name().as_str())
}

// Larger tiles share more distance predictors. Limit the work per miss
// for classes that often need many non-zeroing replies at the root.
fn tile_budget<const N: usize>(mat: Material<N>) -> u32 {
    let major = |color| {
        mat.pieces()
            .iter()
            .any(|p| p.color == color && matches!(p.role, Rook | Queen))
    };
    if mat.pieces().contains(&Pawn.of(Black))
        || matches!(mat.name().as_str(), "KRPvKB" | "KRPvKN" | "KRPvKQ")
    {
        1536
    } else if major(White) && major(Black) || mat.pieces().contains(&Rook.of(White)) {
        768
    } else {
        1024
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn class_overrides() {
        let classes = Material::<3>::classes();
        let policy = |name: &str| {
            Policy::for_material(
                *classes.iter().find(|m| m.name() == name).unwrap(),
                name != "KQQQvK",
            )
        };
        let mut direct: Vec<_> = classes
            .iter()
            .filter(|&&m| matches!(Encoding::select(m, true), Encoding::Rows))
            .map(|m| m.name())
            .collect();
        direct.sort_unstable();
        assert_eq!(direct, ["KPPvKP", "KPPvKR", "KRPvKP", "KRPvKR", "KRRvKR"]);
        assert_eq!(policy("KQQQvK").sides, 1);
        assert!(policy("KPPvKB").pawn_rule);
        assert!(!policy("KRPvKR").king_rule);
        assert_eq!(policy("KQQvKQ").dtz_tile_budget, Some(768));
        assert_eq!(policy("KRPvKB").dtz_tile_budget, Some(1536));
    }
}
