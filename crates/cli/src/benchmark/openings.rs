//! Endgame book loading, material filters and reproducible selection.
use super::Result;
use fastrand::Rng;
use shakmaty::{CastlingMode, Chess, Color::*, Piece, Position, Role::*, fen::Fen};
use std::{path::Path, process::Command};
pub(super) const BOOK: &str = "books/UHO_endgames_4555_v2.epd.zip";

// Necessary material condition, independent of either engine's choices.
// Each missing non-pawn costs one promotion in addition to pawns retained.
fn reachable(pos: &Chess, target: &[Piece], captures_only: bool) -> bool {
    [White, Black].into_iter().any(|first| {
        [White, Black].into_iter().all(|side| {
            let color = if side == White { first } else { !first };
            let have = |role: shakmaty::Role| pos.board().by_piece(role.of(color)).count();
            let need =
                |role: shakmaty::Role| target.iter().filter(|&&p| p == role.of(side)).count();
            let promotions: usize = [Knight, Bishop, Rook, Queen]
                .into_iter()
                .map(|role| need(role).saturating_sub(have(role)))
                .sum();
            (!captures_only || promotions == 0) && have(Pawn) >= need(Pawn) + promotions
        })
    })
}

pub(super) fn read_book(
    path: &Path,
    target: Option<&[Piece]>,
    captures_only: bool,
) -> Result<Vec<Chess>> {
    if !path.is_file() {
        return Err(format!("missing {}, run mise run benchmark-setup", path.display()).into());
    }
    let out = Command::new("unzip").arg("-p").arg(path).output()?;
    if !out.status.success() {
        return Err(format!(
            "cannot extract {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let mut positions = Vec::new();
    for line in std::str::from_utf8(&out.stdout)?
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let pos = line
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        if pos.is_game_over() || pos.halfmoves() >= 100 {
            return Err(format!("finished game in book: {line}").into());
        }
        if target.is_none_or(|t| reachable(&pos, t, captures_only)) {
            positions.push(pos);
        }
    }
    Ok(positions)
}

pub(super) fn select(
    mut positions: Vec<Chess>,
    seed: u64,
    skip: usize,
    pairs: usize,
) -> Result<Vec<Chess>> {
    if skip.saturating_add(pairs) > positions.len() {
        return Err(format!(
            "requested {pairs} pairs after skipping {skip}, only {} eligible starts",
            positions.len()
        )
        .into());
    }
    Rng::with_seed(seed).shuffle(&mut positions);
    Ok(positions.into_iter().skip(skip).take(pairs).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::{material, sample};
    #[test]
    fn material_and_promotions() -> Result<()> {
        let target = material("KRPPvKRP")?;
        let fits = |name: &str, captures_only| {
            let pos = crate::positions::sample(&mut Rng::with_seed(17), &material(name).unwrap());
            reachable(&pos, &target, captures_only)
        };
        assert!(fits("KRPvKQRPP", true)); // swapped colors and extra queen
        assert!(!fits("KRPvKRP", false));
        assert!(fits("KPPPvKRP", false));
        assert!(!fits("KPPPvKRP", true));
        assert!(!fits("KPPvKRP", false)); // can't promote a required pawn
        assert!(!fits("KRRPPPPvKP", false)); // can't transfer a rook
        Ok(())
    }

    #[test]
    fn book_splits_are_reproducible_and_disjoint() -> Result<()> {
        let mut rng = Rng::with_seed(123);
        let positions: Vec<_> = (0..3)
            .map(|_| sample(&mut rng, &material("KQvK").unwrap()))
            .collect();
        let starts = |skip, pairs| select(positions.clone(), 42, skip, pairs);
        let all = starts(0, 3)?;
        assert_eq!(all[..1], starts(0, 1)?);
        assert_eq!(all[1..], starts(1, 2)?);
        assert!(!all[1..].contains(&all[0]));
        assert!(starts(2, 2).is_err());
        Ok(())
    }
}
