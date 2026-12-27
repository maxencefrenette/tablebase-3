//! Filter the sorted material runs first, then decode only sampled starts.
use super::Result;
pub(super) use crate::book::BOOK;
use crate::book::Book;
use fastrand::Rng;
use shakmaty::{Chess, Color::*, Piece, Role::*};
use std::{collections::HashMap, path::Path};

pub(super) enum Openings {
    Replay(Vec<Chess>),
    Fishtest(Book),
}
impl Openings {
    pub fn len(&self) -> usize {
        match self {
            Self::Replay(v) => v.len(),
            Self::Fishtest(b) => b.len(),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) enum Promotions {
    #[default]
    All,
    Queens,
    None,
}

fn material_counts(pieces: &[Piece]) -> [usize; 10] {
    std::array::from_fn(|i| {
        let piece =
            [Pawn, Knight, Bishop, Rook, Queen][i % 5].of(if i < 5 { White } else { Black });
        pieces.iter().filter(|&&p| p == piece).count()
    })
}

// Captures can discard material. Each missing officer costs a pawn,
// separately for each side and allowing either color orientation.
fn reachable(have: [usize; 10], need: [usize; 10], mode: Promotions) -> bool {
    [false, true].into_iter().any(|swap| {
        [0, 5].into_iter().all(|i| {
            let j = if swap { 5 - i } else { i };
            let mut cost = need[j];
            for k in 1..5 {
                let missing = need[j + k].saturating_sub(have[i + k]);
                if missing > 0
                    && !matches!(mode, Promotions::All)
                    && !(matches!(mode, Promotions::Queens) && k == 4)
                {
                    return false;
                }
                cost += missing;
            }
            have[i] >= cost
        })
    })
}

pub(super) fn read_book(
    path: &Path,
    target: Option<&[Piece]>,
    mode: Promotions,
) -> Result<Openings> {
    let need = target.map(material_counts);
    Ok(Openings::Fishtest(Book::open(path, |m| {
        need.is_none_or(|n| reachable(m.map(usize::from), n, mode))
    })?))
}

// Sparse Fisher-Yates. The prefix is independent of requested sample size.
// Preserve the historical in-memory shuffle for replay logs.
pub(super) fn select(
    positions: Openings,
    seed: u64,
    skip: usize,
    pairs: usize,
) -> Result<Vec<Chess>> {
    let n = positions.len();
    if skip > n || pairs > n - skip {
        return Err(format!(
            "requested {pairs} pairs after skipping {skip}, only {n} eligible starts"
        )
        .into());
    }
    let mut rng = Rng::with_seed(seed);
    match positions {
        Openings::Replay(mut v) => {
            rng.shuffle(&mut v);
            Ok(v.into_iter().skip(skip).take(pairs).collect())
        }
        Openings::Fishtest(book) => {
            let mut swaps = HashMap::new();
            let mut indices = Vec::with_capacity(pairs);
            for i in 0..skip + pairs {
                let j = rng.usize(i..n);
                let first = swaps.remove(&i).unwrap_or(i);
                let drawn = if i == j {
                    first
                } else {
                    swaps.insert(j, first).unwrap_or(j)
                };
                if i >= skip {
                    indices.push(drawn)
                }
            }
            book.sample(&indices)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::{material, sample};
    #[test]
    fn material_and_promotions() -> Result<()> {
        let target = material("KRPPvKRP")?;
        let fits = |name: &str, captures_only| {
            reachable(
                material_counts(&material(name).unwrap()),
                material_counts(&target),
                if captures_only {
                    Promotions::None
                } else {
                    Promotions::All
                },
            )
        };
        assert!(fits("KRPvKQRPP", true)); // swapped colors and extra queen
        assert!(!fits("KRPvKRP", false));
        assert!(fits("KPPPvKRP", false));
        assert!(!fits("KPPPvKRP", true));
        assert!(!fits("KPPvKRP", false)); // can't promote a required pawn
        assert!(!fits("KRRPPPPvKP", false)); // can't transfer a rook
        let have = material_counts(&material("KPPvKP")?);
        for (class, ok) in [
            ("KQvKP", true),
            ("KNvKP", false),
            ("KBvKP", false),
            ("KRvKP", false),
        ] {
            assert_eq!(
                reachable(have, material_counts(&material(class)?), Promotions::Queens),
                ok
            );
        }
        Ok(())
    }

    #[test]
    fn book_splits_are_reproducible_and_disjoint() -> Result<()> {
        let mut rng = Rng::with_seed(123);
        let positions: Vec<_> = (0..3)
            .map(|_| sample(&mut rng, &material("KQvK").unwrap()))
            .collect();
        let starts = |skip, pairs| select(Openings::Replay(positions.clone()), 42, skip, pairs);
        let all = starts(0, 3)?;
        assert_eq!(all[..1], starts(0, 1)?);
        assert_eq!(all[1..], starts(1, 2)?);
        assert!(!all[1..].contains(&all[0]));
        assert!(starts(2, 2).is_err());
        Ok(())
    }
}
