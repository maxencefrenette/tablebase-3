//! DTZ is a certificate of progress between zeroing moves. Without it,
//! regenerate WDL to distinguish cycles and wins beyond the 100-ply limit.
use super::*;
use shakmaty::{Chess, EnPassantMode, Position, fen::Fen};
use tablebase_probe::{BYTES, Wdl, index};

fn fen(pos: &Chess) -> Fen {
    Fen::from_position(pos, EnPassantMode::Legal)
}

fn positions<const N: usize>(
    mat: Material<N>,
    visit: &mut dyn FnMut(usize, Chess) -> io::Result<()>,
) -> io::Result<()>
where
    Material<N>: Indexed<N>,
{
    for (i, &plane) in mat.layout().planes.iter().enumerate() {
        let mut result = Ok(());
        retrograde::positions(mat, plane, |j, _, pos| {
            if result.is_ok() {
                result = visit(i * PLANE + j, pos)
            }
        });
        result?;
    }
    Ok(())
}

impl Target {
    fn visit(self, mut visit: impl FnMut(usize, Chess) -> io::Result<()>) -> io::Result<()> {
        match self {
            Self::Slider(m) => {
                let mut result = Ok(());
                sliders::positions(m.pieces()[0].role, |i, pos| {
                    if result.is_ok() {
                        result = visit(i, pos)
                    }
                });
                result
            }
            Self::Pair(m) => positions(m, &mut visit),
            Self::Triple(m) => positions(m, &mut visit),
            Target::Quad(_) => unreachable!("partial tables use packet verification"),
        }
    }
}

pub(super) fn regenerate(target: Target, tb: &Tablebase) -> io::Result<usize> {
    enum Reference {
        Sliders(Box<Tablebase>),
        Codes(Vec<u8>),
    }
    let reference = match target {
        Target::Slider(_) => Reference::Sliders(Box::new(sliders::generate())),
        Target::Pair(m) => Reference::Codes(solve(m, tb, &[], false).0),
        Target::Triple(m) => {
            // The solve reads WDL after one promotion. An installed child
            // already encodes quiet promotions, even without its own DTZ.
            let known = dependencies(m)
                .into_iter()
                .map(Target::Triple)
                .filter(|p| tb.has_dtz(p.key()).is_some())
                .collect();
            let complete = target.complete(tb, known)?;
            Reference::Codes(solve(m, complete.as_ref().unwrap_or(tb), &[], false).0)
        }
        Target::Quad(_) => unreachable!("partial tables use packet verification"),
    };
    let mut count = 0;
    target.visit(|i, pos| {
        let expected = match &reference {
            Reference::Sliders(base) => base.probe_wdl(&pos).map_err(io::Error::other)?,
            Reference::Codes(data) => retrograde::code_wdl(data[i]),
        };
        let got = tb.probe_wdl(&pos);
        if got != Ok(expected) {
            return Err(io::Error::other(format!(
                "{}: expected {expected:?}, got {got:?}",
                fen(&pos)
            )));
        }
        count += 1;
        Ok(())
    })?;
    Ok(count)
}

const ABSENT: i8 = i8::MIN;
const MATE: i8 = -127;

// Mate is exposed as -1, but a move delivering it costs just one ply.
// A reversible move to either signed 100 reaches the draw horizon.
fn reversible(d: i8) -> i8 {
    match d {
        MATE => 1,
        100 | -100 => 0,
        _ => -d - d.signum(),
    }
}

fn observed(tb: &Tablebase, pos: &Chess) -> io::Result<i8> {
    let d = tb.probe_dtz(pos);
    let wdl = tb.probe_wdl(pos);
    match (wdl, d) {
        (Ok(Wdl::Win), Some(n @ 1..=100)) => Ok(n as i8),
        (Ok(Wdl::Draw), Some(0)) => Ok(0),
        (Ok(Wdl::Loss), Some(-1)) if pos.is_checkmate() => Ok(MATE),
        (Ok(Wdl::Loss), Some(n @ -100..=-1)) => Ok(n as i8),
        _ => Err(io::Error::other(format!(
            "{}: invalid WDL {wdl:?}, DTZ {d:?}",
            fen(pos)
        ))),
    }
}

pub(super) fn bellman(target: Target, tb: &Tablebase) -> io::Result<usize> {
    // Cache each public probe once. Reversible moves never change material.
    let slots = match target {
        Target::Slider(_) => BYTES * 8,
        Target::Pair(m) => m.layout().len(),
        Target::Triple(m) => m.layout().len(),
        Target::Quad(_) => unreachable!("partial tables use packet verification"),
    };
    let mut distances = vec![ABSENT; slots];
    target.visit(|i, pos| {
        distances[i] = observed(tb, &pos)?;
        Ok(())
    })?;
    let mut count = 0;
    target.visit(|i, pos| {
        let mut best = None;
        for mv in pos.legal_moves() {
            let mut child = pos.clone();
            child.play_unchecked(mv);
            let value = if mv.is_zeroing() {
                // Clock reset, so even a WDL-only dependency is sufficient.
                match tb
                    .probe_wdl(&child)
                    .map_err(|e| io::Error::other(format!("{}: {e}", fen(&child))))?
                {
                    Wdl::Win => -1,
                    Wdl::Loss => 1,
                    Wdl::Draw => 0,
                }
            } else {
                let b = child.board();
                let turn = child.turn();
                let j = match target {
                    Target::Slider(_) => index(b, turn).unwrap(),
                    Target::Pair(_) => index::address::<2>(b, turn).1,
                    Target::Triple(_) => index::address::<3>(b, turn).1,
                    Target::Quad(_) => unreachable!("partial tables use packet verification"),
                };
                if distances[j] == ABSENT {
                    return Err(io::Error::other(format!(
                        "missing successor {}",
                        fen(&child)
                    )));
                }
                reversible(distances[j])
            };
            // Shortest win, then draw, then longest loss.
            let rank = |d: i8| (d.signum(), -d);
            if best.is_none_or(|old| rank(value) > rank(old)) {
                best = Some(value)
            }
        }
        let expected = best.unwrap_or(if pos.is_check() { MATE } else { 0 });
        if distances[i] != expected {
            let describe = |d: i8| {
                if d == MATE {
                    "checkmate".to_string()
                } else {
                    format!("DTZ {d}")
                }
            };
            return Err(io::Error::other(format!(
                "{}: expected {}, got {}",
                fen(&pos),
                describe(expected),
                describe(distances[i])
            )));
        }
        count += 1;
        Ok(())
    })?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_an_all_draw_slider_at_a_mate() {
        let tb = Tablebase::from_sliders(&[0; BYTES], Some(&vec![0; BYTES * 8]));
        let queen = Target::Slider(Material::new([Queen.of(shakmaty::Color::White)]));
        let err = queen.verify(&tb).unwrap_err();
        assert!(err.to_string().contains("checkmate"), "{err}");
    }

    #[test]
    fn reversible_move_respects_mate_and_horizon() {
        for (child, parent) in [
            (MATE, 1),
            (-1, 2),
            (0, 0),
            (-99, 100),
            (99, -100),
            (-100, 0),
            (100, 0),
        ] {
            assert_eq!(reversible(child), parent);
        }
    }
}
