//! For a winning rook, Stockfish ranks a quiet root move by the DTZ of
//! its child. Store just the bishop side to move. Pawn moves and captures
//! reset the clock and need only the child's WDL. Bishop color cannot
//! change until a capture, so each color can be budgeted independently.

use super::{Slice, codec, solve::rows};

use std::io;

pub(super) struct Distances {
    dark: bool,
    plies: Vec<u8>,
}

impl Distances {
    pub fn new(dark: bool) -> Self {
        Self {
            dark,
            plies: vec![0; 64 * rows::<2>()],
        }
    }

    // Each position becomes decisive at most once per extreme game. A
    // distance is certified only if it first becomes decisive on the same
    // wave in both. Zero is deliberately unavailable, even for known WDL.
    pub fn wave(&mut self, world: usize, d: u8, changes: impl Iterator<Item = u64>) {
        for (i, mut bits) in changes.enumerate() {
            while bits != 0 {
                let v = &mut self.plies[i * 64 + bits.trailing_zeros() as usize];
                if world == 0 {
                    *v = d;
                } else if *v != d {
                    *v = 0;
                }
                bits &= bits - 1;
            }
        }
    }

    pub fn encode(&self, data: &Slice) -> io::Result<Vec<u8>> {
        codec::encode_distances(|i| {
            let bishop = shakmaty::Square::new((i >> 1 & 63) as u32);
            if i & 1 == 0 || bishop.is_dark() != self.dark {
                return None;
            }
            let base = (i >> 1) * 64;
            let mut packet = [u8::MAX; 4096];
            for (wk, row) in data[1][base..base + 64].iter().enumerate() {
                let [a, b] = row.value;
                let mut bits = (a.win & b.win) | (a.loss & b.loss);
                while bits != 0 {
                    let bk = bits.trailing_zeros() as usize;
                    packet[wk * 64 + bk] = if row.terminal >> bk & 1 != 0 {
                        1
                    } else {
                        self.plies[(base + wk) * 64 + bk]
                    };
                    bits &= bits - 1;
                }
            }
            Some(packet)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_outcomes_can_have_different_distances() {
        let mut d = Distances {
            dark: true,
            plies: vec![0; 64],
        };
        d.wave(0, 1, [3].into_iter());
        d.wave(0, 100, [1 << 63].into_iter());
        d.wave(1, 1, [1].into_iter());
        d.wave(1, 3, [2].into_iter());
        d.wave(1, 100, [1 << 63].into_iter());
        assert_eq!(d.plies[0], 1);
        assert_eq!(d.plies[1], 0);
        assert_eq!(d.plies[63], 100);
    }
}
