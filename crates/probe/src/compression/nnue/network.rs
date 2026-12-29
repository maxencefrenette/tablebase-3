//! Material feature order and integer arithmetic are part of the archive format.
use crate::{format::invalid, material::Material};
use shakmaty::{Bitboard, Color::*, Role::*, Square, attacks};
use std::io;

pub const INPUTS: usize = 2864;
pub const H: usize = 96;
pub const D: usize = 32;
const MID: usize = INPUTS * H;
const HEAD: usize = MID + D * H + 4 * D;
pub(super) const WEIGHTS: usize = HEAD + 3 * D + 12;

fn distance(a: usize, b: usize) -> usize {
    (a % 8).abs_diff(b % 8).max((a / 8).abs_diff(b / 8))
}

/// Active embedding indices in canonical material order. Training and
/// inference share this implementation, including the original queen features.
pub fn features<const N: usize>(
    mat: Material<N>,
    i: usize,
    extra: [usize; N],
    f: &mut [u16; 25],
) -> &[u16] {
    assert!((1..=4).contains(&N));
    let w = i / 64 % 64;
    let b = i % 64;
    let mut all = [w, b, 0, 0, 0, 0];
    all[2..2 + N].copy_from_slice(&extra);
    let squares = &all[..2 + N];
    let mut base = 0;
    let mut n = 0;
    let mut put = |index, width| {
        debug_assert!(index < width);
        f[n] = (base + index) as u16;
        n += 1;
        base += width;
    };
    for &s in squares {
        put(s, 64);
    }
    // Relative displacements in a 15 by 15 grid.
    let expand = |s: usize| s + 7 * (s / 8);
    for (a, &x) in squares.iter().enumerate() {
        // Four extras would exceed the embedding budget with all 15
        // pairs. Keep the nine displacements involving either king.
        if N == 4 && a >= 2 {
            break;
        }
        for &y in &squares[a + 1..] {
            put(112 + expand(x) - expand(y), 225);
        }
    }
    let side = i / 4096 % 2;
    put(side, 2);
    let occ = squares.iter().fold(0u64, |m, &s| m | (1 << s));
    if mat.pieces().as_slice() != [Pawn.of(White), Queen.of(White), Queen.of(Black)] {
        // Which pieces can each non-king attack? Include king proximity
        // separately so the same schema works for leapers and sliders.
        for (piece, s) in mat.pieces().into_iter().zip(extra) {
            let hits = attacks::attacks(Square::new(s as u32), piece, Bitboard(occ)).0;
            let mask = squares.iter().enumerate().fold(0, |mask, (j, &sq)| {
                mask | (((hits >> sq) as usize & 1) << j)
            });
            put(mask, 1 << squares.len());
            put(
                usize::from(distance(w, s) <= 1) + 2 * usize::from(distance(b, s) <= 1),
                4,
            );
        }
        debug_assert!(base <= INPUTS);
        return &f[..n];
    }
    let (p, q, r) = (extra[0], extra[1], extra[2]);
    let goal = 56 + p % 8;
    let push = p + 8;
    let tempo = 1 - side;
    put(8 + distance(b, goal) - (7 - p / 8).min(5) + tempo, 17);
    for s in [p, push, goal] {
        put(8 + distance(w, s) - distance(b, s) - tempo, 17);
    }
    let near = |a, b| usize::from(distance(a, b) <= 1);
    put(
        near(w, p)
            + 2 * near(b, p)
            + 4 * near(w, push)
            + 8 * near(b, push)
            + 16 * usize::from(b == push)
            + 32 * usize::from(w == push),
        64,
    );

    for (queen, other) in [(q, r), (r, q)] {
        let attacks = shakmaty::attacks::queen_attacks(
            shakmaty::Square::new(queen as u32),
            shakmaty::Bitboard(occ),
        )
        .0;
        let hit = |s: usize| (attacks >> s) as usize & 1;
        put(
            hit(w) + 2 * hit(b) + 4 * hit(p) + 8 * hit(other) + 16 * hit(push) + 32 * hit(goal),
            64,
        );
        put(
            near(queen, w) + 2 * near(queen, b) + 4 * near(p, w) + 8 * near(p, b),
            16,
        );
    }
    debug_assert_eq!(base, INPUTS);
    &f[..n]
}

pub(super) const OFFSETS: [i32; 16] = [
    -100000, -4096, -2304, -1536, -1024, -640, -384, -192, 0, 192, 384, 640, 1024, 1536, 2304,
    100000,
];

pub(super) struct Network {
    mid_bias: [i32; D],
    mid: Box<[[i16; D]; H]>,
    head_bias: [i32; 3],
}

impl Network {
    pub fn load(data: &[u8]) -> io::Result<Self> {
        let read = |i| i32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        let mid_bias = std::array::from_fn(|i| read(HEAD - 4 * D + 4 * i));
        let head_bias = std::array::from_fn(|i| read(WEIGHTS - 12 + 4 * i));
        // Even with maximal int8 weights both dot products fit in 29 bits.
        if mid_bias
            .iter()
            .chain(&head_bias)
            .any(|x| x.unsigned_abs() > 1 << 29)
        {
            return Err(invalid());
        }
        // Transpose and widen the 3 KiB hidden matrix once. Each input can
        // then update all 32 outputs in parallel without horizontal sums.
        let mid = Box::new(std::array::from_fn(|j| {
            std::array::from_fn(|k| data[MID + k * H + j] as i8 as i16)
        }));
        Ok(Self {
            mid,
            mid_bias,
            head_bias,
        })
    }

    #[inline]
    pub fn raw<const N: usize>(
        &self,
        data: &[u8],
        mat: Material<N>,
        i: usize,
        extra: [usize; N],
    ) -> [i32; 3] {
        let mut acc = [0i16; H];
        for &index in features(mat, i, extra, &mut [0; 25]) {
            let k = usize::from(index);
            let row = &data[k * H..][..H];
            for j in 0..H {
                acc[j] += row[j] as i8 as i16;
            }
        }
        let mut sums = self.mid_bias;
        // Accumulate four inputs per pass over the output vector.
        const _: () = assert!(H.is_multiple_of(4));
        for (xs, rows) in acc
            .as_chunks::<4>()
            .0
            .iter()
            .zip(self.mid.as_chunks::<4>().0)
        {
            let [a, b, c, d] = xs.map(|x| i32::from(x.max(0)));
            for j in 0..D {
                sums[j] += a * rows[0][j] as i32
                    + b * rows[1][j] as i32
                    + c * rows[2][j] as i32
                    + d * rows[3][j] as i32;
            }
        }
        let hidden = sums.map(|sum| ((sum + 32) >> 6).clamp(0, 32767) as i16);
        let mut logits = self.head_bias;
        for (a, value) in logits.iter_mut().enumerate() {
            let row = &data[HEAD + a * D..][..D];
            for j in 0..D {
                *value += i32::from(hidden[j]) * i32::from(row[j] as i8);
            }
        }
        if i & 4096 != 0 {
            logits.swap(1, 2);
        }
        logits
    }
    #[inline]
    pub fn scores<const N: usize>(
        &self,
        data: &[u8],
        mat: Material<N>,
        i: usize,
        extra: [usize; N],
    ) -> [i32; 3] {
        let mut logits = self.raw(data, mat, i, extra);
        let bias = data[WEIGHTS + (i >> 12)] as usize;
        logits[1] += OFFSETS[bias % 16];
        logits[2] += OFFSETS[bias / 16];
        logits
    }
}
