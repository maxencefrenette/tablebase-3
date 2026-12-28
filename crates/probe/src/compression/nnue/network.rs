//! KQPvKQ feature order and integer arithmetic are part of the archive format.
use crate::format::invalid;
use std::io;

const INPUTS: usize = 2864;
const H: usize = 96;
const D: usize = 32;
const MID: usize = INPUTS * H;
const HEAD: usize = MID + D * H + 4 * D;
pub(super) const WEIGHTS: usize = HEAD + 3 * D + 12;

fn distance(a: usize, b: usize) -> usize {
    (a % 8).abs_diff(b % 8).max((a / 8).abs_diff(b / 8))
}

fn features(i: usize, [p, q, r]: [usize; 3]) -> [usize; 25] {
    let w = i / 64 % 64;
    let b = i % 64;
    let squares = [w, b, p, q, r];
    let mut f = [0; 25];
    let mut base = 0;
    let mut n = 0;
    let mut put = |index, width| {
        debug_assert!(index < width);
        f[n] = base + index;
        n += 1;
        base += width;
    };
    for s in squares {
        put(s, 64);
    }
    // Relative displacements in a 15 by 15 grid.
    let expand = |s: usize| s + 7 * (s / 8);
    for (a, &x) in squares.iter().enumerate() {
        for &y in &squares[a + 1..] {
            put(112 + expand(x) - expand(y), 225);
        }
    }
    let side = i / 4096 % 2;
    put(side, 2);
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
    let occ = squares.into_iter().fold(0u64, |m, s| m | (1 << s));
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
    f
}

const OFFSETS: [i32; 16] = [
    -100000, -4096, -2304, -1536, -1024, -640, -384, -192, 0, 192, 384, 640, 1024, 1536, 2304,
    100000,
];

pub(super) struct Network {
    mid_bias: [i32; D],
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
        Ok(Self {
            mid_bias,
            head_bias,
        })
    }

    #[inline]
    pub fn scores(&self, data: &[u8], i: usize, extra: [usize; 3]) -> [i32; 3] {
        let mut acc = [0i16; H];
        for k in features(i, extra) {
            let row = &data[k * H..][..H];
            for j in 0..H {
                acc[j] += row[j] as i8 as i16;
            }
        }
        for x in &mut acc {
            *x = (*x).max(0);
        }
        let mut hidden = [0i16; D];
        for (a, value) in hidden.iter_mut().enumerate() {
            let row = &data[MID + a * H..][..H];
            let mut sum = self.mid_bias[a];
            for j in 0..H {
                sum += i32::from(acc[j]) * i32::from(row[j] as i8);
            }
            *value = ((sum + 32) >> 6).clamp(0, 32767) as i16;
        }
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
        let bias = data[WEIGHTS + (i >> 12)] as usize;
        logits[1] += OFFSETS[bias % 16];
        logits[2] += OFFSETS[bias / 16];
        logits
    }
}
