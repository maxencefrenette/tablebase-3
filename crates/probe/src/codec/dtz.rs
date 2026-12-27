//! Encode just the losing squares. Nearby king placements predict both
//! the distance itself and the distribution of the remaining errors.
use super::{Decoder, Directory, Material, Models, Plane, SIDE, invalid};
use crate::index::Indexed;
use shakmaty::{Bitboard, Color::*, Role, Square, attacks};
use std::io;

pub const SYMBOLS: usize = 105;
pub const PACKED: u8 = 15;
pub const SPLIT: u8 = 11;

/// Constant distances have no coded tiles. Other packets have 1 to 16.
pub fn tiles(tag: u8) -> usize {
    if tag < SPLIT { 0 } else { 1 << (PACKED - tag) }
}
pub const KEYS: usize = 6 * 6 * 6 * 4 * 4 * 4 * 4;

#[derive(Clone, Copy)]
pub struct Neighbors([u8; 5]);

impl Neighbors {
    // A small decision table selects one of the distributions learned
    // for this material. The more nearby distances agree, the cheaper
    // predicting one of them tends to be.
    pub fn key(self) -> usize {
        let [a, b, c, d, e] = self.0;
        // Each lookup is a six-way comparison with the first neighbor:
        // absent, equal, lower by two, lower, higher by two, higher.
        static RELATIVE: [[u8; 102]; 102] = {
            let mut table = [[0; 102]; 102];
            let mut x = 0;
            while x < 102 {
                let mut y = 1;
                while y < 102 {
                    table[x][y] = if x == y {
                        1
                    } else if y + 2 == x {
                        2
                    } else if y < x {
                        3
                    } else if x + 2 == y {
                        4
                    } else {
                        5
                    };
                    y += 1;
                }
                x += 1;
            }
            table
        };
        let bucket = |v: u8| usize::from(v > 0) + usize::from(v > 3) + usize::from(v > 7);
        let relative = &RELATIVE[a as usize];
        let pattern = usize::from(relative[b as usize])
            + 6 * usize::from(relative[c as usize])
            + 36 * usize::from(relative[d as usize]);
        let matched = usize::from(b == c) + 2 * usize::from(b == d);
        let diagonal = usize::from(a == e && e != 0) + 2 * usize::from(b == e && e != 0);
        pattern + 216 * (matched + 4 * (bucket(a) + 4 * (bucket(b) + 4 * diagonal)))
    }

    fn reference(self) -> u8 {
        self.0[..4].iter().copied().find(|&x| x != 0).unwrap_or(3)
    }

    pub fn symbol(self, value: u8) -> u8 {
        if let Some(i) = self.0[..4].iter().position(|&x| x == value) {
            i as u8
        } else {
            4 + (value + 101 - self.reference()) % 101
        }
    }
    fn recover(self, symbol: u8) -> Option<u8> {
        match symbol {
            0..=3 => Some(self.0[symbol as usize]).filter(|&x| x != 0),
            4..=104 => Some(1 + (symbol - 4 + self.reference() - 1) % 101),
            _ => None,
        }
    }
}

// Each subdivision halves one king's board. Alternate kings, first
// splitting ranks and then files, to keep nearby placements together.
fn subdivisions(count: usize) -> (usize, usize) {
    let black = 1 << (count.ilog2() / 2);
    (count / black, black)
}

fn tile_of(i: usize, count: usize) -> usize {
    let (white, black) = subdivisions(count);
    let region = |sq: usize, parts| match parts {
        1 => 0,
        2 => sq / 32,
        _ => 2 * (sq / 32) + (sq % 8) / 4,
    };
    region(i / 64, white) * black + region(i % 64, black)
}

/// Visit one tile up to the supplied row limit. Zero denotes an absent
/// neighbor, one denotes mate. Keep the nearest previous loss along each
/// of the four king coordinates.
pub fn walk(
    rows: &[u64],
    count: usize,
    tile: usize,
    mut visit: impl FnMut(usize, Neighbors) -> Option<u8>,
) -> Option<()> {
    let (white, black) = subdivisions(count);
    let mask = match black {
        1 => !0,
        2 => (u32::MAX as u64) << ((tile % 2) * 32),
        _ => 0x0f0f_0f0fu64 << ((tile % 2) * 4 + (tile / 2 % 2) * 32),
    };
    let tile = tile / black;
    let w = if white == 4 { 4 } else { 8 };
    let h = if white == 1 { 8 } else { 4 };
    let start = (tile * w / 8) * h * 8 + (tile * w % 8);
    let mut columns = [0; 64];
    let mut ranks = [0; 512];
    let mut prev = [0u8; 65];
    for y in 0..h {
        for dx in 0..w {
            let r = start + 8 * y + dx;
            let mut left = 0;
            let mut above = [0; 8];
            let Some(row) = rows.get(r) else {
                return Some(());
            };
            let mut bits = row & mask;
            let mut current = [0u8; 65];
            while bits != 0 {
                let x = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let i = r * 64 + x;
                let n = Neighbors([columns[x], left, ranks[i % 512], above[i % 8], prev[x]]);
                let v = visit(i, n)?;
                current[x + 1] = v;
                left = v;
                columns[x] = v;
                ranks[i % 512] = v;
                above[i % 8] = v;
            }
            prev = current;
        }
    }
    Some(())
}

pub(crate) struct Distances {
    directory: Directory,
    keys: Vec<u8>,
    models: Models,
}

impl Distances {
    pub fn load(data: &[u8], count: usize) -> io::Result<Self> {
        let (directory, mut header) = Directory::load(data, count, KEYS + 256 * 512)?;
        if directory.entries.windows(2).any(|p| {
            let tiled = (p[0] & 15) >= u32::from(SPLIT);
            tiled != (p[0] >> 4 != p[1] >> 4)
        }) {
            return Err(invalid());
        }
        let model = header.get(KEYS..).ok_or_else(invalid)?;
        let count = model.len() / 512;
        if count == 0 || count > 256 || header[..KEYS].iter().any(|&v| v as usize >= count) {
            return Err(invalid());
        }
        let models = Models::load(model, count)?;
        header.truncate(KEYS);
        header.shrink_to_fit();
        Ok(Self {
            directory,
            keys: header,
            models,
        })
    }
}

// Transpose the two king coordinates by exchanging square blocks
// of 32, 16, ..., 1 bits. Dense losses are common in won endings.
fn transpose_plane(rows: &mut Plane) {
    let mut mask = u32::MAX as u64;
    for shift in [32, 16, 8, 4, 2, 1] {
        for pair in rows.chunks_exact_mut(2 * shift) {
            let (a, b) = pair.split_at_mut(shift);
            for (x, y) in a.iter_mut().zip(b) {
                let swap = ((*x >> shift) ^ *y) & mask;
                *x ^= swap << shift;
                *y ^= swap;
            }
        }
        mask ^= mask << (shift / 2);
    }
}

// The WDL coder gives unreachable slots whichever value compresses best.
// Remove them before decoding the loss stream. In a split five-man class
// only White can give double check, and Black has just one non-king.
pub(crate) fn legal_losses<const N: usize>(
    mat: Material<N>,
    packet: usize,
    raw: &Plane,
    transpose: bool,
) -> Plane
where
    Material<N>: Indexed<N>,
{
    let plane = mat.layout().planes[packet / 2];
    let extra = plane.extra;
    let pieces = extra.into_iter().collect::<Bitboard>();
    let mut out = *raw;
    if transpose {
        transpose_plane(&mut out);
    }
    let black = packet % 2 == 1;
    for wk in Square::ALL {
        let row = &mut out[wk.to_usize()];
        if *row == 0 {
            continue;
        }
        if pieces.contains(wk) {
            *row = 0;
            continue;
        }
        let occ = pieces | wk;
        let mut targets = Bitboard(*row) & !(occ | attacks::king_attacks(wk));
        let mut first = None;
        for (sq, piece) in extra.into_iter().zip(mat.0) {
            if !black && piece.color == Black {
                continue;
            }
            let attacks = attacks::attacks(sq, piece, occ);
            if !black {
                targets &= !attacks;
            } else if piece.color == Black {
                if attacks.contains(wk) {
                    targets &= attacks::between(sq, wk);
                }
            } else {
                let step = matches!(piece.role, Role::Pawn | Role::Knight);
                if let Some((from, other, both_steps)) = first {
                    let checks = attacks & other;
                    targets &= if step && both_steps {
                        !checks
                    } else {
                        !(checks & attacks::ray(sq, from))
                    };
                } else {
                    first = Some((sq, attacks, step));
                }
            }
        }
        if plane.symmetries != 0 {
            for bk in targets {
                if [wk, bk] > crate::index::canonical([wk, bk], plane.symmetries) {
                    targets ^= bk;
                }
            }
        }
        *row = targets.0;
    }
    out
}

// Every tile except the last is prefixed by its byte length. Most
// lengths fit in one byte. A 255 continues the length in the next byte.
fn tile_bytes(mut packet: &[u8], count: usize, part: usize) -> Option<&[u8]> {
    for j in 0..count - 1 {
        let mut len = 0;
        loop {
            let (&n, rest) = packet.split_first()?;
            packet = rest;
            len += n as usize;
            if n != 255 {
                break;
            }
        }
        let (tile, rest) = packet.split_at_checked(len)?;
        if j == part {
            return Some(tile);
        }
        packet = rest;
    }
    Some(packet)
}

// Independent tiles let a batch of nearby probes share both the loss
// mask and the decoded distances without scanning a whole dense packet.
struct Entry {
    key: usize,
    stamp: u64,
    decoded: [u8; 16],
    rows: Plane,
    values: [u8; SIDE],
}

impl Entry {
    fn new() -> Self {
        Self {
            key: usize::MAX,
            stamp: 0,
            decoded: [0; 16],
            rows: [0; 64],
            values: [0; SIDE],
        }
    }

    fn read(
        &mut self,
        dist: &Distances,
        data: &[u8],
        tag: u8,
        key: usize,
        i: usize,
        losses: impl FnOnce() -> Option<Plane>,
    ) -> Option<u8> {
        if self.key != key {
            self.rows = losses()?;
            self.decoded = [0; 16];
            self.key = key;
        }
        // Non-loss cells can still contain values from a previous packet.
        if self.rows[i / 64] >> (i % 64) & 1 == 0 {
            return None;
        }
        let count = tiles(tag);
        let part = tile_of(i, count);
        if i / 64 >= self.decoded[part] as usize {
            let bytes = tile_bytes(data, count, part)?;
            let mut decoder = Decoder::new(bytes, &dist.models)?;
            // Most new tiles are needed only once. Decode through the
            // requested row first. A later miss fills the entire tile.
            let end = if self.decoded[part] == 0 {
                i / 64 + 1
            } else {
                64
            };
            walk(&self.rows[..end], count, part, |j, n| {
                let v = n.recover(decoder.read(dist.keys[n.key()]))?;
                self.values[j] = v;
                Some(v)
            })?;
            if end == 64 && !decoder.done() {
                return None;
            }
            self.decoded[part] = end as u8;
        }
        self.values[i].checked_sub(1)
    }
}

const SETS: usize = 256;
const WAYS: usize = 4;

pub(crate) struct Cache {
    slots: Vec<Entry>,
    clock: u64,
}
impl Default for Cache {
    fn default() -> Self {
        Self {
            slots: (0..SETS * WAYS).map(|_| Entry::new()).collect(),
            clock: 0,
        }
    }
}

impl Cache {
    pub fn lookup<const N: usize>(
        &mut self,
        dist: &Distances,
        data: &[u8],
        mat: Material<N>,
        i: usize,
        losses: impl FnOnce() -> Option<Plane>,
    ) -> Option<u8>
    where
        Material<N>: Indexed<N>,
    {
        let packet = i / SIDE;
        let (tag, data) = dist.directory.packet(data, packet);
        if data.is_empty() {
            return tag.checked_sub(1);
        }
        if tag < SPLIT {
            return None;
        }
        self.clock += 1;
        let key = (mat.key() << 18) | packet;
        let idx = (key as u32).wrapping_mul(0x9e3779b1) >> (32 - SETS.ilog2());
        let set = &mut self.slots[idx as usize * WAYS..][..WAYS];
        let entry = set
            .iter_mut()
            .min_by_key(|entry| if entry.key == key { 0 } else { 1 + entry.stamp })?;
        entry.stamp = self.clock;
        entry.read(dist, data, tag, key, i % SIDE, losses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{CastlingMode, Chess, Role::*, Setup};

    #[test]
    fn distances_round_trip_through_neighbors() {
        for n in [
            Neighbors([0; 5]),
            Neighbors([1, 2, 3, 4, 5]),
            Neighbors([101, 0, 99, 0, 101]),
            Neighbors([0, 101, 101, 99, 101]),
        ] {
            assert!(n.key() < KEYS);
            for d in 1..=101 {
                let symbol = n.symbol(d);
                assert!((symbol as usize) < SYMBOLS);
                assert_eq!(n.recover(symbol), Some(d));
            }
            assert_eq!(n.recover(105), None);
        }
        assert_eq!(Neighbors([0; 5]).recover(0), None);
    }

    #[test]
    fn tile_walks_cover_the_mask_once() {
        let rows = std::array::from_fn(|i| 0xa501_ff00_1ee7_2244u64.rotate_left(i as u32));
        for tag in SPLIT..=PACKED {
            let count = tiles(tag);
            let mut visited = [0; 64];
            for part in 0..count {
                walk(&rows, count, part, |i, n| {
                    assert_eq!(tile_of(i, count), part);
                    let bit = 1 << (i % 64);
                    assert_eq!(visited[i / 64] & bit, 0);
                    visited[i / 64] |= bit;
                    let d = (i % 101) as u8 + 1;
                    n.recover(n.symbol(d))
                })
                .unwrap();
            }
            assert_eq!(visited, rows);
        }
    }

    #[test]
    fn repeated_queries_use_the_tile_prefix_and_evict_old_distances() {
        // Symbol 4 copies the reference distance (3 with no neighbors).
        let mut model = [0; 512];
        model[8..10].copy_from_slice(&(super::super::TOTAL as u16).to_le_bytes());
        let dist = Distances {
            directory: Directory {
                entries: vec![],
                start: 0,
            },
            keys: vec![0; KEYS],
            models: Models::load(&model, 1).unwrap(),
        };
        let mut entry = Entry::new();
        let packet = &[0];
        assert_eq!(
            entry.read(&dist, packet, PACKED, 1, 127, || Some([!0; 64])),
            Some(2)
        );
        assert_eq!(entry.decoded[0], 2);
        assert_eq!(
            entry.read(&dist, packet, PACKED, 1, 0, || unreachable!()),
            Some(2)
        );
        assert_eq!(entry.decoded[0], 2);
        assert_eq!(
            entry.read(&dist, packet, PACKED, 1, 130, || unreachable!()),
            Some(2)
        );
        assert_eq!(entry.decoded[0], 64);
        assert_eq!(
            entry.read(&dist, packet, PACKED, 2, 130, || Some([0; 64])),
            None
        );
    }

    #[test]
    fn tile_lengths_use_continuations_and_an_implicit_last_tile() {
        let mut bytes = vec![0, 254];
        bytes.extend([1; 254]);
        bytes.extend([255, 0]);
        bytes.extend([2; 255]);
        bytes.extend([3; 511]);
        for (i, len) in [0, 254, 255, 511].into_iter().enumerate() {
            assert_eq!(tile_bytes(&bytes, 4, i).unwrap(), vec![i as u8; len]);
        }
        assert_eq!(tile_bytes(&[255], 2, 0), None);
        assert_eq!(tile_bytes(&[2, 0], 2, 1), None);
    }

    #[test]
    fn loss_mask_tracks_legal_king_pairs_in_both_orders() {
        // Include diagonal symmetry, non-blockable double checks, pins
        // and sliding checks that the defending king can interpose against.
        for pieces in [
            [Knight.of(White), Knight.of(White), Rook.of(Black)],
            [Pawn.of(White), Pawn.of(Black), Rook.of(White)],
            [Queen.of(White), Bishop.of(White), Queen.of(Black)],
        ] {
            let mat = Material::new(pieces);
            let planes = &mat.layout().planes;
            let symmetric = planes.iter().position(|p| p.symmetries != 0).unwrap_or(0);
            for idx in [symmetric, planes.len() / 3] {
                let plane = planes[idx];
                let mut setup = Setup::empty();
                for (sq, piece) in plane.extra.into_iter().zip(mat.0) {
                    setup.board.set_piece_at(sq, piece);
                }
                for (turn, color) in [White, Black].into_iter().enumerate() {
                    setup.turn = color;
                    let mut expected = [0u64; 64];
                    for wk in !setup.board.occupied() {
                        setup.board.set_piece_at(wk, King.of(White));
                        for bk in !setup.board.occupied() {
                            let pair = [wk, bk];
                            if pair > crate::index::canonical(pair, plane.symmetries) {
                                continue;
                            }
                            setup.board.set_piece_at(bk, King.of(Black));
                            if setup
                                .clone()
                                .position::<Chess>(CastlingMode::Standard)
                                .is_ok()
                            {
                                expected[wk.to_usize()] |= 1 << bk.to_usize();
                            }
                            setup.board.discard_piece_at(bk);
                        }
                        setup.board.discard_piece_at(wk);
                    }
                    let packet = idx * 2 + turn;
                    assert_eq!(legal_losses(mat, packet, &[!0; 64], false), expected);
                    let mut rotated = [0u64; 64];
                    for (i, &mask) in expected.iter().enumerate() {
                        for sq in Bitboard(mask) {
                            rotated[sq.to_usize()] |= 1 << i;
                        }
                    }
                    assert_eq!(legal_losses(mat, packet, &rotated, true), expected);
                }
            }
        }
    }
}
