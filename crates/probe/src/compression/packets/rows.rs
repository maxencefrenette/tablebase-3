//! Direct access to a pair of 64-bit rows for hot five-man classes.
//! Each packet covers both kings for a fixed formation and turn, in
//! solver order. The first mask contains all losses. The second stores
//! wins except those recovered by the capture rule.
//!
//! A 28-byte entry gives a 30-bit offset, two bits of king and square
//! order (zero in older tables), and three bitmaps. Bit i of each
//! change map marks a change after row i. The third map picks out runs
//! encoded by a one-byte index into the 256 most frequent eligible words.
//! Other runs store a 24-bit byte offset into an overlapping dictionary.
//! Layout: all entries, all run codes, then the hot and ordinary words.
use crate::{
    Wdl,
    format::packet::{Plane, SIDE, invalid},
};
use std::io;

const ENTRY: usize = 28;
const START: usize = (1 << 30) - 1;
const HOT: usize = 256;
const LIMIT: usize = 1 << 24;

pub(crate) struct Rows {
    dictionary: usize,
}

#[inline]
fn word(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

#[inline]
fn mask(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

#[inline]
fn offset(code: usize, short: bool) -> usize {
    if short {
        8 * (code & 255)
    } else {
        code & (LIMIT - 1)
    }
}

impl Rows {
    pub(crate) fn load(data: &[u8], packets: usize) -> io::Result<Self> {
        let mut pos = packets.checked_mul(ENTRY).ok_or_else(invalid)?;
        let entries = data.get(..pos).ok_or_else(invalid)?;
        let mut required = HOT * 8;
        for entry in entries.as_chunks::<ENTRY>().0 {
            let losses = mask(&entry[4..]);
            let wins = mask(&entry[12..]);
            if word(entry) & START != pos || (losses | wins) >> 63 != 0 {
                return Err(invalid());
            }
            let mut shorts = mask(&entry[20..]);
            for _ in 0..2 + losses.count_ones() + wins.count_ones() {
                // At the last code this read can extend into the dictionary.
                let code = word(data.get(pos..pos + 4).ok_or_else(invalid)?);
                let short = shorts & 1 != 0;
                required = required.max(offset(code, short) + 8);
                pos += if short { 1 } else { 3 };
                shorts >>= 1;
            }
            if shorts != 0 {
                return Err(invalid());
            }
        }
        let size = data.len().checked_sub(pos).ok_or_else(invalid)?;
        if !(required..=LIMIT).contains(&size) {
            return Err(invalid());
        }
        Ok(Self { dictionary: pos })
    }

    #[inline]
    fn row(&self, data: &[u8], start: usize, shorts: u64, run: u32) -> u64 {
        // Only the first 64 runs have short codes. Later runs count every
        // set bit in the map, then read the normal three-byte code.
        let bit = 1u64.checked_shl(run).unwrap_or(0);
        let skipped = (shorts & bit.wrapping_sub(1)).count_ones();
        let pos = start + (3 * run - 2 * skipped) as usize;
        let index = offset(word(&data[pos..]), shorts & bit != 0);
        mask(&data[self.dictionary + index..])
    }

    #[inline]
    pub(crate) fn lookup(&self, data: &[u8], i: usize) -> Wdl {
        let entry = &data[i / SIDE * ENTRY..][..ENTRY];
        let address = word(entry);
        let start = address & START;
        let (row, bit) = super::coordinates(i & 63, (i >> 6) & 63, (address >> 30) as u8);
        let losses = mask(&entry[4..]);
        let wins = mask(&entry[12..]);
        let shorts = mask(&entry[20..]);
        let before = (1u64 << row) - 1;
        let first = (losses & before).count_ones();
        let second = 1 + losses.count_ones() + (wins & before).count_ones();
        let bit = 1u64 << bit;
        let loss = self.row(data, start, shorts, first) & bit;
        let win = self.row(data, start, shorts, second) & bit;
        if loss != 0 {
            Wdl::Loss
        } else if win != 0 {
            Wdl::Win
        } else {
            Wdl::Draw
        }
    }

    // DTZ indexes only legal losses. Reconstruct the first mask on a
    // distance cache miss and use the ordinary legality filter.
    pub(crate) fn losses(&self, data: &[u8], packet: usize) -> Plane {
        let entry = &data[packet * ENTRY..];
        let address = word(entry);
        let mut pos = address & START;
        let mut shorts = mask(&entry[20..]);
        let mut ends = mask(&entry[4..]) | (1 << 63);
        let mut rows = [0; 64];
        let mut i = 0;
        while ends != 0 {
            let end = ends.trailing_zeros() as usize + 1;
            let short = shorts & 1 != 0;
            let index = offset(word(&data[pos..]), short);
            rows[i..end].fill(mask(&data[self.dictionary + index..]));
            pos += if short { 1 } else { 3 };
            shorts >>= 1;
            i = end;
            ends &= ends - 1;
        }
        super::orient(&mut rows, (address >> 30) as u8);
        rows
    }
}

#[cfg(feature = "encode")]
use std::collections::HashMap;

#[cfg(feature = "encode")]
pub(super) fn encode(packets: impl Iterator<Item = (u8, [Plane; 2])>) -> io::Result<Vec<u8>> {
    let mut entries = Vec::new();
    let mut codes = Vec::new();
    let mut ids = HashMap::new();
    let mut words = Vec::new();
    let mut freq = Vec::new();
    for (order, packet) in packets {
        let start = codes.len();
        let changes = packet.map(|plane| {
            let mut changes = 0u64;
            for (i, &row) in plane.iter().enumerate() {
                if i != 0 {
                    if plane[i - 1] == row {
                        continue;
                    }
                    changes |= 1 << (i - 1);
                }
                let id = *ids.entry(row).or_insert_with(|| {
                    words.push(row);
                    freq.push(0u32);
                    (words.len() - 1) as u32
                });
                if codes.len() - start < 64 {
                    freq[id as usize] += 1;
                }
                codes.push(id);
            }
            changes
        });
        entries.push((order, changes));
    }
    drop(ids);
    let (dictionary, offsets) = pack(&words);
    if dictionary.len() + HOT * 8 > LIMIT {
        return Err(invalid());
    }
    // Frequency ties follow first use, independent of hash iteration.
    let mut order: Vec<_> = (0..words.len()).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(freq[i]), i));
    order.truncate(HOT);
    let mut hot = vec![None; words.len()];
    for (code, &id) in order.iter().enumerate() {
        hot[id] = Some(code as u8);
    }
    let mut out = vec![0; entries.len() * ENTRY];
    out.reserve(3 * codes.len() + HOT * 8 + dictionary.len());
    let mut codes = codes.into_iter();
    for (i, (order, [losses, wins])) in entries.into_iter().enumerate() {
        if out.len() > START || order >= 4 {
            return Err(invalid());
        }
        let start = out.len() as u32 | (order as u32) << 30;
        let mut shorts = 0u64;
        let runs = 2 + losses.count_ones() + wins.count_ones();
        for run in 0..runs {
            let id = codes.next().unwrap() as usize;
            if run < 64
                && let Some(code) = hot[id]
            {
                shorts |= 1 << run;
                out.push(code);
            } else {
                let offset = offsets[id] + (HOT * 8) as u32;
                out.extend_from_slice(&offset.to_le_bytes()[..3]);
            }
        }
        let entry = &mut out[i * ENTRY..][..ENTRY];
        entry[..4].copy_from_slice(&start.to_le_bytes());
        entry[4..12].copy_from_slice(&losses.to_le_bytes());
        entry[12..20].copy_from_slice(&wins.to_le_bytes());
        entry[20..].copy_from_slice(&shorts.to_le_bytes());
    }
    let end = out.len() + HOT * 8;
    for i in order {
        out.extend_from_slice(&words[i].to_le_bytes());
    }
    out.resize(end, 0);
    out.extend(dictionary);
    Ok(out)
}

// Greedily concatenate chains of words, longest overlaps first. The
// opposite endpoint of each chain allows a constant-time cycle check.
// The traversal order is fixed by first use, never by hash iteration.
#[cfg(feature = "encode")]
fn pack(words: &[u64]) -> (Vec<u8>, Vec<u32>) {
    let n = words.len();
    let mut other: Vec<_> = (0..n).collect();
    let mut next = vec![(n, 0); n];
    let mut head = vec![true; n];
    let mut link = vec![n; n];
    let mut prefixes = HashMap::with_capacity(n);
    for k in (1..8).rev() {
        let low = (1u64 << (8 * k)) - 1;
        prefixes.clear();
        for (i, w) in words.iter().enumerate() {
            if head[i] {
                link[i] = prefixes.insert(w & low, i).unwrap_or(n);
            }
        }
        for (i, w) in words.iter().enumerate() {
            if next[i].0 != n {
                continue;
            }
            let Some(first) = prefixes.get_mut(&(w >> (64 - 8 * k))) else {
                continue;
            };
            let a = other[i];
            // Pop a matching head, skipping the start of our own chain.
            let j = if *first == a { link[a] } else { *first };
            if j == n {
                continue;
            }
            let b = other[j];
            let rest = link[j];
            if *first == a {
                link[a] = rest;
            } else {
                *first = rest;
            }
            other[a] = b;
            other[b] = a;
            next[i] = (j, k);
            head[j] = false;
        }
    }
    let mut offsets = vec![0; n];
    let mut dict = Vec::new();
    for (i, &start) in head.iter().enumerate() {
        if !start {
            continue;
        }
        let (mut j, mut overlap) = (i, 0);
        while j != n {
            offsets[j] = (dict.len() - overlap) as u32;
            dict.extend_from_slice(&words[j].to_le_bytes()[overlap..]);
            (j, overlap) = next[j];
        }
    }
    (dict, offsets)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{
        compression::Encoding,
        format::{self, Kind},
        material::Material,
    };

    #[test]
    fn solver_rows_follow_the_king_and_turn_indices() {
        let mat = Material::<3>::classes()
            .into_iter()
            .find(|m| m.name() == "KRPvKR")
            .unwrap();
        // One formation is enough to exercise both turns, including the
        // transition between bit 63 and bit 0 of successive rows.
        let data: Vec<_> = (0..2 * SIDE).map(|i| (i % 3) as u8).collect();
        let records = Encoding::select(mat).encode(mat, &data, &[0; 128]).unwrap();
        let mut reader = format::records(&records);
        let wdl = reader.next().unwrap().unwrap();
        assert_eq!(wdl.kind, Kind::Rows);
        assert_eq!(reader.next().unwrap().unwrap().kind, Kind::Distances);
        let payload = &records[wdl.payload];
        let table = Rows::load(payload, 2).unwrap();
        for (i, &value) in data.iter().enumerate() {
            let expected = [Wdl::Draw, Wdl::Loss, Wdl::Win][value as usize];
            assert_eq!(table.lookup(payload, i), expected);
        }
    }

    #[test]
    fn all_orders_preserve_both_king_coordinates_and_dtz_losses() {
        let loss: Plane = std::array::from_fn(|i| 0x9010_0004_2000_0100u64.rotate_left(i as u32));
        let win: Plane = std::array::from_fn(|i| 0x0720_a000_0052_0000u64.rotate_right(i as u32));
        let data = encode((0..4).map(|order| {
            let mut masks = [loss, win];
            for mask in &mut masks {
                crate::format::packet::orient(mask, order);
            }
            (order, masks)
        }))
        .unwrap();
        let rows = Rows::load(&data, 4).unwrap();
        for packet in 0..4 {
            assert_eq!(rows.losses(&data, packet), loss);
            for i in 0..SIDE {
                let bit = 1 << (i / 64);
                let expected = if loss[i % 64] & bit != 0 {
                    Wdl::Loss
                } else if win[i % 64] & bit != 0 {
                    Wdl::Win
                } else {
                    Wdl::Draw
                };
                assert_eq!(rows.lookup(&data, packet * SIDE + i), expected);
            }
        }
    }

    #[test]
    fn short_codes_stop_after_run_63() {
        let loss = std::array::from_fn(|i| 1 << i);
        let win = std::array::from_fn(|i| 1 << (63 - i));
        let mut data = encode([(0, [loss, win])].into_iter()).unwrap();
        let rows = Rows::load(&data, 1).unwrap();
        assert_eq!(mask(&data[20..]), !0);
        assert_eq!(rows.losses(&data, 0), loss);
        for i in 0..SIDE {
            let (x, y) = (i & 63, i >> 6);
            let expected = if x == y {
                Wdl::Loss
            } else if x + y == 63 {
                Wdl::Win
            } else {
                Wdl::Draw
            };
            assert_eq!(rows.lookup(&data, i), expected);
        }
        // The first long code points past the end of the dictionary.
        data[ENTRY + 64..ENTRY + 67].fill(255);
        assert!(Rows::load(&data, 1).is_err());
    }

    #[test]
    fn dictionary_round_trip_and_validation() {
        let runs = std::array::from_fn(|i| 0x0102030405060708u64.rotate_left((i / 3 * 8) as u32));
        let packets = [[[0; 64], [!0; 64]], [runs, [0; 64]], [[!0; 64], runs]];
        let data = encode(packets.into_iter().map(|p| (0, p))).unwrap();
        assert_eq!(data, encode(packets.into_iter().map(|p| (0, p))).unwrap());
        let n = packets.len();
        let table = Rows::load(&data, n).unwrap();
        for (i, [loss, _]) in packets.into_iter().enumerate() {
            assert_eq!(table.losses(&data, i), loss);
        }
        assert!(Rows::load(&data[..n * ENTRY - 1], n).is_err());
        for offset in [0, 11, 19, 27] {
            let mut bad = data.clone();
            bad[offset] = 255;
            assert!(Rows::load(&bad, n).is_err());
        }
    }
}
