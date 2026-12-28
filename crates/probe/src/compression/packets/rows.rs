//! Direct access to a pair of 64-bit rows for hot five-man classes.
//! Each packet covers both kings for a fixed formation and turn, in
//! solver order. The first mask contains all losses. The second stores
//! wins except those recovered by the capture rule.
//!
//! A 28-byte entry holds a byte offset, two bits of square order
//! and three bitmaps. The first two mark the last row of each run,
//! except the implicit end at row 63. The third marks runs stored as
//! indices into a dictionary. Run codes follow the entries, followed by
//! dictionary words.
//!
//! Rows (legacy, memory mapped) uses one-byte indices for popular
//! words and three-byte offsets into an overlapping dictionary otherwise.
//! ZstdRows uses 16-bit indices or verbatim 64-bit words. Leave offsets
//! zero on disk, then rebuild once on load. This keeps repeated rows
//! visible to Zstandard while preserving direct access during search.
use crate::{
    Wdl,
    format::packet::{Plane, SIDE, invalid},
};
use std::io;

const ENTRY: usize = 28;
const START: usize = (1 << 30) - 1;
const HOT: usize = 1 << 16;
const LEGACY_HOT: usize = 256;
const LIMIT: usize = 1 << 24;

pub(crate) struct Rows {
    dictionary: usize,
    expanded: Option<Box<[u8]>>,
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
    // Decode once at load time to keep direct access during search.
    pub(crate) fn compressed(data: &[u8], packets: usize) -> io::Result<Self> {
        let size = zstd::zstd_safe::get_frame_content_size(data)
            .ok()
            .flatten()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid)?;
        let entries = packets.checked_mul(ENTRY).ok_or_else(invalid)?;
        // At most 128 literal runs and at least two short codes per packet.
        let bound = |n| {
            packets
                .checked_mul(ENTRY + n)
                .and_then(|n| n.checked_add(HOT * 8))
                .ok_or_else(invalid)
        };
        if !(bound(4)?..=bound(128 * 8)?).contains(&size) {
            return Err(invalid());
        }
        let mut bytes = zstd::bulk::decompress(data, size)?;
        if bytes.len() != size {
            return Err(invalid());
        }
        let mut pos = entries;
        for entry in bytes[..entries].as_chunks_mut::<ENTRY>().0 {
            let flags = word(entry);
            let losses = mask(&entry[4..]);
            let wins = mask(&entry[12..]);
            let shorts = mask(&entry[20..]);
            let runs = 2 + losses.count_ones() + wins.count_ones();
            if flags & START != 0
                || pos > START
                || (losses | wins) >> 63 != 0
                || (runs < 64 && shorts >> runs != 0)
            {
                return Err(invalid());
            }
            entry[..4].copy_from_slice(&((flags | pos) as u32).to_le_bytes());
            pos += (8 * runs - 6 * shorts.count_ones()) as usize;
        }
        // Every possible short code now refers to an in-bounds word.
        if pos + HOT * 8 != bytes.len() {
            return Err(invalid());
        }
        Ok(Self {
            dictionary: pos,
            expanded: Some(bytes.into_boxed_slice()),
        })
    }

    pub(crate) fn load(data: &[u8], packets: usize) -> io::Result<Self> {
        let mut pos = packets.checked_mul(ENTRY).ok_or_else(invalid)?;
        let entries = data.get(..pos).ok_or_else(invalid)?;
        let mut required = LEGACY_HOT * 8;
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
        Ok(Self {
            dictionary: pos,
            expanded: None,
        })
    }

    #[inline]
    fn row(&self, data: &[u8], start: usize, shorts: u64, run: u32) -> u64 {
        // Only the first 64 runs have short codes. Later runs count every
        // set bit in the map, then read a long code.
        let bit = 1u64.checked_shl(run).unwrap_or(0);
        let skipped = (shorts & bit.wrapping_sub(1)).count_ones();
        let short = shorts & bit != 0;
        let pos = if self.expanded.is_some() {
            // Each preceding short code replaces eight bytes with two.
            let pos = start + (8 * run - 6 * skipped) as usize;
            let index = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
            if short {
                self.dictionary + 8 * usize::from(index)
            } else {
                pos
            }
        } else {
            let pos = start + (3 * run - 2 * skipped) as usize;
            self.dictionary + offset(word(&data[pos..]), short)
        };
        mask(&data[pos..])
    }

    #[inline]
    pub(crate) fn lookup(&self, data: &[u8], i: usize) -> Wdl {
        let data = self.expanded.as_deref().unwrap_or(data);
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
        let data = self.expanded.as_deref().unwrap_or(data);
        let entry = &data[packet * ENTRY..];
        let address = word(entry);
        let start = address & START;
        let shorts = mask(&entry[20..]);
        let mut ends = mask(&entry[4..]) | (1 << 63);
        let mut rows = [0; 64];
        let mut i = 0;
        let mut run = 0;
        while ends != 0 {
            let end = ends.trailing_zeros() as usize + 1;
            rows[i..end].fill(self.row(data, start, shorts, run));
            run += 1;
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
    // Frequency ties follow first use, independent of hash iteration.
    let mut order: Vec<_> = (0..words.len()).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(freq[i]), i));
    order.truncate(HOT);
    let mut hot = vec![None; words.len()];
    for (code, &id) in order.iter().enumerate() {
        hot[id] = Some(code as u16);
    }
    let mut out = vec![0; entries.len() * ENTRY];
    let short_count: usize = order.iter().map(|&id| freq[id] as usize).sum();
    out.reserve(8 * codes.len() - 6 * short_count + HOT * 8);
    let mut codes = codes.into_iter();
    for (i, (order, [losses, wins])) in entries.into_iter().enumerate() {
        if out.len() > START || order >= 4 {
            return Err(invalid());
        }
        let flags = (order as u32) << 30;
        let mut shorts = 0u64;
        let runs = 2 + losses.count_ones() + wins.count_ones();
        for run in 0..runs {
            let id = codes.next().unwrap() as usize;
            if run < 64
                && let Some(code) = hot[id]
            {
                shorts |= 1 << run;
                out.extend_from_slice(&code.to_le_bytes());
            } else {
                out.extend_from_slice(&words[id].to_le_bytes());
            }
        }
        let entry = &mut out[i * ENTRY..][..ENTRY];
        entry[..4].copy_from_slice(&flags.to_le_bytes());
        entry[4..12].copy_from_slice(&losses.to_le_bytes());
        entry[12..20].copy_from_slice(&wins.to_le_bytes());
        entry[20..].copy_from_slice(&shorts.to_le_bytes());
    }
    let end = out.len() + HOT * 8;
    for i in order {
        out.extend_from_slice(&words[i].to_le_bytes());
    }
    out.resize(end, 0);
    Ok(out)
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
        let records = Encoding::select(mat, true)
            .encode(mat, &data, &[0; 128])
            .unwrap();
        let mut reader = format::records(&records);
        let wdl = reader.next().unwrap().unwrap();
        assert_eq!(wdl.kind, Kind::ZstdRows);
        assert_eq!(reader.next().unwrap().unwrap().kind, Kind::Distances);
        let payload = &records[wdl.payload];
        let table = Rows::compressed(payload, 2).unwrap();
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
        let frame = zstd::bulk::compress(&data, 1).unwrap();
        let expanded = Rows::compressed(&frame, 4).unwrap();
        assert!(Rows::compressed(&frame[..frame.len() - 1], 4).is_err());
        for packet in 0..4 {
            assert_eq!(expanded.losses(&frame, packet), loss);
            for i in 0..SIDE {
                let bit = 1 << (i / 64);
                let expected = if loss[i % 64] & bit != 0 {
                    Wdl::Loss
                } else if win[i % 64] & bit != 0 {
                    Wdl::Win
                } else {
                    Wdl::Draw
                };
                assert_eq!(expanded.lookup(&frame, packet * SIDE + i), expected);
            }
        }
    }

    #[test]
    fn short_codes_stop_after_run_63() {
        let loss = std::array::from_fn(|i| 1 << i);
        let win = std::array::from_fn(|i| 1 << (63 - i));
        let mut data = encode([(0, [loss, win])].into_iter()).unwrap();
        let frame = zstd::bulk::compress(&data, 1).unwrap();
        let rows = Rows::compressed(&frame, 1).unwrap();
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
        // A literal is required for each run after the first 64.
        data.pop();
        let frame = zstd::bulk::compress(&data, 1).unwrap();
        assert!(Rows::compressed(&frame, 1).is_err());
    }

    #[test]
    fn compressed_rows_check_directory_and_stream_sizes() {
        let runs = std::array::from_fn(|i| 0x0102030405060708u64.rotate_left((i / 3 * 8) as u32));
        let packets = [[[0; 64], [!0; 64]], [runs, [0; 64]], [[!0; 64], runs]];
        let data = encode(packets.into_iter().map(|p| (0, p))).unwrap();
        assert_eq!(data, encode(packets.into_iter().map(|p| (0, p))).unwrap());
        let read =
            |raw: &[u8]| Rows::compressed(&zstd::bulk::compress(raw, 1).unwrap(), packets.len());
        let rows = read(&data).unwrap();
        for (i, [loss, _]) in packets.into_iter().enumerate() {
            assert_eq!(rows.losses(&[], i), loss);
        }
        for offset in [0, 11, 19, 27] {
            let mut bad = data.clone();
            bad[offset] = 255;
            assert!(read(&bad).is_err());
        }
        assert!(read(&data[..data.len() - 1]).is_err());
    }

    #[test]
    fn legacy_offsets_and_short_codes() {
        let mut data = vec![0; ENTRY + 4 + LEGACY_HOT * 8];
        data[..4].copy_from_slice(&(ENTRY as u32).to_le_bytes());
        data[20] = 1;
        data[ENTRY] = 3;
        data[ENTRY + 1] = 8;
        data[ENTRY + 4 + 3 * 8] = 1;
        data[ENTRY + 4 + 8] = 2;
        let t = Rows::load(&data, 1).unwrap();
        assert_eq!(t.lookup(&data, 0), Wdl::Loss);
        assert_eq!(t.lookup(&data, 64), Wdl::Win);
        assert_eq!(t.lookup(&data, 128), Wdl::Draw);
        assert_eq!(t.losses(&data, 0), [1; 64]);
        data[ENTRY + 1..ENTRY + 4].fill(255);
        assert!(Rows::load(&data, 1).is_err());
    }
}
