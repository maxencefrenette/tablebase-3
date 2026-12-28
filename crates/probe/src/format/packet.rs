use std::io;
pub type Plane = [u64; 64];
pub const SIDE: usize = 4096;
pub const SCALE: usize = 11;
pub const TOTAL: usize = 1 << SCALE;
// The model count distinguishes the older row stream (35) from the
// spatial one (51). Six-piece slices have a further orientation model.
pub const LEGACY_MODELS: usize = 35;
pub const WDL_MODELS: usize = LEGACY_MODELS + 16;

pub const TRANSPOSE: u8 = 1;
pub const LOSS_FIRST: u8 = 2;
pub const CAPTURES: u8 = 4;
pub const KING: u8 = 8;
pub const PUSH: u8 = 16;

// Visit each orientation while changing only one symmetry at a time.
#[cfg(feature = "encode")]
pub(crate) const ORDERS: [(u8, u8); 4] = [(0, 0), (1, 1), (3, 2), (2, 1)];

// Both symmetries are involutions and commute. Bit zero exchanges
// the kings, bit one switches both squares to file-major traversal.
pub(crate) fn orient(plane: &mut Plane, order: u8) {
    if order & 2 != 0 {
        *plane = std::array::from_fn(|i| {
            shakmaty::Bitboard(plane[(i % 8) * 8 + i / 8])
                .flip_diagonal()
                .0
        });
    }
    if order & 1 == 0 {
        return;
    }

    let mut step = 32;
    let mut mask = 0xffff_ffffu64;
    while step != 0 {
        for group in plane.chunks_exact_mut(2 * step) {
            let (a, b) = group.split_at_mut(step);
            for (i, j) in a.iter_mut().zip(b) {
                let delta = ((*i >> step) ^ *j) & mask;
                *i ^= delta << step;
                *j ^= delta;
            }
        }
        step /= 2;
        mask ^= mask << step;
    }
}

/// Map a king pair to the row and bit in an oriented plane.
#[inline]
pub(crate) fn coordinates(a: usize, b: usize, order: u8) -> (usize, usize) {
    let (x, y) = if order & 1 != 0 { (b, a) } else { (a, b) };
    if order & 2 == 0 {
        (x, y)
    } else {
        ((x % 8) * 8 + x / 8, (y % 8) * 8 + y / 8)
    }
}

// Only seven pairs of mask kinds occur. Their bitwise complements
// distinguish packets that may omit wins by a quiet king move.
pub(crate) fn unpack(tag: u8) -> (u8, bool) {
    match tag {
        0 | 1 | 2 | 4 | 6 | 8 | 10 => (tag, false),
        _ => (tag ^ 15, true),
    }
}

// The low four bits of a directory entry describe two masks. The first
// matching mask wins. A pair absent from both masks represents a draw.
pub const FULL: u8 = 1;
pub const MIXED: u8 = 2;

/// Row instructions are a constant (0 or 1), a back reference (2..=64),
/// either of those with an XOR correction, or a run of the previous row.
/// The same context numbering is used to count, encode and decode symbols.
pub mod row {
    pub const XOR: u8 = 65;
    pub const RUN: u8 = 2 * XOR;
    // In the spatial stream zero extends the previous row to the end.
    // Its rANS interval starts at zero, so a final run costs no state
    // bits. Move the literal empty row just past all finite run lengths.
    pub const EMPTY: u8 = RUN + 63;
    pub const AFTER_RUN: u8 = 4;
    pub const START: u8 = 8;
    pub const PAIR_START: u8 = 13;

    // The first rank has no previous rank to refer to. The first
    // file of each later rank is also a poor match for its predecessor.
    pub fn instruction(context: u8, index: usize) -> u8 {
        context
            + if index < 8 {
                0
            } else if index.is_multiple_of(8) {
                27
            } else {
                19
            }
    }

    pub fn next(value: u64, corrected: bool) -> u8 {
        match value {
            0 => 0,
            u64::MAX => 1,
            _ => 2 + u8::from(corrected),
        }
    }

    pub fn change(reference: u8) -> u8 {
        match reference {
            0 | 1 => 9,
            2 => 10, // adjacent file
            9 => 11, // adjacent rank
            _ => 12,
        }
    }

    pub fn ranks(reference: u8) -> u8 {
        14 + u8::from(reference < 2)
    }

    // Sliding pieces produce long vertical and diagonal boundaries. In
    // spatial packets the previous changed rank predicts which file
    // the boundary crosses next, especially for a single changed square.
    pub fn byte(previous: u8, remaining: u8, spatial: bool) -> u8 {
        if spatial {
            return if previous == 0 {
                16 + remaining.count_ones().min(3) as u8 - 1
            } else {
                super::LEGACY_MODELS as u8
                    + previous.trailing_zeros() as u8
                    + 8 * u8::from(previous.is_power_of_two())
            };
        }
        if previous == 0 {
            16
        } else {
            17 + u8::from(remaining.is_power_of_two())
        }
    }
}

pub(crate) fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid material packet")
}

/// Header and packet boundaries for one material class. The on-disk
/// directory stores 12-bit lengths. Accumulate them modulo 4096, keeping
/// one full offset per block. A packet and the distance from its block
/// start both fit in 12 bits, including across the wraparound.
#[cfg_attr(test, derive(Default))]
pub(crate) struct Directory {
    entries: Vec<u16>,
    bases: Vec<u32>,
    shift: u32,
    start: usize,
}

impl Directory {
    pub fn load(src: &[u8], count: usize, max_header: usize) -> io::Result<(Self, Vec<u8>)> {
        let len =
            u32::from_le_bytes(src.get(..4).ok_or_else(invalid)?.try_into().unwrap()) as usize;
        let start = 4 + len;
        let end = src.len();
        if start > end {
            return Err(invalid());
        }
        let mut header = zstd::bulk::decompress(&src[4..start], max_header + 2 * count)?;
        let n = header.len().checked_sub(2 * count).ok_or_else(invalid)?;
        let directory = header[n..].as_chunks::<2>().0;
        let max = directory
            .iter()
            .map(|&v| u16::from_le_bytes(v) >> 4)
            .max()
            .unwrap_or(0);
        // There are at most block_size - 1 intervening packets. The
        // last packet may end in the next block.
        let shift = (4095 / max.max(1) + 1).ilog2();
        let mut bases = Vec::with_capacity(count.div_ceil(1 << shift));
        let mut entries = Vec::with_capacity(count + 1);
        let mut offset = 0u32;
        for (i, &bytes) in directory.iter().enumerate() {
            if i.is_multiple_of(1 << shift) {
                bases.push(offset);
            }
            let value = u16::from_le_bytes(bytes);
            entries.push(offset as u16 | (value & 15));
            offset = offset
                .checked_add(u32::from(value & !15))
                .ok_or_else(invalid)?;
        }
        if start + (offset >> 4) as usize != end {
            return Err(invalid());
        }
        entries.push(offset as u16);
        header.truncate(n);
        Ok((
            Self {
                entries,
                bases,
                shift,
                start,
            },
            header,
        ))
    }

    /// The tag and whether this packet has a nonempty stream.
    pub fn tags(&self, start: usize, count: usize) -> impl Iterator<Item = (u8, bool)> + '_ {
        self.entries[start..=start + count]
            .windows(2)
            .map(|pair| (pair[0] as u8 & 15, pair[0] >> 4 != pair[1] >> 4))
    }

    #[inline]
    pub fn packet<'a>(&self, data: &'a [u8], i: usize) -> (u8, &'a [u8]) {
        let base = self.bases[i >> self.shift];
        let a = self.entries[i];
        let b = self.entries[i + 1];
        let offset = base + u32::from((a & !15).wrapping_sub(base as u16));
        let start = self.start + (offset >> 4) as usize;
        let len = ((b & !15).wrapping_sub(a & !15) >> 4) as usize;
        (a as u8 & 15, &data[start..start + len])
    }
}

#[cfg(feature = "encode")]
pub(crate) fn entry(tag: u8, len: usize) -> io::Result<[u8; 2]> {
    if tag > 15 || len > 4095 {
        return Err(io::Error::other("invalid packet tag or length"));
    }
    Ok(((len as u16) << 4 | u16::from(tag)).to_le_bytes())
}
#[cfg(any(feature = "encode", test))]
pub const SYMBOLS: usize = 105;
pub const PACKED: u8 = 15;
pub const SPLIT: u8 = 11;

/// Constant distances have no coded tiles. Other packets have 1 to 16.
pub fn tiles(tag: u8) -> usize {
    if tag < SPLIT { 0 } else { 1 << (PACKED - tag) }
}
pub const KEYS: usize = 6 * 6 * 6 * 4 * 4 * 4 * 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directory_preserves_tags_and_offsets_across_wraps() {
        for max in [0u16, 1, 127, 1023, 2048, 4095] {
            let lengths: Vec<_> = (0..9001 / (max / 4 + 1) + 20)
                .map(|i| if i % 7 == 6 { 0 } else { max })
                .collect();
            let entries: Vec<u8> = lengths
                .iter()
                .enumerate()
                .flat_map(|(i, &len)| (len << 4 | i as u16 & 15).to_le_bytes())
                .collect();
            let header = zstd::bulk::compress(&entries, 1).unwrap();
            let mut data = (header.len() as u32).to_le_bytes().to_vec();
            data.extend(header);
            let mut offset = data.len();
            for (i, &len) in lengths.iter().enumerate() {
                data.resize(data.len() + usize::from(len), i as u8);
            }

            let (dir, extra) = Directory::load(&data, lengths.len(), 0).unwrap();
            assert!(extra.is_empty());
            for (i, (tag, present)) in dir.tags(0, lengths.len()).enumerate() {
                let end = offset + usize::from(lengths[i]);
                assert_eq!((tag, present), (i as u8 & 15, end != offset));
                assert_eq!(dir.packet(&data, i), (tag, &data[offset..end]));
                offset = end;
            }
            assert_eq!(offset, data.len());
        }
    }
}
