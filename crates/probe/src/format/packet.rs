use std::io;
pub type Plane = [u64; 64];
pub const SIDE: usize = 4096;
pub const SCALE: usize = 11;
pub const TOTAL: usize = 1 << SCALE;
pub const WDL_MODELS: usize = 35;

pub const TRANSPOSE: u8 = 1;
pub const LOSS_FIRST: u8 = 2;
pub const CAPTURES: u8 = 4;
pub const KING: u8 = 8;
pub const PUSH: u8 = 16;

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

    pub fn byte(previous: u8, remaining: u8) -> u8 {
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
/// directory stores lengths. Expand it to offsets once, when loading.
#[cfg_attr(test, derive(Default))]
pub(crate) struct Directory {
    entries: Vec<u32>,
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
        let mut entries = Vec::with_capacity(count + 1);
        let mut offset = 0u32;
        for &bytes in header[n..].as_chunks::<2>().0 {
            let value = u32::from(u16::from_le_bytes(bytes));
            entries.push(offset | (value & 15));
            offset = offset.checked_add(value & !15).ok_or_else(invalid)?;
        }
        if start + (offset >> 4) as usize != end {
            return Err(invalid());
        }
        entries.push(offset);
        header.truncate(n);
        Ok((Self { entries, start }, header))
    }

    /// The tag and whether this packet has a nonempty stream.
    pub fn tags(&self, start: usize, count: usize) -> impl Iterator<Item = (u8, bool)> + '_ {
        self.entries[start..=start + count]
            .windows(2)
            .map(|pair| (pair[0] as u8 & 15, pair[0] >> 4 != pair[1] >> 4))
    }

    #[inline]
    pub fn packet<'a>(&self, data: &'a [u8], i: usize) -> (u8, &'a [u8]) {
        let a = self.entries[i];
        let b = self.entries[i + 1];
        (
            a as u8 & 15,
            &data[self.start + (a >> 4) as usize..self.start + (b >> 4) as usize],
        )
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
