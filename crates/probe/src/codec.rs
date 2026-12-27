//! Shared packet format. A packet fixes the non-kings and
//! the side to move. Each of the 64 rows is a bitboard of king placements.
//! The generator chooses the row king and learns symbol frequencies for
//! each material and turn. No training or allocation is needed per probe.
//!
//! WDL stores a pair of masks. A side can leave out outcomes recovered
//! by a capture. Sections with distances always store exact losses first,
//! allowing the opposite side to prove some wins by a king or pawn move
//! without recursive probes. Only the stronger side is stored against
//! a bare king. Checkmate, stalemate and drawing captures are handled at
//! probe time in that case.
//!
//! Each section has a zstd-compressed header (models and 16-bit packet
//! directory), and independently decodable rANS streams. The archive checksum covers both.
use crate::Wdl;
use crate::index::Indexed;
use crate::material::Material;
use shakmaty::Color;
use std::{io, sync::Mutex};

pub mod dtz;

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
fn unpack(tag: u8) -> (u8, bool) {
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

pub(super) fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid material packet")
}

/// Header and packet boundaries for one material class. The on-disk
/// directory stores lengths. Expand it to offsets once, when loading.
pub(super) struct Directory {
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

// Range asymmetric numeral systems (rANS) with a 16-bit radix. Only
// the symbol is replicated across its interval. Store the frequency and
// start once per symbol to keep the working set small across match workers.
pub(super) struct Models(Vec<Model>);

struct Model {
    symbol: [u8; TOTAL],
    intervals: [u32; 256],
}

impl Models {
    pub fn load(bytes: &[u8], count: usize) -> io::Result<Self> {
        if bytes.len() != count * 512 {
            return Err(invalid());
        }
        let mut table = Vec::with_capacity(count);
        for model in bytes.as_chunks::<512>().0 {
            let mut entry = Model {
                symbol: [0; TOTAL],
                intervals: [0; 256],
            };
            let mut start = 0;
            for (symbol, &pair) in model.as_chunks::<2>().0.iter().enumerate() {
                let freq = u16::from_le_bytes(pair) as usize;
                let end = start + freq;
                if end > TOTAL {
                    return Err(invalid());
                }
                entry.intervals[symbol] = (freq as u32) << 16 | start as u32;
                entry.symbol[start..end].fill(symbol as u8);
                start = end;
            }
            if start != TOTAL {
                return Err(invalid());
            }
            table.push(entry);
        }
        Ok(Self(table))
    }
}

pub(super) struct Decoder<'a> {
    state: u32,
    bytes: &'a [u8],
    models: &'a Models,
}

impl<'a> Decoder<'a> {
    pub fn new(bytes: &'a [u8], models: &'a Models) -> Option<Self> {
        // The initial state has no leading zero bytes. Renormalization
        // always consumes whole 16-bit words from the remaining stream.
        let (bytes, mut state) = if bytes.len() % 2 == 1 {
            let (&high, rest) = bytes.split_last()?;
            (rest, u32::from(high))
        } else {
            let (rest, &high) = bytes.split_last_chunk::<2>()?;
            (rest, u32::from(u16::from_le_bytes(high)))
        };
        let bytes = if let Some((rest, &low)) = bytes.split_last_chunk::<2>() {
            state = (state << 16) | u32::from(u16::from_le_bytes(low));
            rest
        } else {
            bytes
        };
        Some(Self {
            state,
            bytes,
            models,
        })
    }

    #[inline(always)]
    pub fn read(&mut self, context: u8) -> u8 {
        let model = &self.models.0[context as usize];
        let x = self.state & (TOTAL as u32 - 1);
        let symbol = model.symbol[x as usize];
        let interval = model.intervals[symbol as usize];
        self.state = (interval >> 16) * (self.state >> SCALE) + x - (interval & 0xffff);
        if self.state < 1 << 16
            && let Some((rest, &low)) = self.bytes.split_last_chunk::<2>()
        {
            self.state = (self.state << 16) | u32::from(u16::from_le_bytes(low));
            self.bytes = rest;
        }
        symbol
    }

    pub fn done(&self) -> bool {
        self.state == 0 && self.bytes.is_empty()
    }

    #[inline]
    fn changes(&mut self, reference: u8, square: u8) -> Option<u64> {
        match self.read(row::change(reference)) {
            i @ 0..64 => Some(1 << (i ^ square)),
            gap @ 64..127 => {
                let i = self.read(row::PAIR_START) ^ square;
                let j = i.checked_add(gap - 63)?;
                (j < 64).then(|| (1 << i) | (1 << j))
            }
            127 => {
                let mut ranks = self.read(row::ranks(reference));
                let mut mask = 0;
                let mut prev = 0;
                while ranks != 0 {
                    let byte = self.read(row::byte(prev, ranks)) ^ prev;
                    mask |= u64::from(byte) << (8 * ranks.trailing_zeros());
                    prev = byte;
                    ranks &= ranks - 1;
                }
                Some(mask)
            }
            _ => None,
        }
    }

    fn plane(
        &mut self,
        rows: &mut Plane,
        mut i: usize,
        mut context: u8,
        until: usize,
    ) -> Option<(usize, u8)> {
        while i < until {
            let op = self.read(row::instruction(context, i));
            if op >= row::RUN {
                let end = i + (op - row::RUN) as usize + 1;
                if context >= row::AFTER_RUN || end > 64 {
                    return None;
                }
                let prev = rows[i - 1];
                rows[i..end].fill(prev);
                i = end;
                context += row::AFTER_RUN;
                continue;
            }
            let reference = op % row::XOR;
            let base = match reference {
                0 => 0,
                1 => u64::MAX,
                distance => rows[i.checked_sub(distance as usize - 1)?],
            };
            let value = if op >= row::XOR {
                base ^ self.changes(reference, i as u8)?
            } else {
                base
            };
            context = row::next(value, op >= row::XOR);
            rows[i] = value;
            i += 1;
        }
        Some((i, context))
    }
}

// Stop as soon as the requested king row is available. On another probe
// the earlier rows remain valid back references and decoding can resume
// at the next instruction using only the saved rANS state and offset.
struct Masks {
    first: Plane,
    second: Plane,
    decoded: usize,
    context: u8,
    state: u32,
    remaining: usize,
}

impl Masks {
    fn empty() -> Self {
        Self {
            first: [0; 64],
            second: [0; 64],
            decoded: 0,
            context: row::START,
            state: 0,
            remaining: 0,
        }
    }

    fn decode(&mut self, tag: u8, data: &[u8], models: &Models, until: usize) -> Option<()> {
        let mut decoder = if self.decoded == 0 {
            let mut decoder = Decoder::new(data, models)?;
            // At most the last mixed mask can be left partially decoded.
            match tag {
                2 => self.second.fill(0),
                6 => self.second.fill(!0),
                8 => self.first.fill(0),
                10 => {
                    decoder.plane(&mut self.first, 0, row::START, 64)?;
                }
                _ => return None,
            }
            self.context = row::START;
            decoder
        } else {
            Decoder {
                state: self.state,
                bytes: data.get(..self.remaining)?,
                models,
            }
        };
        let rows = if tag >> 2 == MIXED {
            &mut self.second
        } else {
            &mut self.first
        };
        (self.decoded, self.context) = decoder.plane(rows, self.decoded, self.context, until)?;
        self.state = decoder.state;
        self.remaining = decoder.bytes.len();
        (self.decoded < 64 || decoder.done()).then_some(())
    }
}

struct Side {
    flags: u8,
    models: Models,
}

pub(super) struct Outcomes {
    sides: Vec<Side>,
    directory: Directory,
}

pub(super) struct Cache {
    slots: Vec<(usize, Masks)>,
}

const SLOTS: usize = 8192;

impl Cache {
    pub fn new() -> Self {
        Self {
            slots: (0..SLOTS).map(|_| (usize::MAX, Masks::empty())).collect(),
        }
    }

    fn decode<'a>(
        &'a mut self,
        key: usize,
        tag: u8,
        packet: &[u8],
        side: &Side,
        until: usize,
    ) -> Option<&'a Masks> {
        let index = (key as u32).wrapping_mul(0x9e3779b1) >> (32 - SLOTS.ilog2());
        let (id, masks) = &mut self.slots[index as usize];
        if *id != key {
            masks.decoded = 0;
        }
        if masks.decoded < until {
            *id = usize::MAX;
            masks.decode(tag, packet, &side.models, until)?;
            *id = key;
        }
        Some(masks)
    }
}

impl Outcomes {
    pub(crate) fn load<const N: usize>(
        mat: Material<N>,
        data: &[u8],
        bare: bool,
    ) -> io::Result<Self>
    where
        Material<N>: Indexed<N>,
    {
        let count = mat.layout().planes.len();
        if bare && mat.0.iter().any(|p| p.color != Color::White) {
            return Err(invalid());
        }
        let turns = if bare { 1 } else { 2 };
        let width = 1 + WDL_MODELS * 512;
        let (directory, header) = Directory::load(data, turns * count, turns * width)?;
        if header.len() != turns * width {
            return Err(invalid());
        }
        let mut sides = Vec::with_capacity(turns);
        for (half, spec) in header.chunks_exact(width).enumerate() {
            let flags = spec[0];
            if flags & !(LOSS_FIRST | CAPTURES | TRANSPOSE | KING | PUSH) != 0
                || flags & LOSS_FIRST != header[0] & LOSS_FIRST
                || (flags & (KING | PUSH) != 0 && (turns == 1 || flags & LOSS_FIRST == 0))
                || (flags & PUSH != 0 && (mat.pawns() == 0 || flags & CAPTURES == 0))
            {
                return Err(invalid());
            }
            // Constant masks consume no bytes. Only a loss-first section
            // with the king rule enabled can refer to the opposite turn.
            for pair in directory.entries[half * count..=half * count + count].windows(2) {
                let (tag, king) = unpack(pair[0] as u8 & 15);
                if !matches!(tag, 0 | 1 | 2 | 4 | 6 | 8 | 10)
                    || (king && flags & KING == 0)
                    || (tag & 10 != 0) != (pair[0] >> 4 != pair[1] >> 4)
                {
                    return Err(invalid());
                }
            }
            sides.push(Side {
                flags,
                models: Models::load(&spec[1..], WDL_MODELS)?,
            });
        }
        Ok(Self { sides, directory })
    }

    pub fn bare(&self) -> bool {
        self.sides.len() == 1
    }

    pub(crate) fn masks_at<const N: usize>(
        &self,
        data: &[u8],
        cache: &Mutex<Cache>,
        mat: Material<N>,
        i: usize,
    ) -> Option<(u8, bool)>
    where
        Material<N>: Indexed<N>,
    {
        let half = (i / SIDE) & 1;
        let side = self.sides.get(half)?;
        let packet = i / crate::index::PLANE + half * mat.layout().planes.len();
        let (tag, bytes) = self.directory.packet(data, packet);
        let (tag, king) = unpack(tag);
        let hit = if tag & 10 == 0 {
            tag
        } else {
            let mut cache = cache.lock().unwrap();
            let a = (i >> 6) & 63;
            let b = i & 63;
            let (x, y) = if side.flags & TRANSPOSE != 0 {
                (b, a)
            } else {
                (a, b)
            };
            let masks = cache.decode((mat.key() << 18) | packet, tag, bytes, side, x + 1)?;
            if masks.first[x] >> y & 1 != 0 {
                1
            } else if masks.second[x] >> y & 1 != 0 {
                4
            } else {
                0
            }
        };
        Some((hit, king))
    }

    pub fn lookup<const N: usize>(
        &self,
        data: &[u8],
        cache: &Mutex<Cache>,
        mat: Material<N>,
        i: usize,
    ) -> Option<(Wdl, u8)>
    where
        Material<N>: Indexed<N>,
    {
        let (hit, king) = self.masks_at(data, cache, mat, i)?;
        let flags = self.sides[(i / SIDE) & 1].flags;
        let loss_first = flags & LOSS_FIRST != 0;
        let outcome = match hit {
            0 if king && self.king_win(data, cache, mat, i)? => Wdl::Win,
            0 => Wdl::Draw,
            1 | 4 if (hit == 1) == loss_first => Wdl::Loss,
            1 | 4 => Wdl::Win,
            _ => return None,
        };
        let check =
            flags & CAPTURES != 0 && outcome != Wdl::Win && (!loss_first || outcome == Wdl::Draw);
        Some((outcome, if check { flags } else { 0 }))
    }
}

impl Outcomes {
    pub fn quiet_result(&self, data: &[u8], i: usize) -> Option<Wdl> {
        debug_assert!(self.bare());
        match self.directory.packet(data, i / crate::index::PLANE).0 {
            0 => Some(Wdl::Draw),
            FULL => Some(Wdl::Win),
            _ => None,
        }
    }

    pub fn has_losses(&self) -> bool {
        !self.bare() && self.sides.iter().all(|s| s.flags & LOSS_FIRST != 0)
    }

    // The other turn of this formation stores an exact loss mask.
    // Intersect it with safe, unoccupied king destinations. No recursive
    // probe is needed and no separate move list needs to be constructed.
    fn king_win<const N: usize>(
        &self,
        data: &[u8],
        cache: &Mutex<Cache>,
        mat: Material<N>,
        i: usize,
    ) -> Option<bool>
    where
        Material<N>: Indexed<N>,
    {
        let half = (i / SIDE) & 1;
        let packet = (i / SIDE) ^ 1;
        let side = self.sides.get(1 - half)?;
        let id = packet / 2 + (1 - half) * mat.layout().planes.len();
        let (tag, bytes) = self.directory.packet(data, id);
        let (tag, _) = unpack(tag);
        if tag & 3 == MIXED {
            let mut c = cache.lock().unwrap();
            let masks = c.decode((mat.key() << 18) | id, tag, bytes, side, 64)?;
            let losses = &masks.first;
            return crate::rules::king_win(mat, i, Some((losses, side.flags & TRANSPOSE != 0)));
        }
        if tag & 3 != FULL {
            return Some(false);
        }
        crate::rules::king_win(mat, i, None)
    }

    pub fn losses<const N: usize>(
        &self,
        data: &[u8],
        cache: &Mutex<Cache>,
        mat: Material<N>,
        packet: usize,
    ) -> Option<Plane>
    where
        Material<N>: Indexed<N>,
    {
        let half = packet & 1;
        let side = &self.sides[half];
        let id = packet / 2 + half * mat.layout().planes.len();
        let (tag, bytes) = self.directory.packet(data, id);
        let (tag, _) = unpack(tag);
        let raw = match tag & 3 {
            FULL => [!0; 64],
            MIXED => {
                cache
                    .lock()
                    .unwrap()
                    .decode((mat.key() << 18) | id, tag, bytes, side, 64)?
                    .first
            }
            _ => return None,
        };
        Some(dtz::legal_losses(
            mat,
            packet,
            &raw,
            side.flags & TRANSPOSE != 0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_masks_resume_after_runs_and_word_boundaries() {
        let models =
            Models::load(&8u16.to_le_bytes().repeat(256 * WDL_MODELS), WDL_MODELS).unwrap();
        // Eight zero rows followed by 56 full rows. With equal byte
        // frequencies the four instructions are 0, RUN+6, 1, RUN+54.
        let bytes = [0x40, 0x0c, 0, 0xc0, 5];
        for tag in [2, 6, 8] {
            let mut partial = Masks::empty();
            for until in [1, 2, 9, 10] {
                partial.decode(tag, &bytes, &models, until).unwrap();
            }
            assert_eq!(partial.decoded, 64);
            let mut full = Masks::empty();
            full.decode(tag, &bytes, &models, 64).unwrap();
            assert_eq!(partial.first, full.first);
            assert_eq!(partial.second, full.second);
            let mixed = if tag == 8 { &full.second } else { &full.first };
            assert_eq!(mixed[..8], [0; 8]);
            assert_eq!(mixed[8..], [!0; 56]);
        }
    }

    #[test]
    fn ans_handles_short_states_and_renormalization() {
        // An equiprobable byte occupies eight consecutive slots. Its
        // low three state bits survive decoding the entire packet.
        let mut header = 8u16.to_le_bytes().repeat(256);
        let models = Models::load(&header, 1).unwrap();
        for (bytes, symbols) in [
            (&[8][..], &[1][..]),
            (&[0xf8, 7], &[255]),
            (&[8, 16, 24], &[1, 2, 3]),
            (&[8, 16, 24, 32], &[1, 2, 3, 4]),
            (&[16, 24, 8, 32, 40], &[1, 2, 3, 4, 5]),
        ] {
            let mut decoder = Decoder::new(bytes, &models).unwrap();
            for &symbol in symbols {
                assert_eq!(decoder.read(0), symbol);
            }
            assert!(decoder.done());
        }
        header[0] = 7;
        assert!(Models::load(&header, 1).is_err());
        header[0] = 9;
        assert!(Models::load(&header, 1).is_err());
    }

    #[test]
    fn packet_boundaries_are_checked_before_probing() {
        // A zero-length uniform entry followed by a two-byte mixed one.
        let header = zstd::bulk::compress(&[99, FULL, 0, 32 | MIXED, 0], 1).unwrap();
        let mut data = (header.len() as u32).to_le_bytes().to_vec();
        data.extend(header);
        data.extend([42, 17]);
        let (dir, spec) = Directory::load(&data, 2, 1).unwrap();
        assert_eq!(spec, [99]);
        assert_eq!(dir.packet(&data, 0), (FULL, &[][..]));
        assert_eq!(dir.packet(&data, 1), (MIXED, &[42, 17][..]));
        data.pop();
        assert!(Directory::load(&data, 2, 1).is_err());
    }
}
