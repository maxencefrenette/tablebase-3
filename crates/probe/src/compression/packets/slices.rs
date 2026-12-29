//! Each pawn placement indexes independent packets of king pairs. The
//! directory is accessed directly in the mapping. Each pair of files shares an
//! immutable model, so probing never trains or decompresses a dictionary.
use super::{Decoder, FULL, LEGACY_MODELS, MIXED, Models, WDL_MODELS, invalid, row};
use crate::Wdl;
use std::io;

#[cfg(feature = "encode")]
pub use super::encode::slice::{Codebook, Row, Staged, encode, encode_distances};

// Legacy slices use the original WDL contexts and one TRANSPOSED bit.
// New ones add 16 rank contexts and one symbol for the orientation of
// each of the three masks. Constant packets still use no stream at all.
pub(super) const ORIENTATION: u8 = WDL_MODELS as u8;
pub(super) const MODELS: usize = ORIENTATION as usize + 1;

pub(super) const COUNT: usize = 64 * 64 * 2;
// A distance frame groups adjacent squares of the first mobile piece,
// both turns. A four-bit mask omits packets without certified distances.
pub(super) const DTZ_GROUPS: usize = COUNT / 4;
pub(super) fn swap_mobile(i: usize) -> usize {
    ((i & 126) << 6) | (i >> 7 << 1) | (i & 1)
}
pub(super) const TRANSPOSED: u8 = 64;
pub(super) const RECOVER: u8 = 128;

// An absolute offset every 16 packets, then 10 bits of length and 6
// bits of flags per packet. Only 15 sequences of three mask kinds can
// occur: a full plane terminates the sequence. The other two bits select
// transposition and omitted captures.
pub(super) const BLOCK: usize = 16;
const STRIDE: usize = 4 + 2 * BLOCK;
const PACKETS: usize = COUNT / BLOCK * STRIDE + 4;
pub(super) const SHAPES: [u8; 15] = [0, 1, 2, 4, 6, 8, 10, 16, 18, 24, 26, 32, 34, 40, 42];

#[cfg(feature = "encode")]
pub(super) fn entry(tag: u8, len: usize) -> io::Result<[u8; 2]> {
    if len >= 1024 {
        return Err(io::Error::other("oversized king packet"));
    }
    let shape = SHAPES
        .iter()
        .position(|&s| s == tag & 63)
        .ok_or_else(invalid)?;
    Ok(((len << 6 | shape | ((tag as usize >> 2) & 48)) as u16).to_le_bytes())
}

fn packet(data: &[u8], dir: usize, i: usize) -> Option<(u8, &[u8])> {
    let base = dir + i / BLOCK * STRIDE;
    let mut start = dir + PACKETS + word(data, base)?;
    let block = data.get(base + 4..base + STRIDE)?.as_chunks::<2>().0;
    for &len in &block[..i % BLOCK] {
        start += (u16::from_le_bytes(len) >> 6) as usize
    }
    let len = u16::from_le_bytes(block[i % BLOCK]) as usize;
    let tag = SHAPES.get(len & 15)? | ((len & 48) << 2) as u8;
    Some((tag, data.get(start..start + (len >> 6))?))
}

fn word(bytes: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?) as usize)
}

// Nearby search nodes often change only a king square. Keep the prefix
// of each decoded mask so another row can resume from the rANS state.
// The cache belongs to one immutable archive. Its key identifies the
// complete material, pawn placement, piece pair and side to move.
// Enough slots for all mobile-piece pairs and turns of one pawn placement.
// Allocate masks on first use so the first probe needn't initialize ~13 MB.
const SLOTS: usize = COUNT;
#[derive(Default)]
pub(crate) struct Cache {
    wdl: std::sync::Mutex<Vec<Option<Box<Decoded>>>>,
    dtz: std::sync::Mutex<[Frame; 32]>,
}

// Several moves at a winning root revisit the same distance frame.
// Each slot allocates at most 16 KiB, only on a successful probe.
#[derive(Default)]
struct Frame {
    key: u64,
    bytes: Vec<u8>,
}

impl Frame {
    fn read(&mut self, key: u64, frame: &[u8], len: usize, offset: usize) -> Option<u8> {
        if self.key != key {
            self.key = 0;
            self.bytes.resize(len, 0);
            if zstd::bulk::decompress_to_buffer(frame, &mut self.bytes[..]).ok()? != len {
                return None;
            }
            self.key = key;
        }
        self.bytes
            .get(offset)
            .copied()
            .filter(|d| (1..=100).contains(d))
    }
}

struct Decoded {
    id: u64,
    rows: [[u64; 64]; 3],
    decoded: [usize; 3],
    context: u8,
    orientation: u8,
    state: u32,
    remaining: usize,
}

impl Decoded {
    fn new() -> Self {
        Self {
            id: 0,
            rows: [[0; 64]; 3],
            decoded: [0; 3],
            context: 0,
            orientation: 0,
            state: 0,
            remaining: 0,
        }
    }
    // A later mixed plane follows the previous one in the same stream.
    // Consume earlier tails only if the requested answer needs that plane.
    fn read(&mut self, tag: u8, d: &mut Decoder<'_>, wk: usize, bk: usize) -> Option<Option<Wdl>> {
        for (j, wdl) in [Wdl::Win, Wdl::Loss, Wdl::Draw].into_iter().enumerate() {
            match tag >> (2 * j) & 3 {
                FULL => return Some(Some(wdl)),
                MIXED => {
                    let order = self.orientation >> (2 * j);
                    let (x, y) = super::coordinates(wk, bk, order);
                    if self.decoded[j] <= x {
                        for k in 0..=j {
                            if (tag >> (2 * k)) & 3 != MIXED {
                                continue;
                            }
                            let start = self.decoded[k];
                            let until = if k == j { x + 1 } else { 64 };
                            if start < until {
                                let context = if start == 0 { row::START } else { self.context };
                                (self.decoded[k], self.context) =
                                    d.plane(&mut self.rows[k], start, context, until)?;
                            }
                        }
                    }
                    if self.rows[j][x] >> y & 1 != 0 {
                        return Some(Some(wdl));
                    }
                }
                0 => (),
                _ => return None,
            }
        }
        Some(None)
    }
}

pub(super) struct Slice {
    models: Models,
}

impl Slice {
    pub fn load(data: &[u8]) -> io::Result<Self> {
        let directory = 4 + word(data, 0).ok_or_else(invalid)?;
        let header = data.get(4..directory).ok_or_else(invalid)?;
        let frequencies = zstd::bulk::decompress(header, MODELS * 512)?;
        let count = frequencies.len() / 512;
        if !matches!(count, LEGACY_MODELS | MODELS) {
            return Err(invalid());
        }
        let models = Models::load(&frequencies, count)?;
        let size = word(data, directory + PACKETS - 4).ok_or_else(invalid)?;
        if directory + PACKETS + size != data.len() {
            return Err(invalid());
        }
        Ok(Self { models })
    }
    fn orientation(&self, tag: u8, d: &mut Decoder<'_>) -> u8 {
        if self.models.0.len() == MODELS {
            d.read(ORIENTATION)
        } else if tag & TRANSPOSED != 0 {
            0b01_01_01
        } else {
            0
        }
    }

    fn lookup(&self, cache: &Cache, data: &[u8], address: u64) -> Option<(Option<Wdl>, bool)> {
        let key = address >> 12;
        let index = key as usize % COUNT;
        let wk = address as usize >> 6 & 63;
        let bk = address as usize & 63;
        let (tag, bytes) = packet(data, 4 + word(data, 0)?, index)?;
        let recover = tag & RECOVER != 0;
        // Constant packets have no rANS payload.
        if tag & 0b10_10_10 == 0 {
            let answer = match tag & 63 {
                1 => Some(Wdl::Win),
                4 => Some(Wdl::Loss),
                16 => Some(Wdl::Draw),
                0 => None,
                _ => return None,
            };
            return Some((answer, recover));
        }
        let index = (key as u32).wrapping_mul(0x9e3779b1) >> (32 - SLOTS.ilog2());
        let mut guard = cache.wdl.lock().unwrap();
        if guard.is_empty() {
            guard.resize_with(SLOTS, || None);
        }
        let mask = guard[index as usize].get_or_insert_with(|| Box::new(Decoded::new()));
        let mut decoder = if mask.id == key {
            Decoder {
                state: mask.state,
                bytes: bytes.get(..mask.remaining)?,
                models: &self.models,
            }
        } else {
            let mut decoder = Decoder::new(bytes, &self.models)?;
            mask.decoded = [0; 3];
            mask.orientation = self.orientation(tag, &mut decoder);
            decoder
        };
        // Invalidate first. A malformed stream must never leave a valid
        // entry with a partially overwritten state.
        mask.id = 0;
        let value = mask.read(tag, &mut decoder, wk, bk)?;
        mask.id = key;
        mask.state = decoder.state;
        mask.remaining = decoder.bytes.len();
        Some((value, recover))
    }
}

use crate::{Tablebase, material::Material, rules};
use shakmaty::{Board, Color, Color::*, Role, Role::Pawn, Square};

/// Two pawns plus one mobile piece on either side. Put both pawns on
/// White's side, or the higher ranked piece there for opposing pawns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub mobile: [Role; 2],
    pub opposed: bool,
}

impl Family {
    pub fn new(m: Material<4>) -> Option<Self> {
        if m.pawns() != 2 {
            return None;
        }
        let [a, b, c, d] = m.pieces();
        if c.color == d.color {
            return None;
        }
        let opposed = a.color != b.color;
        let first = if opposed { d.color } else { a.color };
        let mobile = if c.color == first {
            [c.role, d.role]
        } else {
            [d.role, c.role]
        };
        Some(Self { mobile, opposed })
    }
    fn normalize(
        self,
        board: &Board,
        extra: shakmaty::Bitboard,
    ) -> Option<([Square; 2], usize, shakmaty::Color)> {
        let side = if self.opposed {
            let white = (board.white() & extra).single_square()?;
            if board.role_at(white)? == self.mobile[0] {
                White
            } else {
                Black
            }
        } else if (board.pawns() & board.white()).any() {
            White
        } else {
            Black
        };
        let normalize = |s: Square| if side == White { s } else { s.flip_vertical() };
        let pair = if self.opposed {
            [side, !side]
                .map(|c| normalize((board.by_color(c) & board.pawns()).single_square().unwrap()))
        } else {
            [
                normalize(board.pawns().first()?),
                normalize(board.pawns().last()?),
            ]
        };
        let (pair, xor) = self.canonical(pair);
        Some((pair, xor, side))
    }
    pub fn pawns(self) -> [shakmaty::Piece; 2] {
        [
            Pawn.of(White),
            Pawn.of(if self.opposed { Black } else { White }),
        ]
    }
    // File order first so the dependency graph stays within a file pair.
    // Return the canonical pawns and the XOR transform for kings and pieces.
    pub fn canonical(self, pair: [Square; 2]) -> ([Square; 2], usize) {
        let order = |[a, b]: [Square; 2]| (a.file(), b.file(), a.rank(), b.rank());
        let mut best = (pair, 0);
        for h in [0, 7] {
            let [a, b] = pair.map(|s| Square::new((s.to_usize() ^ h) as u32));
            if order([a, b]) < order(best.0) {
                best = ([a, b], h)
            }
            if !self.opposed || self.mobile[0] == self.mobile[1] {
                let (swapped, xor) = if self.opposed {
                    ([b.flip_vertical(), a.flip_vertical()], h ^ 56)
                } else {
                    ([b, a], h)
                };
                if order(swapped) < order(best.0) {
                    best = (swapped, xor)
                }
            }
        }
        best
    }
}

/// Map a six-piece board to the same material and pawn squares as probing.
pub fn placement(board: &Board) -> Option<(Material<4>, [Square; 2])> {
    if board.occupied().count() != 6 || board.kings().count() != 2 || board.pawns().count() != 2 {
        return None;
    }
    let mut squares = (board.occupied() ^ board.kings()).into_iter();
    let m = Material::new(std::array::from_fn(|_| {
        board.piece_at(squares.next().unwrap()).unwrap()
    }));
    let family = Family::new(m)?;
    let (p, ..) = family.normalize(board, board.occupied() ^ board.kings() ^ board.pawns())?;
    Some((m, p))
}

pub fn id([a, b]: [Square; 2]) -> usize {
    a.to_usize() * 64 + b.to_usize()
}

const DIRECTORY: usize = 4097 * 4;

/// Nonempty payloads indexed by canonical pawn squares. The first entry
/// on each file pair includes its shared compression model.
pub fn segments(data: &[u8]) -> impl Iterator<Item = ([Square; 2], &[u8])> {
    (0..4096).filter_map(move |i| {
        let bytes = data.get(word(data, i * 4)?..word(data, i * 4 + 4)?)?;
        (!bytes.is_empty()).then(|| {
            (
                [Square::new(i as u32 / 64), Square::new(i as u32 % 64)],
                bytes,
            )
        })
    })
}

/// Number of nonempty pawn placements in a validated WDL or DTZ payload.
pub fn placement_count(data: &[u8]) -> io::Result<usize> {
    let dir = data.get(..DIRECTORY).ok_or_else(invalid)?;
    Ok(dir
        .as_chunks::<4>()
        .0
        .windows(2)
        .filter(|w| w[0] != w[1])
        .count())
}

#[cfg(feature = "encode")]
pub fn pack(mut segments: Vec<([Square; 2], Vec<u8>)>) -> io::Result<Vec<u8>> {
    segments.sort_unstable_by_key(|(p, _)| id(*p));
    let mut result = vec![0; DIRECTORY];
    let mut start = 0;
    for (p, bytes) in segments {
        let end = (id(p) + 1) * 4;
        if start >= end {
            return Err(invalid());
        }
        let offset = u32::try_from(result.len())
            .map_err(|_| invalid())?
            .to_le_bytes();
        for word in result[start..end].as_chunks_mut::<4>().0 {
            word.copy_from_slice(&offset)
        }
        result.extend(bytes);
        start = end;
    }
    let end = u32::try_from(result.len())
        .map_err(|_| invalid())?
        .to_le_bytes();
    for word in result[start..DIRECTORY].as_chunks_mut::<4>().0 {
        word.copy_from_slice(&end)
    }
    Ok(result)
}

fn files(index: usize) -> usize {
    ((index >> 6) & 7) * 8 + (index & 7)
}

/// Directly dispatch the 3 pawn splits and 4x4 possible officer pairs.
pub(crate) fn material(b: &Board) -> Option<usize> {
    static KEYS: std::sync::LazyLock<[[[usize; 4]; 4]; 3]> = std::sync::LazyLock::new(|| {
        use Role::*;
        const ROLES: [Role; 4] = [Knight, Bishop, Rook, Queen];
        std::array::from_fn(|pawns| {
            std::array::from_fn(|white| {
                std::array::from_fn(|black| {
                    Material::new([
                        Pawn.of(if pawns == 0 { Black } else { White }),
                        Pawn.of(if pawns == 2 { White } else { Black }),
                        ROLES[white].of(White),
                        ROLES[black].of(Black),
                    ])
                    .key()
                })
            })
        })
    });
    if b.pawns().count() != 2 {
        return None;
    }
    let rest = b.occupied() ^ b.kings() ^ b.pawns();
    let role = |c| {
        Some(b.role_at((rest & b.by_color(c)).single_square()?)? as usize - Role::Knight as usize)
    };
    Some(KEYS[(b.white() & b.pawns()).count()][role(White)?][role(Black)?])
}

pub(crate) struct Table {
    family: Family,
    material: usize,
    models: Vec<Slice>,
    by_files: [u8; 64],
    pub distances: Option<std::ops::Range<usize>>,
}

impl Table {
    pub fn load(m: Material<4>, data: &[u8]) -> io::Result<Self> {
        let family = Family::new(m).ok_or_else(invalid)?;
        let mut models = Vec::new();
        let mut by_files = [u8::MAX; 64];
        let mut prev = DIRECTORY;
        for i in 0..=4096 {
            let offset = word(data, i * 4).ok_or_else(invalid)?;
            if offset != prev {
                if i == 0 || offset > data.len() || offset < prev + 4 + PACKETS {
                    return Err(invalid());
                }
                let n = word(data, prev).ok_or_else(invalid)?;
                let j = files(i - 1);
                if by_files[j] == u8::MAX {
                    by_files[j] = models.len() as u8;
                    models.push(Slice::load(&data[prev..offset])?);
                } else if n != 0 {
                    return Err(invalid());
                }
                let end = prev + 4 + n + PACKETS;
                if end > offset || end + word(data, end - 4).ok_or_else(invalid)? != offset {
                    return Err(invalid());
                }
            }
            prev = offset;
        }
        if prev != data.len() || prev == DIRECTORY {
            return Err(invalid());
        }
        Ok(Self {
            family,
            material: m.key(),
            models,
            by_files,
            distances: None,
        })
    }

    pub fn load_distances(&mut self, range: std::ops::Range<usize>, data: &[u8]) -> io::Result<()> {
        if self.distances.is_some() || data.len() <= DIRECTORY || word(data, 0) != Some(DIRECTORY) {
            return Err(invalid());
        }
        let mut prev = DIRECTORY;
        for i in 1..=4096 {
            let end = word(data, i * 4).ok_or_else(invalid)?;
            if prev != end {
                let segment = data.get(prev..end).ok_or_else(invalid)?;
                let mut offset = (DTZ_GROUPS + 1) * 4;
                if word(segment, 0) != Some(offset) {
                    return Err(invalid());
                }
                for j in 1..=DTZ_GROUPS {
                    let next = word(segment, j * 4).ok_or_else(invalid)?;
                    if next < offset {
                        return Err(invalid());
                    }
                    offset = next;
                }
                if offset != segment.len() {
                    return Err(invalid());
                }
            }
            prev = end;
        }
        if prev != data.len() {
            return Err(invalid());
        }
        self.distances = Some(range);
        Ok(())
    }

    pub fn distance(&self, cache: &Cache, data: &[u8], board: &Board, turn: Color) -> Option<u8> {
        let (data, address) = self.locate(data, board, turn)?;
        let i = swap_mobile((address >> 12) as usize % COUNT);
        let group = i / 4;
        let (&mask, frame) = data
            .get(word(data, group * 4)?..word(data, group * 4 + 4)?)?
            .split_first()?;
        let bit = 1 << (i % 4);
        if mask & bit == 0 || mask > 15 {
            return None;
        }
        let wk = address as usize >> 6 & 63;
        let bk = address as usize & 63;
        let packet = (mask & (bit - 1)).count_ones() as usize;
        // Material, canonical pawn pair and group uniquely identify a frame
        // within the immutable archive. Grouping uses the swapped mobile order.
        let key = (address >> 25) * DTZ_GROUPS as u64 + group as u64;
        let mut frames = cache.dtz.lock().unwrap();
        let index = key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - frames.len().ilog2());
        frames[index as usize].read(
            key,
            frame,
            mask.count_ones() as usize * 4096,
            packet * 4096 + bk * 64 + wk,
        )
    }

    fn locate<'a>(&self, data: &'a [u8], board: &Board, turn: Color) -> Option<(&'a [u8], u64)> {
        let extra = board.occupied() ^ board.kings() ^ board.pawns();
        let (pair, xor, mut side) = self.family.normalize(board, extra)?;
        let key = id(pair);
        let start = word(data, key * 4)?;
        let end = word(data, key * 4 + 4)?;
        if end == start {
            return None;
        }
        let data = data.get(start..end)?;
        let flip = xor ^ if side == Black { 56 } else { 0 };
        if xor & 56 != 0 {
            side = !side
        }
        let [a, b] = [side, !side].map(|c| {
            (board.by_color(c) & extra)
                .single_square()
                .unwrap()
                .to_usize()
                ^ flip
        });
        let packet = 2 * (a * 64 + b) + usize::from(turn != side);
        let wk = board.king_of(side)?.to_usize() ^ flip;
        let bk = board.king_of(!side)?.to_usize() ^ flip;
        // The ordinary memo uses 32 address bits. Put the high five
        // bits of this 37-bit address above them with the material.
        let address = (self.material as u64) << 37
            | (key as u64) << 25
            | ((packet << 12) | (wk << 6) | bk) as u64;
        Some((data, address))
    }

    pub fn lookup(&self, tb: &Tablebase, data: &[u8], board: &Board, turn: Color) -> Option<Wdl> {
        let (data, address) = self.locate(data, board, turn)?;
        let key = (address >> 25) as usize & 4095;
        tb.wdl
            .lookup((address >> 32) as usize, address as u32 as usize, || {
                let value = (|| {
                    let model = &self.models[self.by_files[files(key)] as usize];
                    let (value, recover) = model.lookup(&tb.slice_cache, data, address)?;
                    if !recover || value == Some(Wdl::Win) {
                        return value;
                    }
                    let resolved = rules::captures(tb, board, turn, value.unwrap_or(Wdl::Loss))?;
                    if value.is_some() || resolved == Wdl::Win {
                        Some(resolved)
                    } else {
                        None
                    }
                })();
                Some(match value {
                    Some(Wdl::Win) => 1,
                    Some(Wdl::Loss) => 2,
                    Some(Wdl::Draw) => 3,
                    None => 4,
                })
            })
            .and_then(|n| match n {
                1 => Some(Wdl::Win),
                2 => Some(Wdl::Loss),
                3 => Some(Wdl::Draw),
                _ => None,
            })
    }
}

#[cfg(feature = "encode")]
impl Slice {
    /// Check all four answers at every legal pair of king squares, even
    /// when one of the masks is represented by a constant.
    pub fn verify(&self, data: &[u8], rows: impl Fn(usize) -> [Row; 64]) -> io::Result<()> {
        let directory = 4 + word(data, 0).ok_or_else(invalid)?;
        for i in 0..COUNT {
            let (tag, bytes) = packet(data, directory, i).ok_or_else(invalid)?;
            let mut decoder = Decoder::new(bytes, &self.models);
            let orientation = decoder.as_mut().map_or(0, |d| self.orientation(tag, d));
            let mut sets = [[0; 64]; 3];
            for (j, plane) in sets.iter_mut().enumerate() {
                match (tag >> (2 * j)) & 3 {
                    FULL => {
                        plane.fill(!0);
                        break;
                    }
                    MIXED => {
                        decoder
                            .as_mut()
                            .and_then(|d| d.plane(plane, 0, row::START, 64))
                            .ok_or_else(invalid)?;
                        super::orient(plane, orientation >> (2 * j));
                    }
                    0 => (),
                    _ => return Err(invalid()),
                }
            }
            if !bytes.is_empty() && !decoder.is_some_and(|d| d.done()) {
                return Err(invalid());
            }
            for (k, r) in rows(i).into_iter().enumerate() {
                let win = sets[0][k]
                    | if tag & RECOVER != 0 {
                        r.winning_capture
                    } else {
                        0
                    };
                let escape = if tag & RECOVER != 0 {
                    r.drawing_capture
                } else {
                    0
                };
                let loss = sets[1][k] & !win & !escape;
                let draw = (sets[2][k] | (sets[1][k] & escape)) & !(win | loss);
                if [win, loss, draw].map(|m| m & r.valid) != [r.win, r.loss, r.draw] {
                    return Err(io::Error::other(format!(
                        "slice round trip failed at packet {i} row {k}"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn distance_frame_reuse_and_failed_replacement() {
        let mut frame = Frame::default();
        let compressed = zstd::bulk::compress(&[0, 1, 100, 101], 1).unwrap();
        assert_eq!(frame.read(7, &compressed, 4, 1), Some(1));
        assert_eq!(frame.read(7, &[], 4, 2), Some(100));
        assert_eq!(frame.read(7, &[], 4, 0), None);
        assert_eq!(frame.read(7, &[], 4, 3), None);
        // An invalid stream or length must leave neither key cached.
        assert_eq!(frame.read(8, &compressed, 5, 1), None);
        assert_eq!(frame.read(7, &[], 4, 1), None);
        assert_eq!(frame.read(8, &[], 4, 1), None);
        assert_eq!(frame.read(7, &compressed, 4, 1), Some(1));
    }

    #[test]
    fn legacy_transpose_survives_failed_cache_replacement() {
        let models = Models::load(
            &8u16.to_le_bytes().repeat(256 * LEGACY_MODELS),
            LEGACY_MODELS,
        )
        .unwrap();
        let model = Slice { models };
        // Eight empty rows, then 56 full rows. In the old transposed
        // layout the black king picks the row for every plane.
        let stream = [0x40, 0x0c, 0, 0xc0, 5];
        let mut data = vec![0; 4 + PACKETS];
        let tag = MIXED | TRANSPOSED;
        data[8..10].copy_from_slice(&entry(tag, stream.len()).unwrap());
        data.extend(stream);
        let cache = Cache::default();
        let key = 1u64 << 37;
        let win = key | 16;
        let unknown = key | (16 << 6);
        assert_eq!(model.lookup(&cache, &data, unknown), Some((None, false)));
        assert_eq!(
            model.lookup(&cache, &data, win),
            Some((Some(Wdl::Win), false))
        );

        // Both king pairs share one decoded packet.
        assert_eq!(cache.wdl.lock().unwrap().iter().flatten().count(), 1);

        // A different material maps to the same slot. An empty stream
        // must not reset the cached row counts under the first key.
        let mut broken = data.clone();
        broken[8..10].copy_from_slice(&entry(tag, 0).unwrap());
        assert_eq!(model.lookup(&cache, &broken, win | (1 << 44)), None);
        assert_eq!(
            model.lookup(&cache, &data, win),
            Some((Some(Wdl::Win), false))
        );
    }

    // A synthetic packet with a different result on each of three
    // neighboring black king squares. All other coordinates are unknown.
    #[test]
    fn partial_answers_survive_mapping_and_color_reversal() {
        use crate::{BYTES, format};
        use shakmaty::{
            CastlingMode, Chess, EnPassantMode, Position, Role::Rook, Square::*, fen::Fen,
        };
        let packet_index = 2 * (C2.to_usize() * 64 + D8.to_usize());
        let layer = encode(|i| {
            let mut rows = [Row {
                valid: u64::MAX,
                ..Row::default()
            }; 64];
            let r = &mut rows[E3.to_usize()];
            if i == packet_index + 128 {
                r.win = 1 << F7.to_usize();
            }
            if i == packet_index {
                r.win = 1 << F7.to_usize();
                r.loss = (1 << G7.to_usize()) | (1 << F6.to_usize());
                r.draw = 1 << E7.to_usize();
            }
            rows
        })
        .unwrap();
        let encoder = Codebook::train(std::iter::once(&layer)).unwrap();
        let data = pack(vec![
            ([A4, B6], encoder.write(&layer, false).unwrap()),
            ([A4, B5], encoder.write(&layer, true).unwrap()),
        ])
        .unwrap();
        let m = Material::new([
            Pawn.of(White),
            Pawn.of(Black),
            Rook.of(White),
            Rook.of(Black),
        ]);
        let base = Tablebase::from_sliders(&[0; BYTES], None);
        let mut records = base.records().to_vec();
        records.extend(format::record(m.key(), format::Kind::Slices, &data));
        let tb = Tablebase::from_records(records.clone()).unwrap();
        let frames = encode_distances(|i| {
            if i == packet_index + 128 {
                return Some([5; 4096]);
            }
            if i != packet_index {
                return None;
            }
            let mut packet = [u8::MAX; 4096];
            packet[E3.to_usize() * 64 + F7.to_usize()] = 37;
            packet[E3.to_usize() * 64 + G7.to_usize()] = 100;
            packet[E3.to_usize() * 64 + F6.to_usize()] = 0;
            Some(packet)
        })
        .unwrap();
        let distances = pack(vec![([A4, B6], frames)]).unwrap();
        let record = format::record(m.key(), format::Kind::Distances, &distances);
        records.extend(&record);
        let with_dtz = Tablebase::from_records(records.clone()).unwrap();
        assert_eq!(with_dtz.has_dtz(m.key()), Some(true));
        records.extend(record);
        assert!(Tablebase::from_records(records).is_err());
        assert_eq!(tb.max_pieces(), 6);
        assert_eq!(tb.has_dtz(m.key()), Some(false));
        for (fen, expected, expected_dtz) in [
            (
                "3r4/5k2/1p6/8/P7/4K3/2R5/8 w - - 0 1",
                Some(Wdl::Win),
                Some(37),
            ),
            (
                "4r3/2k5/6p1/8/7P/3K4/5R2/8 w - - 0 1",
                Some(Wdl::Win),
                Some(37),
            ),
            (
                "3r4/6k1/1p6/8/P7/4K3/2R5/8 w - - 0 1",
                Some(Wdl::Loss),
                Some(-100),
            ),
            (
                "3r4/4k3/1p6/8/P7/4K3/2R5/8 w - - 0 1",
                Some(Wdl::Draw),
                Some(0),
            ),
            ("3r4/7k/1p6/8/P7/4K3/2R5/8 w - - 0 1", None, None),
            ("3r4/5k2/1p6/8/P7/4K3/2R5/8 b - - 0 1", None, None),
            ("3r4/5k2/1p6/P7/8/4K3/2R5/8 w - - 0 1", None, None),
            (
                "3r4/5k2/1p6/8/P7/4K3/3R4/8 w - - 0 1",
                Some(Wdl::Win),
                Some(5),
            ),
            (
                "3r4/8/1p3k2/8/P7/4K3/2R5/8 w - - 0 1",
                Some(Wdl::Loss),
                None,
            ),
            ("3r4/5k2/8/1p6/P7/4K3/2R5/8 w - - 0 1", Some(Wdl::Win), None),
        ] {
            let pos: Chess = fen
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let mirror = pos
                .to_setup(EnPassantMode::Legal)
                .into_mirrored()
                .position::<Chess>(CastlingMode::Standard)
                .unwrap();
            for p in [pos, mirror] {
                let b = p.board();
                assert_eq!(tb.probe_wdl(&p).ok(), expected, "{fen}");
                assert_eq!(
                    tb.probe_wdl_stockfish(
                        b.white().0,
                        b.black().0,
                        b.pawns().0,
                        0,
                        0,
                        b.rooks().0,
                        0,
                        b.kings().0,
                        i32::from(p.turn() == Black),
                        64
                    )
                    .ok(),
                    expected
                );
                assert_eq!(tb.probe_dtz(&p), (expected == Some(Wdl::Draw)).then_some(0));
                assert_eq!(with_dtz.probe_dtz(&p), expected_dtz);
                assert_eq!(
                    with_dtz.probe_dtz_stockfish(
                        b.white().0,
                        b.black().0,
                        b.pawns().0,
                        0,
                        0,
                        b.rooks().0,
                        0,
                        b.kings().0,
                        i32::from(p.turn() == Black),
                        64
                    ),
                    expected_dtz
                );
            }
        }
    }

    #[test]
    fn every_directory_shape_and_offset() {
        let mut dir = vec![];
        let mut stream = vec![];
        let mut expected = vec![];
        for i in 0..COUNT {
            if i % BLOCK == 0 {
                dir.extend_from_slice(&(stream.len() as u32).to_le_bytes());
            }
            let tag = SHAPES[i % 15] | ((i % 4) as u8) << 6;
            let len = (i * 251) % 1024;
            let start = stream.len();
            dir.extend_from_slice(&entry(tag, len).unwrap());
            stream.resize(start + len, i as u8);
            expected.push((tag, start..start + len));
        }
        dir.extend_from_slice(&(stream.len() as u32).to_le_bytes());
        assert_eq!(dir.len(), PACKETS);
        dir.extend(&stream);
        for (i, (tag, range)) in expected.into_iter().enumerate() {
            assert_eq!(packet(&dir, 0, i).unwrap(), (tag, &stream[range]));
        }
        assert!(entry(0, 1024).is_err());
        assert!(entry(3, 0).is_err());
    }
    #[test]
    fn dispatch_matches_material_for_every_four_piece_signature() {
        use shakmaty::{Role::King, Square::*};
        for m in Material::<4>::classes() {
            for flip in [false, true] {
                let mut b = Board::empty();
                b.set_piece_at(A1, King.of(White));
                b.set_piece_at(H8, King.of(Black));
                for (mut p, s) in m.pieces().into_iter().zip([A3, B3, C3, D3]) {
                    if flip {
                        p.color = !p.color
                    }
                    b.set_piece_at(s, p);
                }
                assert_eq!(
                    material(&b),
                    Family::new(m).map(|_| m.key()),
                    "{}",
                    m.name()
                );
            }
        }
    }

    #[test]
    fn partial_decoder_resumes_across_wins_losses_draws_and_misses() {
        let input = |packet: usize| {
            std::array::from_fn(|x| {
                let mut r = Row {
                    valid: u64::MAX,
                    ..Row::default()
                };
                if packet == 0 || packet == 1 {
                    for y in 0..64 {
                        let bit = 1 << y;
                        match (x / 3 + (y / 5) * (1 + packet) + packet) % 4 {
                            0 => r.win |= bit,
                            1 => r.loss |= bit,
                            2 => r.draw |= bit,
                            _ => (),
                        }
                    }
                }
                r
            })
        };
        let layer = encode(input).unwrap();
        let data = Codebook::train(std::iter::once(&layer))
            .unwrap()
            .write(&layer, true)
            .unwrap();
        let model = Slice::load(&data).unwrap();
        let cache = Cache::default();
        for packet in [0, 1, 0] {
            let rows = input(packet);
            for i in 0..4096 {
                // Visit early and late rows in both orientations.
                let square = (i * 193) % 4096;
                let r = rows[square >> 6];
                let bit = 1 << (square & 63);
                let expected = if r.win & bit != 0 {
                    Some(Wdl::Win)
                } else if r.loss & bit != 0 {
                    Some(Wdl::Loss)
                } else if r.draw & bit != 0 {
                    Some(Wdl::Draw)
                } else {
                    None
                };
                let address = (1234u64 << 37) | ((packet << 12) | square) as u64;
                assert_eq!(model.lookup(&cache, &data, address).unwrap().0, expected);
            }
        }
    }
}
