//! Flat archive of independent material records. The material key includes
//! arity. Record headers contain three little-endian u32s (key, kind, size).
//! The archive ends with a digest covering the headers and payloads.
use crate::{
    BYTES, Wdl, codec, dense,
    index::{self, Indexed},
    material::{Material, material_name},
    rules,
};
use memmap2::Mmap;
use shakmaty::{Board, Color, Color::*, Piece, Role::*};
use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    path::Path,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

const MAGIC: &[u8; 8] = b"TBCLASS1";
const SLIDER: u32 = 1;
pub const DENSE: u32 = 2;
pub const OUTCOMES: u32 = 3;
pub const DISTANCES: u32 = 4;
pub const BARE_KING: u32 = 5;
pub const OVERHEAD: usize = MAGIC.len() + blake3::OUT_LEN;

pub(crate) fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid material archive")
}

/// Stream records without retaining a second copy of the generated database.
pub struct Writer<W> {
    out: W,
    hash: blake3::Hasher,
}
impl<W: Write> Writer<W> {
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(MAGIC)?;
        Ok(Self {
            out,
            hash: blake3::Hasher::new(),
        })
    }
    pub fn append(&mut self, records: &[u8]) -> io::Result<()> {
        self.hash.update(records);
        self.out.write_all(records)
    }
    pub fn finish(mut self) -> io::Result<()> {
        self.out.write_all(self.hash.finalize().as_bytes())
    }
}

pub fn record_header(key: usize, kind: u32, size: usize) -> [u8; 12] {
    [key as u32, kind, size as u32]
        .map(u32::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap()
}

pub fn record(key: usize, kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend(record_header(key, kind, payload.len()));
    out.extend_from_slice(payload);
    out
}

enum Source {
    Memory(Vec<u8>),
    Mapped(Mmap),
}
impl Source {
    fn records(&self) -> &[u8] {
        match self {
            Self::Memory(v) => v,
            Self::Mapped(m) => &m[8..m.len() - 32],
        }
    }
}

pub(crate) enum Representation {
    Draw,
    Pawn(Option<Box<[OnceLock<Vec<u8>>; 64]>>),
    Slider {
        bits: Range<usize>,
        plies: Option<Range<usize>>,
    },
    Dense(dense::Dense),
    Packets(Box<Packets>),
}

pub(crate) struct Table {
    pub key: usize,
    pieces: Vec<Piece>,
    pub repr: Representation,
}

enum Geometry {
    Pair(Material<2>),
    Triple(Material<3>),
}
pub(crate) struct Packets {
    geometry: Geometry,
    wdl: Range<usize>,
    outcomes: codec::Outcomes,
    pub losses: Option<(Range<usize>, codec::dtz::Distances)>,
}

/// All representations share one material directory and one cache namespace.
pub struct Tablebase {
    source: Source,
    tables: Vec<Option<Table>>,
    max: usize,
    masks: Mutex<codec::Cache>,
    distances: Mutex<codec::dtz::Cache>,
    pub(crate) wins: Memo,
    wdl: Memo,
}

// A slot keeps the complete canonical address and result in one word.
// A collision can only cause a miss, even with concurrent readers.
pub(crate) struct Memo(Vec<AtomicU64>);

impl Memo {
    fn new() -> Self {
        Self((0..16384).map(|_| AtomicU64::new(0)).collect())
    }

    pub(crate) fn lookup(
        &self,
        key: usize,
        i: usize,
        compute: impl FnOnce() -> Option<u8>,
    ) -> Option<u8> {
        let key = ((key as u64) << 32) | i as u64;
        let idx = key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - self.0.len().ilog2());
        let slot = &self.0[idx as usize];
        let cached = slot.load(Ordering::Relaxed);
        if cached != 0 && cached >> 8 == key {
            return Some(cached as u8);
        }
        let value = compute()?;
        slot.store((key << 8) | u64::from(value), Ordering::Relaxed);
        Some(value)
    }
}

impl Tablebase {
    /// Construct the base classes from the two slider bitmaps and optional plies.
    pub fn from_sliders(bits: &[u8], plies: Option<&[u8]>) -> Self {
        assert_eq!(bits.len(), BYTES);
        assert!(plies.is_none_or(|d| d.len() == BYTES * 8));
        let mut records = Vec::new();
        for (i, role) in [Queen, Rook].into_iter().enumerate() {
            let mut v = bits[i * BYTES / 2..(i + 1) * BYTES / 2].to_vec();
            if let Some(d) = plies {
                v.extend_from_slice(&d[i * BYTES * 4..(i + 1) * BYTES * 4])
            }
            records.extend(record(Material::new([role.of(White)]).key(), SLIDER, &v));
        }
        Self::from_records(records).expect("valid slider tables")
    }
    pub fn records(&self) -> &[u8] {
        self.source.records()
    }
    pub(crate) fn bytes(&self, range: &Range<usize>) -> &[u8] {
        &self.records()[range.clone()]
    }
    /// Load an in-memory sequence of records produced by the generator.
    pub fn from_records(records: Vec<u8>) -> io::Result<Self> {
        Self::parse(Source::Memory(records))
    }
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut out = Writer::new(File::create_new(path)?)?;
        out.append(self.records())?;
        out.finish()
    }
    /// Replace archives by atomic rename. Never modify a mapped file in place.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let f = File::open(path)?;
        if f.metadata()?.len() < OVERHEAD as u64 {
            return Err(invalid());
        }
        // SAFETY: the database is immutable for the lifetime of its readers.
        let data = unsafe { Mmap::map(&f)? };
        let (body, digest) = data.split_at(data.len() - 32);
        if !body.starts_with(MAGIC) || blake3::hash(&body[8..]).as_bytes() != digest {
            return Err(invalid());
        }
        Self::parse(Source::Mapped(data))
    }

    fn parse(source: Source) -> io::Result<Self> {
        let data = source.records();
        let mut tables: Vec<Option<Table>> = (0..Material::<3>::END).map(|_| None).collect();
        let pairs = Material::<2>::classes();
        let triples = Material::<3>::classes();
        let mut max = 3;
        let mut pos = 0;
        while pos < data.len() {
            let header = data.get(pos..pos + 12).ok_or_else(invalid)?;
            let word = |n: usize| u32::from_le_bytes(header[n..n + 4].try_into().unwrap());
            let (key, kind, len) = (word(0) as usize, word(4), word(8) as usize);
            pos += 12;
            let range = pos..pos.checked_add(len).ok_or_else(invalid)?;
            let payload = data.get(range.clone()).ok_or_else(invalid)?;
            let entry = tables.get_mut(key).ok_or_else(invalid)?;
            if kind == DISTANCES {
                let Some(Table {
                    repr: Representation::Packets(p),
                    ..
                }) = entry
                else {
                    return Err(invalid());
                };
                if p.losses.is_some() || !p.outcomes.has_losses() {
                    return Err(invalid());
                }
                let slots = match p.geometry {
                    Geometry::Pair(m) => m.layout().len(),
                    Geometry::Triple(m) => m.layout().len(),
                };
                p.losses = Some((
                    range,
                    codec::dtz::Distances::load(payload, slots / codec::SIDE)?,
                ));
            } else {
                if entry.is_some() {
                    return Err(invalid());
                }
                let (pieces, repr) = if kind == SLIDER {
                    let mat = [Queen, Rook]
                        .map(|r| Material::new([r.of(White)]))
                        .into_iter()
                        .find(|m| m.key() == key)
                        .ok_or_else(invalid)?;
                    let mid = pos + BYTES / 2;
                    let plies = match len {
                        n if n == BYTES / 2 => None,
                        n if n == BYTES / 2 + BYTES * 4 => Some(mid..range.end),
                        _ => return Err(invalid()),
                    };
                    (
                        mat.with_kings(),
                        Representation::Slider {
                            bits: pos..mid,
                            plies,
                        },
                    )
                } else if let Some(&mat) = pairs.iter().find(|m| m.key() == key) {
                    (
                        mat.with_kings(),
                        load_class(mat, Geometry::Pair(mat), kind, range, payload)?,
                    )
                } else if let Some(&mat) = triples.iter().find(|m| m.key() == key) {
                    (
                        mat.with_kings(),
                        load_class(mat, Geometry::Triple(mat), kind, range, payload)?,
                    )
                } else {
                    return Err(invalid());
                };
                max = max.max(pieces.len());
                *entry = Some(Table { key, pieces, repr });
            }
            pos += len;
        }
        let mut dtz = true;
        for role in [Queen, Rook] {
            let key = Material::new([role.of(White)]).key();
            let Some(Table {
                repr: Representation::Slider { plies, .. },
                ..
            }) = &tables[key]
            else {
                return Err(invalid());
            };
            dtz &= plies.is_some();
        }
        for t in tables.iter().flatten() {
            if let Representation::Packets(p) = &t.repr
                && p.outcomes.has_losses() != p.losses.is_some()
            {
                return Err(invalid());
            }
        }
        // These exact classes require no payload. Pawn distances use the
        // slider tables for promotion and are initialized on demand.
        for role in [None, Some(Pawn), Some(Knight), Some(Bishop)] {
            let (key, pieces) = if let Some(r) = role {
                let m = Material::new([r.of(White)]);
                (m.key(), m.with_kings())
            } else {
                (0, Material::new([]).with_kings())
            };
            let repr = if role == Some(Pawn) {
                Representation::Pawn(
                    dtz.then(|| Box::new(std::array::from_fn(|_| OnceLock::new()))),
                )
            } else {
                Representation::Draw
            };
            tables[key] = Some(Table { key, pieces, repr });
        }
        Ok(Self {
            source,
            tables,
            max,
            masks: Mutex::new(codec::Cache::new()),
            distances: Mutex::default(),
            wins: Memo::new(),
            wdl: Memo::new(),
        })
    }

    pub fn max_pieces(&self) -> usize {
        self.max
    }
    pub fn material_classes(&self) -> Vec<Vec<Piece>> {
        self.tables
            .iter()
            .flatten()
            .map(|t| t.pieces.clone())
            .collect()
    }
    /// Expose per-class payloads to benchmark coverage and change detection.
    pub fn visit_payloads(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        for t in self.tables.iter().flatten() {
            let (w, d): (&[u8], Option<&[u8]>) = match &t.repr {
                Representation::Draw => (&[], None),
                Representation::Pawn(c) => (&[], c.as_ref().map(|_| &[][..])),
                Representation::Slider { bits, plies } => {
                    (self.bytes(bits), plies.as_ref().map(|r| self.bytes(r)))
                }
                Representation::Dense(t) => (&t.bits, Some(&t.losses.plies)),
                Representation::Packets(p) => (
                    self.bytes(&p.wdl),
                    p.losses.as_ref().map(|(r, _)| self.bytes(r)),
                ),
            };
            visit(&material_name(&t.pieces), w, d);
        }
    }
    pub(crate) fn clear_memos(&self) {
        for entry in self.wdl.0.iter().chain(&self.wins.0) {
            entry.store(0, Ordering::Relaxed)
        }
    }

    pub(crate) fn locate(&self, board: &Board, turn: Color) -> Option<(&Table, usize)> {
        let (key, i) = match board.occupied().count() {
            2 => (0, 0),
            3 => {
                let sq = (board.occupied() ^ board.kings()).single_square()?;
                let mat = Material::new([board.role_at(sq)?.of(White)]);
                (
                    mat.key(),
                    crate::index(board, turn).unwrap_or(0) % (BYTES * 4),
                )
            }
            4 => {
                let (m, i) = index::address::<2>(board, turn);
                (m.key(), i)
            }
            5 => {
                let (m, i) = index::address::<3>(board, turn);
                (m.key(), i)
            }
            _ => return None,
        };
        Some((self.tables.get(key)?.as_ref()?, i))
    }

    pub(crate) fn lookup(&self, board: &Board, turn: Color) -> Option<Wdl> {
        let (t, i) = self.locate(board, turn)?;
        match &t.repr {
            Representation::Draw => Some(Wdl::Draw),
            Representation::Pawn(_) => {
                rules::probe_kpk(board.white(), board.black(), board.pawns(), turn)
            }
            Representation::Slider { bits, .. } => {
                Some(if self.bytes(bits)[i / 8] & (1 << (i % 8)) == 0 {
                    Wdl::Draw
                } else if i % 2 == 0 {
                    Wdl::Win
                } else {
                    Wdl::Loss
                })
            }
            Representation::Dense(d) => Some(dense::read(&d.bits, i)),
            Representation::Packets(p) => {
                let code = self.wdl.lookup(t.key, i, || {
                    let result = match p.geometry {
                        Geometry::Pair(m) => p.resolve(self, board, turn, m, i),
                        Geometry::Triple(m) => p.resolve(self, board, turn, m, i),
                    }?;
                    Some(match result {
                        Wdl::Win => 1,
                        Wdl::Loss => 2,
                        Wdl::Draw => 0,
                    })
                })?;
                Some(match code {
                    1 => Wdl::Win,
                    2 => Wdl::Loss,
                    _ => Wdl::Draw,
                })
            }
        }
    }
    pub(crate) fn loss_at(&self, t: &Table, i: usize) -> Option<u8> {
        match &t.repr {
            Representation::Dense(d) => Some(d.losses.get(&d.bits, i)),
            Representation::Packets(p) => match p.geometry {
                Geometry::Pair(m) => p.loss(self, m, i),
                Geometry::Triple(m) => p.loss(self, m, i),
            },
            _ => None,
        }
    }
}

fn load_class<const N: usize>(
    mat: Material<N>,
    geometry: Geometry,
    kind: u32,
    range: Range<usize>,
    data: &[u8],
) -> io::Result<Representation>
where
    Material<N>: Indexed<N>,
{
    match kind {
        DENSE => Ok(Representation::Dense(dense::Dense::load(
            data,
            mat.layout().len(),
        )?)),
        OUTCOMES | BARE_KING => Ok(Representation::Packets(Box::new(Packets {
            geometry,
            wdl: range,
            outcomes: codec::Outcomes::load(mat, data, kind == BARE_KING)?,
            losses: None,
        }))),
        _ => Err(invalid()),
    }
}

impl Packets {
    fn resolve<const N: usize>(
        &self,
        tb: &Tablebase,
        board: &Board,
        turn: Color,
        mat: Material<N>,
        i: usize,
    ) -> Option<Wdl>
    where
        Material<N>: Indexed<N>,
    {
        let data = tb.bytes(&self.wdl);
        let outcomes = &self.outcomes;
        if outcomes.bare() && board.by_color(turn).count() == 1 {
            return rules::bare_king(tb, board, turn, outcomes.quiet_result(data, i), |child| {
                let (_, j) = index::address::<N>(child, !turn);
                Some(outcomes.lookup(data, &tb.masks, mat, j)?.0)
            });
        }
        let (mut value, flags) = outcomes.lookup(data, &tb.masks, mat, i)?;
        if flags & codec::CAPTURES != 0 {
            value = rules::captures(tb, board, turn, value)?
        }
        if value != Wdl::Win
            && flags & codec::PUSH != 0
            && rules::pawn_win(board, turn, |child| {
                let (_, j) = index::address::<N>(child, !turn);
                Some(outcomes.masks_at(data, &tb.masks, mat, j)?.0 == codec::FULL)
            })?
        {
            return Some(Wdl::Win);
        }
        Some(value)
    }
    fn loss<const N: usize>(&self, tb: &Tablebase, mat: Material<N>, i: usize) -> Option<u8>
    where
        Material<N>: Indexed<N>,
    {
        let (range, dist) = self.losses.as_ref()?;
        tb.distances
            .lock()
            .unwrap()
            .lookup(dist, tb.bytes(range), mat, i, || {
                self.outcomes
                    .losses(tb.bytes(&self.wdl), &tb.masks, mat, i / codec::SIDE)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_records_are_rejected() {
        let base = Tablebase::from_sliders(&[0; BYTES], None);
        let records = base.records();
        let rejects =
            |extra: &[u8]| assert!(Tablebase::from_records([records, extra].concat()).is_err());
        rejects(records);
        rejects(&[0]);
        let m = Material::new([Rook.of(White), Rook.of(Black)]);
        rejects(&record(m.key(), DISTANCES, &[]));
        rejects(&record(m.key(), 99, &[]));
        rejects(&record(usize::MAX, DENSE, &[]));
        rejects(&record_header(m.key(), DENSE, 8));
    }
}
