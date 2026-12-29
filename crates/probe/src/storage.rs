//! Load material records and dispatch probes.
use crate::format::{self, Kind, Kind::*, OVERHEAD, Writer, invalid, record};
use crate::{
    BYTES, Wdl,
    compression::{dense, nnue, packets},
    format::packet,
    index::{self, Indexed},
    material::{Material, material_name},
    rules,
};
use memmap2::Mmap;
use shakmaty::{Board, Color, Color::*, Piece, Role::*};
use std::{
    fs::File,
    io,
    ops::Range,
    path::Path,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

// Ranges refer to the logical concatenation of record streams. Each payload
// lives in exactly one map, shared by all Stockfish processes using that tier.
enum Source {
    Memory(Vec<u8>),
    Mapped(Vec<Layer>),
}
struct Layer {
    map: Mmap,
    start: usize,
    skip: usize,
}
impl Layer {
    fn data(&self) -> &[u8] {
        &format::body(&self.map)[self.skip..]
    }
}
impl Source {
    fn chunks(&self) -> impl Iterator<Item = (usize, &[u8])> {
        let (memory, layers): (_, &[Layer]) = match self {
            Self::Memory(v) => (Some((0, v.as_slice())), &[]),
            Self::Mapped(m) => (None, m),
        };
        memory
            .into_iter()
            .chain(layers.iter().map(|l| (l.start, l.data())))
    }
    fn bytes(&self, r: &Range<usize>) -> &[u8] {
        match self {
            Self::Memory(v) => &v[r.clone()],
            Self::Mapped(m) => {
                let layer = m.iter().rev().find(|l| l.start <= r.start).unwrap();
                &layer.data()[r.start - layer.start..r.end - layer.start]
            }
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
    Slices(Box<packets::slices::Table>),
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
enum Masks {
    Neural(nnue::Table),
    Packed(packets::Outcomes),
    Rows(packets::rows::Rows),
}

impl Masks {
    fn has_losses(&self) -> bool {
        match self {
            Self::Packed(p) => p.has_losses(),
            Self::Rows(_) | Self::Neural(_) => true,
        }
    }
}

pub(crate) struct Packets {
    geometry: Geometry,
    wdl: Range<usize>,
    outcomes: Masks,
    pub losses: Option<(Range<usize>, packets::dtz::Distances)>,
}

/// All representations share one material directory and one cache namespace.
pub struct Tablebase {
    source: Source,
    joined: OnceLock<Vec<u8>>,
    tables: Vec<Option<Table>>,
    pub(crate) sparse: std::collections::BTreeMap<usize, Range<usize>>,
    max: usize,
    // Bit n is set when at least one slice class has n pawns.
    pub(crate) slice_pawn_counts: u32,
    masks: Mutex<packets::Cache>,
    distances: Mutex<packets::dtz::Cache>,
    pub(crate) wins: Memo,
    pub(crate) wdl: Memo,
    pub(crate) slice_cache: packets::slices::Cache,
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
            records.extend(record(Material::new([role.of(White)]).key(), Slider, &v));
        }
        Self::from_records(records).expect("valid slider tables")
    }
    /// Contiguous input for legacy solvers. Only materialize it on demand.
    pub fn records(&self) -> &[u8] {
        match &self.source {
            Source::Memory(v) => v,
            Source::Mapped(m) if m.len() == 1 => m[0].data(),
            Source::Mapped(_) => self.joined.get_or_init(|| {
                self.source
                    .chunks()
                    .map(|(_, b)| b)
                    .collect::<Vec<_>>()
                    .concat()
            }),
        }
    }
    /// Iterate over the individual streams without copying their payloads.
    pub fn streams(&self) -> impl Iterator<Item = &[u8]> {
        self.source.chunks().map(|(_, b)| b)
    }
    pub(crate) fn bytes(&self, range: &Range<usize>) -> &[u8] {
        self.source.bytes(range)
    }
    /// Load an in-memory sequence of records produced by the generator.
    pub fn from_records(records: Vec<u8>) -> io::Result<Self> {
        Self::parse(Source::Memory(records))
    }
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut out = Writer::new(File::create_new(path)?)?;
        for data in self.streams() {
            out.append(data)?;
        }
        out.finish()
    }
    /// Replace archives by atomic rename. Never modify a mapped file in place.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut layers = Vec::new();
        let mut start = 0;
        let mut parent = None;
        for file in format::files(path.as_ref()) {
            let f = File::open(&file)?;
            if f.metadata()?.len() < OVERHEAD as u64 {
                return Err(invalid());
            }
            // SAFETY: layers are immutable and replaced by rename, never modified in place.
            let map = unsafe { Mmap::map(&f)? };
            let (skip, digest) = format::layer(&map, parent)?;
            parent = Some(digest);
            let layer = Layer { map, start, skip };
            start += layer.data().len();
            layers.push(layer);
        }
        Self::parse(Source::Mapped(layers))
    }

    fn parse(source: Source) -> io::Result<Self> {
        let mut tables: Vec<Option<Table>> = (0..format::first_key(4)).map(|_| None).collect();
        let pairs = Material::<2>::classes();
        let triples = Material::<3>::classes();
        let mut sparse = std::collections::BTreeMap::new();
        let mut max = 3;
        let mut slice_pawn_counts = 0;
        for record in source.chunks().flat_map(|(offset, data)| {
            format::records(data).map(move |r| {
                r.map(|mut r| {
                    r.payload.start += offset;
                    r.payload.end += offset;
                    r
                })
            })
        }) {
            let format::Record {
                key,
                kind,
                payload: range,
                ..
            } = record?;
            let pos = range.start;
            let len = range.len();
            let payload = source.bytes(&range);
            if kind == Sparse {
                let men = crate::sparse::pieces(key)?.len();
                crate::sparse::validate(payload, men)?;
                if tables.get(key).is_some_and(Option::is_some)
                    || sparse.insert(key, range).is_some()
                {
                    return Err(invalid());
                }
                max = max.max(men);
                continue;
            }
            if sparse.contains_key(&key) {
                return Err(invalid());
            }
            if key >= tables.len() && kind == Slices && key < format::first_key(5) {
                tables.resize_with(key + 1, || None);
            }
            let entry = tables.get_mut(key).ok_or_else(invalid)?;
            if kind == Distances {
                if let Some(Table {
                    repr: Representation::Slices(p),
                    ..
                }) = entry
                {
                    p.load_distances(range, payload)?;
                    continue;
                }
                let Some(Table {
                    repr: Representation::Packets(p),
                    ..
                }) = entry
                else {
                    return Err(invalid());
                };
                // Exact loss masks can be probed on their own. Their optional
                // distance stream must follow the masks, possibly in a later layer.
                if p.losses.is_some() || !p.outcomes.has_losses() {
                    return Err(invalid());
                }
                let slots = match p.geometry {
                    Geometry::Pair(m) => m.layout().len(),
                    Geometry::Triple(m) => m.layout().len(),
                };
                p.losses = Some((
                    range,
                    packets::dtz::Distances::load(payload, slots / packet::SIDE)?,
                ));
            } else {
                if kind == Slices
                    && let Some(Table {
                        repr: Representation::Slices(p),
                        ..
                    }) = entry
                {
                    p.extend(range, payload)?;
                    continue;
                }
                if entry.is_some() {
                    return Err(invalid());
                }
                let (pieces, repr) = if kind == Slider {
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
                } else if kind == Slices {
                    let m = Material::<4>::classes()
                        .into_iter()
                        .find(|m| m.key() == key)
                        .ok_or_else(invalid)?;
                    slice_pawn_counts |= 1 << m.pawns();
                    (
                        m.with_kings(),
                        Representation::Slices(Box::new(packets::slices::Table::load(
                            m, range, payload,
                        )?)),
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
            joined: OnceLock::new(),
            tables,
            sparse,
            max,
            slice_pawn_counts,
            masks: Mutex::new(packets::Cache::new()),
            distances: Mutex::default(),
            wins: Memo::new(),
            wdl: Memo::new(),
            slice_cache: Default::default(),
        })
    }

    /// Whether a material has stored or reconstructible distances.
    /// For partial classes, coverage may depend on the position and turn.
    /// None denotes a missing class. WDL-only classes return Some(false).
    pub fn has_dtz(&self, key: usize) -> Option<bool> {
        if self.sparse.contains_key(&key) {
            return Some(false);
        }
        let table = self.tables.get(key)?.as_ref()?;
        Some(match &table.repr {
            Representation::Draw | Representation::Dense(_) => true,
            Representation::Pawn(cache) => cache.is_some(),
            Representation::Slider { plies, .. } => plies.is_some(),
            Representation::Packets(p) => p.losses.is_some(),
            Representation::Slices(p) => p.distances.is_some(),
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
            .chain(
                self.sparse
                    .keys()
                    .map(|&k| crate::sparse::pieces(k).unwrap()),
            )
            .collect()
    }
    /// Expose per-class payloads to benchmark coverage and change detection.
    /// Split six-piece classes yield one WDL payload per layer, DTZ only once.
    pub fn visit_payloads(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        for (&k, r) in &self.sparse {
            visit(
                &crate::material_name(&crate::sparse::pieces(k).unwrap()),
                self.bytes(r),
                None,
            );
        }
        for t in self.tables.iter().flatten() {
            let expanded;
            let (w, d): (&[u8], Option<&[u8]>) = match &t.repr {
                Representation::Draw => (&[], None),
                Representation::Slices(p) => {
                    let name = material_name(&t.pieces);
                    let mut distances = p.distances.as_ref().map(|d| self.bytes(d));
                    for r in &p.wdl {
                        visit(&name, self.bytes(r), distances.take());
                    }
                    continue;
                }
                Representation::Pawn(c) => (&[], c.as_ref().map(|_| &[][..])),
                Representation::Slider { bits, plies } => {
                    (self.bytes(bits), plies.as_ref().map(|r| self.bytes(r)))
                }
                Representation::Dense(t) => {
                    expanded = t.losses.expand();
                    (&t.bits, Some(&expanded))
                }
                Representation::Packets(p) => (
                    self.bytes(&p.wdl),
                    p.losses.as_ref().map(|(r, _)| self.bytes(r)),
                ),
            };
            visit(&material_name(&t.pieces), w, d);
        }
    }

    /// Forget individual WDL and winning-distance answers. Retain mapped
    /// tables, entropy models and partially decoded packets between searches.
    pub fn clear_memos(&self) {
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

    pub(super) fn slice_distance(&self, board: &Board, turn: Color) -> Option<u8> {
        let key = packets::slices::material(board)?;
        let table = self.tables.get(key)?.as_ref()?;
        let Representation::Slices(p) = &table.repr else {
            return None;
        };
        p.distance(
            &self.slice_cache,
            self.bytes(p.distances.as_ref()?),
            board,
            turn,
        )
    }

    pub(crate) fn lookup(&self, board: &Board, turn: Color) -> Option<Wdl> {
        if !self.sparse.is_empty()
            && board.occupied().count() >= 6
            && let Some((key, index)) = crate::sparse::address(board, turn)
            && let Some(range) = self.sparse.get(&key)
        {
            return crate::sparse::lookup(self.bytes(range), index);
        }
        if board.occupied().count() == 6 {
            let key = packets::slices::material(board)?;
            let t = self.tables.get(key)?.as_ref()?;
            return match &t.repr {
                Representation::Slices(p) => p.lookup(self, board, turn),
                _ => None,
            };
        }
        let (t, i) = self.locate(board, turn)?;
        match &t.repr {
            Representation::Slices(..) => None,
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
    kind: Kind,
    range: Range<usize>,
    data: &[u8],
) -> io::Result<Representation>
where
    Material<N>: Indexed<N>,
{
    match kind {
        Dense => Ok(Representation::Dense(dense::Dense::load(
            data,
            mat.layout().len(),
        )?)),
        Outcomes | BareKing | Rows | ZstdRows | Nnue => {
            Ok(Representation::Packets(Box::new(Packets {
                geometry,
                wdl: range,
                outcomes: if kind == Nnue {
                    Masks::Neural(nnue::Table::load(data, mat.layout().len() / packet::SIDE)?)
                } else if matches!(kind, Rows | ZstdRows) {
                    let load = if kind == ZstdRows {
                        packets::rows::Rows::compressed
                    } else {
                        packets::rows::Rows::load
                    };
                    Masks::Rows(load(data, mat.layout().len() / packet::SIDE)?)
                } else {
                    Masks::Packed(packets::Outcomes::load(mat, data, kind == BareKing)?)
                },
                losses: None,
            })))
        }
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
        let outcomes = match &self.outcomes {
            Masks::Neural(net) => {
                let extra = mat.layout().planes[i / index::PLANE].extra;
                return net.lookup(data, mat, i, extra.map(|s| s.to_usize()));
            }
            Masks::Packed(p) => p,
            Masks::Rows(rows) => {
                return match rows.lookup(data, i) {
                    Wdl::Draw => rules::captures(tb, board, turn, Wdl::Draw),
                    value => Some(value),
                };
            }
        };
        if outcomes.bare() && board.by_color(turn).count() == 1 {
            return rules::bare_king(tb, board, turn, outcomes.quiet_result(data, i), |child| {
                let (_, j) = index::address::<N>(child, !turn);
                Some(outcomes.lookup(data, &tb.masks, mat, j)?.0)
            });
        }
        let (mut value, flags) = outcomes.lookup(data, &tb.masks, mat, i)?;
        if flags & packet::CAPTURES != 0 {
            value = rules::captures(tb, board, turn, value)?
        }
        if value != Wdl::Win
            && flags & packet::PUSH != 0
            && rules::pawn_win(board, turn, |child| {
                let (_, j) = index::address::<N>(child, !turn);
                Some(outcomes.masks_at(data, &tb.masks, mat, j)?.0 == packet::FULL)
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
            .lookup(dist, tb.bytes(range), mat, i, |mask| {
                let data = tb.bytes(&self.wdl);
                let packet = i / packet::SIDE;
                match &self.outcomes {
                    Masks::Neural(net) => {
                        let extra = mat.layout().planes[packet / 2].extra;
                        let squares = extra.map(|s| s.to_usize());
                        mask.refine(
                            || packets::dtz::legal_losses(mat, packet, &[!0; 64], false),
                            |j| {
                                Some(
                                    net.lookup(data, mat, packet * packet::SIDE + j, squares)?
                                        == Wdl::Loss,
                                )
                            },
                        )
                    }
                    Masks::Packed(p) => mask.full(|| p.losses(data, &tb.masks, mat, packet)),
                    Masks::Rows(rows) => mask.full(|| {
                        Some(packets::dtz::legal_losses(
                            mat,
                            packet,
                            &rows.losses(data, packet),
                            true,
                        ))
                    }),
                }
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
        rejects(&record(m.key(), Distances, &[]));
        rejects(&[255; 12]);
        rejects(&record(u32::MAX as usize, Dense, &[]));
        rejects(&format::record_header(m.key(), Dense, 8));
    }
}
