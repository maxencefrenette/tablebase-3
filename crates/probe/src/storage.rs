//! A four-man base plus individually selectable five-man sections.
//! New sections group all king placements into packets. Legacy sections
//! use two-bit row codes and independent zstd frames.
//! Mapping the immutable file lets all match workers share its pages.
use crate::{Tablebase, Wdl, distance};
use crate::{
    codec,
    index::{Indexed, coordinates},
};
use memmap2::Mmap;
use shakmaty::{Board, Chess, Color, Position};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    path::Path,
    sync::Mutex,
};

type Material = crate::material::Material<3>;

/// A row fixes all pieces except the normalized black king. Its 64
/// placements need 16 bytes in the two-bit WDL plane.
const ROW: usize = 16;
const WDL_FRAME: usize = 8192;
/// Number of slots covered by a WDL frame and its matching distance frame.
const FRAME: usize = 4 * WDL_FRAME;

pub const MAGIC: &[u8; 8] = b"TB5DTZ04";
const CACHE: usize = 16 * 1024 * 1024 / FRAME;

struct Section {
    material: Material,
    wdl: Range<usize>,
    rows: Vec<u8>,
    outcomes: Option<codec::Outcomes>,
    losses: Option<(Range<usize>, LossKind)>,
}

enum LossKind {
    Dense,
    Packed,
    Tiles(codec::dtz::Distances),
}

struct Blocks {
    decoder: zstd::bulk::Decompressor<'static>,
    slots: Vec<(usize, Vec<u8>)>,
}

// A slot keeps the complete canonical address and result in one word.
// A collision can only cause a miss, even with concurrent readers.
struct Memo(Vec<AtomicU64>);

impl Memo {
    fn new() -> Self {
        Self((0..16384).map(|_| AtomicU64::new(0)).collect())
    }

    fn lookup(
        &self,
        material: Material,
        i: usize,
        compute: impl FnOnce() -> Option<u8>,
    ) -> Option<u8> {
        let key = ((material.id() as u64) << 32) | i as u64;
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

pub(crate) struct Archive {
    file: Mmap,
    sections: Vec<Option<Section>>,
    blocks: Mutex<Blocks>,
    cache: Mutex<codec::Cache>,
    dtz: Mutex<codec::dtz::Cache>,
    wins: Memo,
    wdl: Memo,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid five-man archive")
}

fn word(bytes: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?) as usize)
}

pub(crate) fn load(file: &File) -> io::Result<Tablebase> {
    // SAFETY: generated files are published by atomic rename. Like Stockfish's
    // other mapped data, the underlying file must remain immutable while in use.
    let data = unsafe { Mmap::map(file)? };
    let end = 12 + word(&data, 8).ok_or_else(invalid)?;
    let mut base = distance::load(
        data.get(12..end)
            .and_then(|b| b.strip_prefix(distance::MAGIC))
            .ok_or_else(invalid)?,
    )?;
    let classes = Material::classes();
    let mut sections: Vec<Option<Section>> = (0..Material::IDS).map(|_| None).collect();
    let mut pos = end;
    while pos < data.len() {
        let id = word(&data, pos).ok_or_else(invalid)?;
        let Some(&material) = classes.iter().find(|m| m.id() == id) else {
            return Err(invalid());
        };
        let Some(kind @ 0..=4) = word(&data, pos + 4) else {
            return Err(invalid());
        };
        let len = word(&data, pos + 8).ok_or_else(invalid)?;
        pos += 12;
        let slots = material.layout().len();
        let blocks = slots.div_ceil(FRAME);
        let payload = data.get(pos..pos + len).ok_or_else(invalid)?;
        if kind == 3 {
            if sections[id].is_some() {
                return Err(invalid());
            }
            sections[id] = Some(Section {
                material,
                wdl: pos..pos + len,
                rows: Vec::new(),
                outcomes: Some(codec::Outcomes::load(material, payload)?),
                losses: None,
            });
            pos += len;
            continue;
        }
        if kind == 4 {
            let section = sections[id].as_mut().ok_or_else(invalid)?;
            if section.losses.is_some()
                || !section
                    .outcomes
                    .as_ref()
                    .is_some_and(codec::Outcomes::has_losses)
            {
                return Err(invalid());
            }
            let dist = codec::dtz::Distances::load(payload, slots / codec::SIDE)?;
            section.losses = Some((pos..pos + len, LossKind::Tiles(dist)));
            pos += len;
            continue;
        }
        if word(payload, 0) != Some(4 * (blocks + 1)) {
            return Err(invalid());
        }
        // A damaged directory must not redirect probes into other frames.
        let mut prev = 4 * (blocks + 1);
        for i in 1..=blocks {
            let next = word(payload, 4 * i).ok_or_else(invalid)?;
            if next <= prev || next > len {
                return Err(invalid());
            }
            prev = next;
        }
        let range = pos..pos + len;
        if kind != 0 {
            if prev != len {
                return Err(invalid());
            }
            let section = sections[id].as_mut().ok_or_else(invalid)?;
            if section.outcomes.is_some()
                || section
                    .losses
                    .replace((
                        range,
                        if kind == 2 {
                            LossKind::Packed
                        } else {
                            LossKind::Dense
                        },
                    ))
                    .is_some()
            {
                return Err(invalid());
            }
        } else if sections[id].is_some() {
            return Err(invalid());
        } else {
            let n = slots / (4 * ROW) / 4;
            let rows = zstd::bulk::decompress(&payload[prev..], n)?;
            if rows.len() != n {
                return Err(invalid());
            }
            sections[id] = Some(Section {
                rows,
                outcomes: None,
                material,
                wdl: range,
                losses: None,
            });
        }
        pos += len;
    }
    if pos == end {
        return Err(invalid());
    }
    base.archive = Some(Archive {
        file: data,
        sections,
        cache: Mutex::new(codec::Cache::new()),
        dtz: Mutex::default(),
        wins: Memo::new(),
        wdl: Memo::new(),
        blocks: Mutex::new(Blocks {
            decoder: zstd::bulk::Decompressor::new()?,
            slots: (0..CACHE).map(|_| (usize::MAX, Vec::new())).collect(),
        }),
    });
    Ok(base)
}

#[derive(Debug, PartialEq)]
enum Row {
    Uniform(u8),
    Mixed(usize),
}

// Count two-bit codes before a slot. A set high bit means a loss (10)
// or a mixed row (11). Each row and row index is a whole number of words.
fn rank(codes: &[u8], end: usize, code: u8) -> usize {
    let matches = |x: u64| {
        let low = if code == 3 { x } else { !x };
        (low & (x >> 1) & 0x5555_5555_5555_5555).count_ones()
    };
    let (prefix, tail) = codes.split_at(end / 32 * 8);
    let mut count: u32 = prefix
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| matches(u64::from_le_bytes(b)))
        .sum();
    if !end.is_multiple_of(32) {
        let mask = (1u64 << (2 * (end % 32))) - 1;
        count += matches(u64::from_le_bytes(tail[..8].try_into().unwrap()) & mask);
    }
    count as usize
}

fn row(rows: &[u8], byte: usize) -> Row {
    let index = byte / ROW;
    let code = (rows[index / 4] >> (2 * (index % 4))) & 3;
    if code != 3 {
        return Row::Uniform(code);
    }
    let base = byte / WDL_FRAME * WDL_FRAME;
    let start = base / (4 * ROW);
    let mixed = rank(&rows[start..], index % (WDL_FRAME / ROW), 3);
    Row::Mixed(base + mixed * ROW + byte % ROW)
}

// Position in the matching DTZ frame. Whole losing rows precede the
// individual losses in the mixed WDL stream. Both ranks are frame-local.
fn loss_rank<'a>(rows: &[u8], i: usize, mixed: impl FnOnce() -> Option<&'a [u8]>) -> Option<usize> {
    let width = 4 * ROW;
    match row(rows, i / 4) {
        Row::Uniform(2) => Some(rank(rows, i / width, 2) * width + i % width),
        Row::Uniform(_) => None,
        Row::Mixed(byte) => {
            let data = mixed()?;
            if (data.get(byte)? >> (2 * (i % 4))) & 3 != 2 {
                return None;
            }
            Some(rank(rows, rows.len() * 4, 2) * width + rank(data, 4 * byte + i % 4, 2))
        }
    }
}

impl Archive {
    // Cached answers may hide probes into other material classes. Reuse
    // them within one trace, then rediscover dependencies in the next.
    // Decoded masks and distances have no such side effects.
    pub(crate) fn clear_memos(&self) {
        for entry in self.wdl.0.iter().chain(&self.wins.0) {
            entry.store(0, Ordering::Relaxed);
        }
    }

    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        let mut output = File::create_new(path)?;
        output.set_len(self.file.len() as u64)?;
        output.write_all(&self.file)
    }

    pub(crate) fn classes(&self) -> impl Iterator<Item = Material> + '_ {
        self.sections.iter().flatten().map(|s| s.material)
    }

    pub(crate) fn visit(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        for s in self.sections.iter().flatten() {
            visit(
                &s.material.name(),
                &self.file[s.wdl.clone()],
                s.losses.as_ref().map(|(r, _)| &self.file[r.clone()]),
            );
        }
    }

    fn locate(&self, board: &Board, turn: Color) -> Option<(&Section, usize)> {
        let (mat, p, kings, side) = coordinates::<3>(board, turn);
        let section = self.sections.get(mat.id())?.as_ref()?;
        Some((section, mat.layout().index(p, kings, side)))
    }

    pub(crate) fn wdl(&self, tb: &Tablebase, board: &Board, turn: Color) -> Option<Wdl> {
        let (s, i) = self.locate(board, turn)?;
        if let Some(outcomes) = &s.outcomes {
            let code = self.wdl.lookup(s.material, i, || {
                self.lookup(tb, board, turn, s, i, outcomes)
                    .map(|v| match v {
                        Wdl::Draw => 0,
                        Wdl::Win => 1,
                        Wdl::Loss => 2,
                    })
            })?;
            return Some(match code {
                0 => Wdl::Draw,
                1 => Wdl::Win,
                _ => Wdl::Loss,
            });
        }
        let code = match row(&s.rows, i / 4) {
            Row::Uniform(value) => value,
            Row::Mixed(offset) => {
                let mut cache = self.blocks.lock().unwrap();
                let data = self.frame(&mut cache, &s.wdl, offset / WDL_FRAME, WDL_FRAME)?;
                (data.get(offset % WDL_FRAME)? >> (2 * (i % 4))) & 3
            }
        };
        match code {
            0 => Some(Wdl::Draw),
            1 => Some(Wdl::Win),
            2 => Some(Wdl::Loss),
            _ => None,
        }
    }

    fn lookup(
        &self,
        tb: &Tablebase,
        board: &Board,
        turn: Color,
        s: &Section,
        i: usize,
        outcomes: &codec::Outcomes,
    ) -> Option<Wdl> {
        let data = &self.file[s.wdl.clone()];
        if outcomes.bare() && board.by_color(turn).count() == 1 {
            return codec::bare_king(tb, board, turn, outcomes.quiet_result(data, i), |child| {
                let (_, index) = self.locate(child, !turn)?;
                Some(outcomes.lookup(data, &self.cache, s.material, index)?.0)
            });
        }
        let (mut value, flags) = outcomes.lookup(data, &self.cache, s.material, i)?;
        if flags & codec::CAPTURES != 0 {
            value = codec::captures(tb, board, turn, value)?;
        }
        if value != Wdl::Win
            && flags & codec::PUSH != 0
            && outcomes.pawn_win(data, &self.cache, board, turn)?
        {
            return Some(Wdl::Win);
        }
        Some(value)
    }

    // Reconstructing a win can require many losing child packets. Reuse
    // the exact answer on repeated probes of the same canonical position.
    pub(crate) fn winning(
        &self,
        pos: &Chess,
        compute: impl FnOnce() -> Option<i32>,
    ) -> Option<i32> {
        let (section, i) = self.locate(pos.board(), pos.turn())?;
        section.losses.as_ref()?;
        if pos.legal_ep_square().is_some() {
            return compute();
        }
        self.wins
            .lookup(section.material, i, || u8::try_from(compute()?).ok())
            .map(i32::from)
    }

    pub(crate) fn loss_plies(&self, board: &Board, turn: Color) -> Option<u8> {
        let (s, i) = self.locate(board, turn)?;
        let (range, kind) = s.losses.as_ref()?;
        if let LossKind::Tiles(dist) = kind {
            return self.dtz.lock().unwrap().lookup(
                dist,
                &self.file[range.clone()],
                s.material,
                i,
                || {
                    s.outcomes.as_ref()?.losses(
                        &self.file[s.wdl.clone()],
                        &self.cache,
                        s.material,
                        i / codec::SIDE,
                    )
                },
            );
        }
        let packed = matches!(kind, LossKind::Packed);
        let block = i / FRAME;
        let mut cache = self.blocks.lock().unwrap();
        let mut offset = i % FRAME;
        if packed {
            let size = WDL_FRAME / (4 * ROW);
            let start = block * size;
            let rows = &s.rows[start..(start + size).min(s.rows.len())];
            offset = loss_rank(rows, offset, || {
                self.frame(&mut cache, &s.wdl, block, WDL_FRAME)
            })?;
        }
        let data = self.frame(&mut cache, range, block, FRAME)?;
        if !packed && data.len() != FRAME {
            return None;
        }
        data.get(offset).copied().filter(|&d| d <= 100)
    }

    fn frame<'a>(
        &self,
        cache: &'a mut Blocks,
        range: &Range<usize>,
        block: usize,
        width: usize,
    ) -> Option<&'a [u8]> {
        let bytes = &self.file[range.clone()];
        let start = word(bytes, 4 * block)?;
        let tag = range.start + start;
        let slot = tag.wrapping_mul(0x9E3779B1) >> (32 - CACHE.ilog2()) & (CACHE - 1);
        let Blocks { decoder, slots } = cache;
        let (last, buf) = &mut slots[slot];
        if *last != tag {
            let end = word(bytes, 4 * block + 4)?;
            *last = usize::MAX;
            buf.clear();
            buf.reserve_exact(width);
            let decoded = decoder
                .decompress_to_buffer(bytes.get(start..end)?, &mut *buf)
                .ok()?;
            if decoded > width || (width == WDL_FRAME && !decoded.is_multiple_of(ROW)) {
                return None;
            }
            *last = tag;
        }
        Some(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_loss_ranks_match_both_streams() {
        // Include a partial final frame, all offsets within a word and
        // boundaries between a whole loss row and a mixed one.
        for n in [32, 96, WDL_FRAME / ROW] {
            let mut rows = vec![0; n / 4];
            let mut mixed = Vec::new();
            let mut complete = Vec::new();
            let mut partial = Vec::new();
            for i in 0..n {
                let code = (i * 5 / 3 % 4) as u8;
                rows[i / 4] |= code << (2 * (i % 4));
                if code == 2 {
                    complete.extend(i * 64..(i + 1) * 64);
                } else if code == 3 {
                    let mut row = [0; ROW];
                    for j in 0..64 {
                        let wdl = ((i + 2 * j) % 3) as u8;
                        row[j / 4] |= wdl << (2 * (j % 4));
                        if wdl == 2 {
                            partial.push(i * 64 + j);
                        }
                    }
                    mixed.extend(row);
                }
            }
            let mut expected = vec![None; n * 64];
            for (j, i) in complete.into_iter().enumerate() {
                assert_eq!(loss_rank(&rows, i, || panic!("read mixed rows")), Some(j));
                expected[i] = Some(j);
            }
            let base = expected.iter().flatten().count();
            for (j, i) in partial.into_iter().enumerate() {
                expected[i] = Some(base + j);
                assert_eq!(loss_rank(&rows, i, || Some(&[])), None);
            }
            for (i, want) in expected.into_iter().enumerate() {
                assert_eq!(loss_rank(&rows, i, || Some(&mixed)), want);
            }
        }
    }

    #[test]
    fn mixed_row_ranks_restart_in_each_frame() {
        let mut rows = vec![0u8; WDL_FRAME / ROW / 4 * 3];
        for i in 0..rows.len() * 4 {
            let code = if i % 5 < 2 { 3 } else { (i % 3) as u8 };
            rows[i / 4] |= code << (2 * (i % 4));
        }
        let mut next = 0;
        for i in 0..rows.len() * 4 {
            let pos = i * ROW;
            if pos.is_multiple_of(WDL_FRAME) {
                next = pos;
            }
            for byte in [0, ROW - 1] {
                let expected = if i % 5 < 2 {
                    Row::Mixed(next + byte)
                } else {
                    Row::Uniform((i % 3) as u8)
                };
                assert_eq!(row(&rows, pos + byte), expected);
            }
            if i % 5 < 2 {
                next += ROW;
            }
        }
    }
}
